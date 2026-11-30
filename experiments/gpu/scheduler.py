"""Resource-aware, resumable FrameDiff four-stack CUDA campaign scheduler.

Each model/framework's ancestor must complete before variants are scheduled.
Independent tasks get disjoint CUDA_VISIBLE_DEVICES slices; stage metadata and
the original output/records/res directory schema are left intact.

The manifest is a plan, never experimental evidence. Actual status is read
from every native training stage's status.json.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import run
from .profile import FRAMEWORKS, models, profile, variants


@dataclass(frozen=True)
class Task:
    model: str
    framework: str
    variant: str
    gpus_needed: int
    unsupported: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.model}/{self.framework}/{self.variant}"

    @property
    def ancestor_key(self) -> str:
        return f"{self.model}/{self.framework}/ancestor"


def build_tasks(*, selected_models: list[str], frameworks: list[str],
                all_variants: bool, requested_variants: list[str], scale: str,
                steps: int, seed: int, epsilon: float) -> list[Task]:
    tasks = []
    for model in selected_models:
        available = variants(model)
        subset = available if all_variants else ["ancestor", *requested_variants]
        if set(subset) - set(available):
            raise ValueError("unknown variants for %s: %s" % (model, set(subset) - set(available)))
        for framework in frameworks:
            for name in dict.fromkeys(subset):
                p = profile(model, name, framework, scale=scale, steps=steps, seed=seed, perturb_eps=epsilon)
                tasks.append(Task(model, framework, name, p["parallel"]["world_size"], tuple(p["unsupported"])))
    return tasks


def _stage_result(task: Task, root: Path, phase: str, output_root: Path | None = None) -> str:
    from .stage_artifacts import existing_stage_dir
    stage_folder = existing_stage_dir(
        root, task.model, task.variant, task.framework + "-" + phase
    )
    path = stage_folder / "status.json"
    if not path.exists():
        return "MISSING"
    try:
        status = str(json.loads(path.read_text(encoding="utf-8"))["status"])
        if status == "PASS":
            folder = path.parent
            from .stage_artifacts import stage_finished
            if output_root is not None:
                output = (
                    output_root / task.model / task.variant / stage_folder.name
                )
                if not stage_finished(folder, output):
                    return "MISSING_OUTPUT"
            elif not (
                all((folder / f).is_file() for f in
                    ("execution.csv", "training_log.csv", "trace_index.jsonl",
                     "runtime_environment.json"))
                or all((folder / f).is_file() for f in
                    ("result.csv", "step.csv", "trace_index.json",
                     "runtime_environment.json"))
            ):
                return "MISSING_OUTPUT"
        return status
    except (ValueError, KeyError):
        return "CORRUPT"


def _task_result(task: Task, root: Path, output_root: Path | None = None) -> str:
    values = [_stage_result(task, root, phase, output_root) for phase in run.PHASES]
    if values == ["PASS", "PASS"]:
        return "PASS"
    if values == ["UNSUPPORTED", "UNSUPPORTED"]:
        return "UNSUPPORTED"
    if any(x in ("FAILED", "MISSING", "MISSING_OUTPUT", "CORRUPT", "BLOCKED") for x in values):
        return "FAILED"
    return "INCOMPLETE"


def _blocked(task: Task, p: dict, rec_root: Path, reason: str):
    for phase in run.PHASES:
        stage = f"{task.framework}-{phase}"
        folder = run._prepare_stage(p, stage, rec_root)
        run._write_json(folder / "status.json", {
            "model": task.model, "framework": task.framework, "variant": task.variant,
            "phase": phase, "training": stage, "status": "BLOCKED", "reason": reason,
            "scale": p["scale"], "updated_at": run._utc(),
        })


def _record_unsupported(task: Task, p: dict, output_root: Path, rec_root: Path):
    for phase in run.PHASES:
        stage = f"{task.framework}-{phase}"
        folder = run._prepare_stage(p, stage, rec_root)
        run._call_stage(p, phase, output_root / task.model / task.variant / stage,
                        folder, output_root / task.model / ("shared_weight." + task.framework + ".pth"),
                        python_exec=sys.executable, timeout=1, dry_run=True, resume=True)


def _gpu_memory_used() -> dict[int, int]:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=15,
    )
    used = {}
    for line in p.stdout.strip().splitlines():
        index, mib = line.split(",", 1)
        used[int(index.strip())] = int(mib.strip())
    return used


def run_campaign(tasks: list[Task], *, gpu_ids: list[int], workers: int, root: Path,
                 records: Path, scale: str, steps: int, seed: int, epsilon: float,
                 trace_components: bool, timeout: int, framework_env: dict,
                 dry_run: bool, resume: bool, allow_busy: bool) -> dict:
    if workers < 1 or not gpu_ids or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("workers must be positive; GPU indices must be unique")
    if any(gpu < 0 for gpu in gpu_ids):
        raise ValueError("GPU indices must be nonnegative")
    root, records = root.resolve(), records.resolve()
    if root == records:
        raise ValueError("output root must be different from records root")
    valid = {t.key for t in tasks}
    order = {t.key: t for t in tasks}
    report = {
        "schema_version": 1, "scale": scale, "steps": steps, "seed": seed,
        "perturb_eps": epsilon, "trace_components": trace_components,
        "gpu_ids": gpu_ids, "worker_limit": workers,
        "planned_tasks": len(tasks), "task_results": {},
    }
    report_file = records / "analysis" / "scheduler_status.json"
    run._write_json(records / "analysis" / "campaign_plan.json", {
        "schema_version": 1, "planned_tasks": [
            {"key": t.key, "gpus_needed": t.gpus_needed, "unsupported": list(t.unsupported)}
            for t in tasks
        ], "gpu_ids": gpu_ids, "scale": scale, "steps": steps,
    })
    if dry_run:
        return report
    detected = _gpu_memory_used()
    absent = set(gpu_ids) - set(detected)
    if absent:
        raise RuntimeError("requested GPU indices do not exist on this node: %s" % sorted(absent))
    if not allow_busy:
        occupied = {i: detected[i] for i in gpu_ids if detected[i] > 256}
        if occupied:
            raise RuntimeError(
                "GPU memory already allocated; refusing to share active resources: %s. "
                "Use --allow-busy only after explicitly negotiating with other users." % occupied
            )
    available = set(gpu_ids)
    pending = list(tasks)
    running: dict[str, tuple[subprocess.Popen, list[int], object]] = {}
    finished: dict[str, str] = {}
    try:
        while pending or running:
            progress = False
            for task in list(pending):
                if task.variant != "ancestor":
                    if task.ancestor_key not in valid:
                        raise ValueError("variant has no planned ancestor: " + task.key)
                    if task.ancestor_key not in finished:
                        continue
                    if finished[task.ancestor_key] != "PASS":
                        p = profile(task.model, task.variant, task.framework,
                                    scale=scale, steps=steps, seed=seed, perturb_eps=epsilon)
                        p["trace_components"] = trace_components
                        _blocked(task, p, records, "ancestor did not pass: " + task.ancestor_key)
                        finished[task.key] = "BLOCKED"
                        pending.remove(task)
                        progress = True
                        continue
                p = profile(task.model, task.variant, task.framework,
                            scale=scale, steps=steps, seed=seed, perturb_eps=epsilon)
                p["trace_components"] = trace_components
                if task.unsupported:
                    _record_unsupported(task, p, root, records)
                    finished[task.key] = "UNSUPPORTED"
                    pending.remove(task)
                    progress = True
                    continue
                if resume and _task_result(task, records, root) == "PASS":
                    existing = records / task.model / task.variant / (task.framework + "-baseline") / "config.json"
                    if json.loads(existing.read_text(encoding="utf-8")) != p:
                        raise ValueError("resumed config differs from original: " + task.key)
                    finished[task.key] = "PASS"
                    pending.remove(task)
                    progress = True
                    continue
                if task.gpus_needed > len(gpu_ids):
                    _blocked(task, p, records, "requires %d GPUs but only %d assigned" % (task.gpus_needed, len(gpu_ids)))
                    finished[task.key] = "BLOCKED"
                    pending.remove(task)
                    progress = True
                    continue
                if len(running) >= workers or task.gpus_needed > len(available):
                    continue
                allocation = sorted(available)[:task.gpus_needed]
                available.difference_update(allocation)
                cfg = framework_env.get(task.framework, {})
                interpreter = str(cfg.get("python", sys.executable))
                arguments = [
                    interpreter, "-m", "experiments.gpu.run", "run",
                    "--models", task.model, "--frameworks", task.framework,
                    "--scale", scale, "--steps", str(steps), "--seed", str(seed),
                    "--epsilon", str(epsilon), "--timeout", str(timeout),
                    "--output-root", str(root), "--records-root", str(records),
                    "--skip-analysis", "--resume",
                ]
                if task.variant != "ancestor":
                    arguments.extend(["--no-ancestor", "--variants", task.variant])
                if trace_components:
                    arguments.append("--trace-components")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, allocation))
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [
                    str(run.EXPERIMENTS_ROOT.parent),
                    str(cfg.get("pythonpath", "")),
                    env.get("PYTHONPATH", ""),
                ]))
                log = records / "analysis" / "scheduler_logs" / task.model / task.framework / (task.variant + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                handle = log.open("w", encoding="utf-8")
                try:
                    proc = subprocess.Popen(
                        arguments, cwd=run.EXPERIMENTS_ROOT.parent,
                        env=env, stdout=handle, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except Exception:
                    handle.close()
                    raise
                running[task.key] = (proc, allocation, handle)
                pending.remove(task)
                progress = True
                print("START %s GPUs=%s PID=%s" % (task.key, allocation, proc.pid), flush=True)
            for key, (proc, allocation, handle) in list(running.items()):
                status = proc.poll()
                if status is None:
                    continue
                handle.close()
                available.update(allocation)
                task = order[key]
                result = _task_result(task, records, root)
                finished[key] = result
                del running[key]
                progress = True
                print("END %s %s rc=%s" % (key, result, status), flush=True)
            if not progress:
                time.sleep(0.2)
            if len(finished) != len(report["task_results"]):
                report["task_results"] = dict(finished)
                run._write_json(report_file, report)
    except BaseException:
        for proc, allocation, handle in running.values():
            if proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait(timeout=5)
            handle.close()
        raise
    report["task_results"] = dict(finished)
    run._write_json(report_file, report)
    run._write_analysis(records, [], meta={"scheduler": str(report_file)})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="FrameDiff GPU resource-aware scheduler")
    parser.add_argument("--models", default="qwen2")
    parser.add_argument("--frameworks", default="all")
    parser.add_argument("--variants", default="")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="comma-separated physical GPU indices (default: 8 GPUs)")
    parser.add_argument("--workers", type=int, default=8, help="maximum concurrent jobs (default: 8; actual concurrency limited by free GPUs)")
    parser.add_argument("--scale", choices=["paper", "smoke"], default="paper")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--trace-components", action="store_true")
    parser.add_argument("--output-root", type=Path, default=run.OUTPUT_DEFAULT)
    parser.add_argument("--records-root", type=Path, default=run.RECORDS_DEFAULT)
    parser.add_argument("--framework-env", type=Path, help="per-framework interpreter + PYTHONPATH JSON config")
    parser.add_argument("--frozen-manifest", type=Path, help="immutable full-matrix manifest generated by experiments.gpu.manifest")
    parser.add_argument("--allow-busy", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.epsilon <= 0 or args.timeout <= 0:
        parser.error("steps, epsilon, timeout must be positive")
    if args.frozen_manifest:
        from .manifest import verify_manifest
        frozen = json.loads(args.frozen_manifest.read_text(encoding="utf-8"))
        verify_manifest(frozen)
        # A frozen campaign, not the optional CLI selectors, determines the
        # exact experimental parameters. Report these immutable values.
        args.models = ",".join(frozen["selected_models"])
        args.frameworks = ",".join(frozen["selected_frameworks"])
        args.variants = ",".join(frozen["selected_variants"])
        args.all_variants = bool(frozen["all_variants"])
        args.gpus = ",".join(map(str, frozen["gpu_ids"]))
        args.scale = frozen["scale"]
        args.steps = frozen["steps"]
        args.seed = frozen["seed"]
        args.epsilon = frozen["epsilon"]
        args.workers = frozen["workers"]
    if args.scale == "paper" and args.steps < 2:
        parser.error(
            "paper-scale needs >=2 steps; a one-step loss cannot reveal "
            "an optimizer-step learning rate or weight decay change"
        )
    selected_models = run._select(args.models, models())
    frameworks = run._select(args.frameworks, list(FRAMEWORKS))
    variant_names = [x for x in args.variants.split(",") if x]
    gpus = [int(x) for x in args.gpus.split(",") if x]
    framework_env = json.loads(args.framework_env.read_text(encoding="utf-8")) if args.framework_env else {}
    if set(framework_env) - set(FRAMEWORKS):
        parser.error("framework-env contains unrecognized framework")
    if args.frozen_manifest and frozen.get("selection_by_model") is not None:
        # The valid-paper subset, if supplied by an external audited source,
        # is model-specific. Never infer it from a global variant-name filter.
        tasks = [
            Task(j["model"], j["framework"], j["variant"],
                 j["world_size"],
                 tuple(profile(j["model"], j["variant"], j["framework"],
                               scale=args.scale, steps=args.steps, seed=args.seed,
                               perturb_eps=args.epsilon)["unsupported"]))
            for j in frozen["jobs"]
        ]
    else:
        tasks = build_tasks(selected_models=selected_models, frameworks=frameworks,
                            all_variants=args.all_variants, requested_variants=variant_names,
                            scale=args.scale, steps=args.steps, seed=args.seed, epsilon=args.epsilon)
    if args.frozen_manifest:
        selected = [(t.model, t.framework, t.variant) for t in tasks]
        expected = [(j["model"], j["framework"], j["variant"]) for j in frozen["jobs"]]
        if selected != expected:
            raise ValueError("scheduler selected a different task matrix from the frozen manifest")
    if not args.dry_run and (
        args.output_root.resolve() == run.OUTPUT_DEFAULT.resolve()
        or args.records_root.resolve() == run.RECORDS_DEFAULT.resolve()
    ):
        parser.error("explicit isolated --output-root and --records-root are required for a real campaign")
    summary = run_campaign(
        tasks, gpu_ids=gpus, workers=args.workers, root=args.output_root,
        records=args.records_root, scale=args.scale, steps=args.steps, seed=args.seed,
        epsilon=args.epsilon, trace_components=args.trace_components, timeout=args.timeout,
        framework_env=framework_env, dry_run=args.dry_run, resume=args.resume,
        allow_busy=args.allow_busy,
    )
    from collections import Counter
    print("FrameDiff GPU scheduler:", dict(Counter(summary["task_results"].values())),
          "planned=", summary["planned_tasks"], flush=True)
    return int(any(v in ("FAILED", "BLOCKED", "INCOMPLETE") for v in summary["task_results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
