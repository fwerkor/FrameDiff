"""Four-stack FrameDiff GPU campaign coordinator.

Compatible output:
  experiments/fullnet/output/<model>/<variant>/<framework>-<phase>/
  experiments/fullnet/records/<model>/<variant>/<framework>-<phase>/
  experiments/fullnet/records/analysis/{summary.md,data/summary.json}
Nothing is written to the historical Ascend stage names.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .profile import EXPERIMENTS_ROOT, FRAMEWORKS, models, profile, variants

FULLNET_ROOT = EXPERIMENTS_ROOT / "fullnet"
OUTPUT_DEFAULT = FULLNET_ROOT / "output"
RECORDS_DEFAULT = FULLNET_ROOT / "records"
PHASES = ("baseline", "perturb")

def _utc():
    return datetime.now(timezone.utc).isoformat()

def _write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

def _select(raw: str, available: list[str]) -> list[str]:
    if raw == "all":
        return list(available)
    selected = list(dict.fromkeys(raw.split(",")))
    bad = set(selected) - set(available)
    if bad:
        raise ValueError("unknown selections: " + ", ".join(sorted(bad)))
    return selected

def _read_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else None


def _write_analysis(records: Path, results: list[dict], *, meta: dict) -> None:
    analysis = records / "analysis"
    # Each invocation may select a single framework and Python environment.
    # Reconstruct the complete campaign from stage status files to avoid
    # overwriting results from prior framework invocations.
    from .stage_artifacts import canonical_training, existing_stage_dir
    by_stage = {}
    for status_path in sorted(records.glob("*/*/*/status.json")):
        original = json.loads(status_path.read_text(encoding="utf-8"))
        item = dict(original)
        stored_training = status_path.parent.name
        item["training"] = canonical_training(stored_training)
        item["phase"] = "perturb" if original.get("phase") == "preturb" else original.get("phase")
        item["_source_training"] = stored_training
        key = (item.get("model"), item.get("variant"), item.get("framework"), item.get("phase"))
        previous = by_stage.get(key)
        if previous is None or stored_training == item["training"]:
            by_stage[key] = item
    if by_stage:
        results = list(by_stage.values())
    summary = {
        "schema_version": 1,
        "experiment": "FrameDiff-GPU-four-stacks",
        "updated_at": _utc(),
        "status_counts": dict(Counter(x["status"] for x in results)),
        "framework_counts": {f: dict(Counter(x["status"] for x in results if x["framework"] == f)) for f in FRAMEWORKS},
        "execution": meta,
        "records": results,
    }
    actual = [item for item in results if item["status"] == "PASS"]
    summary["total_stage_wall_seconds"] = round(sum(float(x.get("wall_seconds", 0)) for x in actual), 6)
    gpu_seconds = 0.0
    for item in actual:
        config = records / item["model"] / item["variant"] / item.get(
            "_source_training", item["training"]
        ) / "config.json"
        p = json.loads(config.read_text(encoding="utf-8"))
        gpu_seconds += float(item.get("wall_seconds", 0)) * p["parallel"]["world_size"]
    summary["total_gpu_hours"] = round(gpu_seconds / 3600, 6)

    groups = {}
    for item in actual:
        group = (item["model"], item["variant"], item["framework"])
        groups.setdefault(group, {})[item["phase"]] = item
    metrics = []
    for (model, variant, framework), arms in sorted(groups.items()):
        if not all(phase in arms for phase in PHASES):
            continue
        outputs = {}
        for phase in PHASES:
            folder = existing_stage_dir(
                records, model, variant, framework + "-" + phase
            )
            path = folder / "execution.csv"
            if not path.exists():
                path = folder / "result.csv"  # Previously completed CUDA stages
            row = _read_result(path)
            if row is None:
                break
            outputs[phase] = row
        if len(outputs) != 2:
            continue
        baseline = float(outputs["baseline"]["final_loss"])
        perturbed = float(outputs["perturb"]["final_loss"])
        changed = abs(perturbed - baseline)
        alignment = outputs["perturb"]["initialization"]
        metrics.append({
            "model": model, "variant": variant, "framework": framework,
            "baseline_loss": baseline, "perturbed_loss": perturbed,
            "max_abs_loss_delta": changed,
            "relative_loss_delta": changed / max(abs(baseline), 1e-12),
            "baseline_wall_seconds": float(arms["baseline"].get("wall_seconds", 0)),
            "perturb_wall_seconds": float(arms["perturb"].get("wall_seconds", 0)),
            "initialization": alignment,
            "pair_weight_aligned": alignment in ("seed-identical", "shared-ancestor"),
            "scale": arms["baseline"]["scale"],
        })
    baseline_by_stack = {
        (r["model"], r["framework"]): r
        for r in metrics if r["variant"] == "ancestor" and r["pair_weight_aligned"]
    }
    for row in metrics:
        ancestor = baseline_by_stack.get((row["model"], row["framework"]))
        row["factor_effect_vs_ancestor"] = (
            row["max_abs_loss_delta"] - ancestor["max_abs_loss_delta"]
            if ancestor is not None and row["pair_weight_aligned"] else ""
        )
    summary["paired_metrics_count"] = len(metrics)
    # Match Ascend's per-variant status.json contract in records/ as well
    # as keeping separate per-framework statuses for transparent debugging.
    variant_statuses = {}
    for item in results:
        if item.get("model") and item.get("variant") and item.get("training"):
            variant_statuses.setdefault(
                (item["model"], item["variant"]), {}
            )[item["training"]] = item["status"]
    for (model_name, variant_name), stages in variant_statuses.items():
        statuses = set(stages.values())
        overall = (
            "PASS" if statuses == {"PASS"} else
            "FAILED" if "FAILED" in statuses else
            "UNSUPPORTED" if statuses == {"UNSUPPORTED"} else "PARTIAL"
        )
        _write_json(records / model_name / variant_name / "status.json", {
            "task_name": "fullnet",
            "model": model_name, "variant": variant_name,
            "iteration": 1, "overall_status": overall,
            "trainings": stages, "updated_at": _utc(),
        })
    _write_json(analysis / "data" / "summary.json", summary)
    _write_csv(analysis / "data" / "metrics.csv", metrics, [
        "model", "variant", "framework", "baseline_loss", "perturbed_loss",
        "max_abs_loss_delta", "relative_loss_delta", "factor_effect_vs_ancestor",
        "baseline_wall_seconds", "perturb_wall_seconds", "initialization",
        "pair_weight_aligned", "scale",
    ])
    lines = ["# FrameDiff GPU Four-Stack Summary", "",
             "Generated: " + summary["updated_at"], "",
             "Paper-scale and smoke-scale results are not interchangeable.", "",
             "| Framework | PASS | FAILED | UNSUPPORTED | PLANNED |", "|---|---:|---:|---:|---:|"]
    for f in FRAMEWORKS:
        c = Counter(x["status"] for x in results if x["framework"] == f)
        lines.append("| " + f + " | " + str(c["PASS"]) + " | " + str(c["FAILED"]) + " | " +
                     str(c["UNSUPPORTED"]) + " | " + str(c["PLANNED"]) + " |")
    lines.extend(["", "Full CUDA stage hours: %.3f (sum over process world_size; includes launch/I/O)." % summary["total_gpu_hours"],
                  "Paired numerical comparisons: %d" % len(metrics), "",
                  "Each PASS means successful native framework execution and does not imply cross-framework numerical equality.",
                  "Structural mutations that change model shape may not have weight-aligned initialization, and are excluded from factor-effect claims.",
                  "As in the Ascend artifact: execution.csv, training_log.csv, runtime.log and trace_index.jsonl live in records/<model>/<variant>/<training>/.",
                  "Analysis dataset: analysis/data/metrics.csv and analysis/data/summary.json.", ""])
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    import html
    rows_html = "".join("<tr>" + "".join("<td>" + html.escape(str(row[key])) + "</td>" for key in
                             ("model", "variant", "framework", "baseline_loss", "perturbed_loss", "max_abs_loss_delta", "pair_weight_aligned")) + "</tr>"
                        for row in metrics)
    (analysis / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>FrameDiff GPU</title>"
        "<h1>FrameDiff: four GPU software stacks</h1><p>Native CUDA stage results. Smoke results are not ICSE paper evidence.</p>"
        "<table border='1'><thead><tr><th>model</th><th>variant</th><th>framework</th><th>baseline_loss</th><th>perturbed_loss</th><th>abs delta</th><th>weight aligned</th></tr></thead>"
        "<tbody>" + rows_html + "</tbody></table>", encoding="utf-8"
    )


def _write_csv(path: Path, values: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(values)

def _prepare_stage(p: dict, stage_name: str, records_root: Path):
    r = records_root / p["model_name"] / p["variant_name"] / stage_name
    r.mkdir(parents=True, exist_ok=True)
    previous = r / "config.json"
    status = r / "status.json"
    if previous.exists() and status.exists():
        existing = json.loads(status.read_text(encoding="utf-8"))
        if existing.get("status") == "PASS":
            original = json.loads(previous.read_text(encoding="utf-8"))
            if original != p:
                raise ValueError("cannot overwrite a PASS from a different code/configuration: " + str(status))
    _write_json(r / "config.json", p)
    source_yaml = EXPERIMENTS_ROOT / p["source_yaml"]
    source_json = EXPERIMENTS_ROOT / p["source_json"]
    shutil.copy2(source_yaml, r / "mutated_config.yaml")
    shutil.copy2(source_json, r / "mutating.json")
    return r

def _free_port() -> int:
    """Pick an unused localhost port for the torchrun rendezvous."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _call_stage(p: dict, phase: str, stage_output: Path, stage_records: Path, shared_path: Path, *,
                python_exec: str, timeout: int, dry_run: bool, resume: bool) -> dict:
    label = p["framework"] + "-" + phase
    base = {
        "model": p["model_name"], "variant": p["variant_name"],
        "framework": p["framework"], "training": label,
        "phase": phase, "scale": p["scale"], "updated_at": _utc(),
    }
    status_path = stage_records / "status.json"
    if dry_run and status_path.exists():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        if old.get("status") == "PASS":
            return old
    if resume and status_path.exists():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        from .stage_artifacts import stage_finished
        if old.get("status") == "PASS" and stage_finished(stage_records, stage_output):
            return old
    if p["unsupported"]:
        result = {**base, "status": "UNSUPPORTED", "reason": "; ".join(p["unsupported"])}
        _write_json(status_path, result)
        return result
    if dry_run:
        result = {**base, "status": "PLANNED", "reason": "dry-run (no CUDA run performed)"}
        _write_json(status_path, result)
        return result
    profile_json = stage_records / "config.json"
    command = [python_exec]
    if p["parallel"]["world_size"] > 1:
        # ``--standalone`` resolves the rendezvous address from the hostname,
        # which fails on nodes whose hostname maps to a non-local address (the
        # TCPStore then never accepts a connection). Bind the rendezvous to
        # localhost explicitly; every worker is on this node.
        command += [
            "-m", "torch.distributed.run",
            "--nnodes", "1",
            "--nproc_per_node", str(p["parallel"]["world_size"]),
            "--master_addr", "127.0.0.1",
            "--master_port", str(_free_port()),
        ]
    command += ["-m", "experiments.gpu.stage", "--profile", str(profile_json),
                "--phase", phase, "--output", str(stage_output), "--records", str(stage_records),
                "--shared", str(shared_path)]
    import shlex
    (stage_records / "run.sh").write_text(
        "#!/bin/sh\nset -eu\n" + shlex.join(command) + "\n",
        encoding="utf-8",
    )
    start = time.perf_counter()
    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "2")
    env["PYTHONPATH"] = str(EXPERIMENTS_ROOT.parent) + os.pathsep + env.get("PYTHONPATH", "")
    result = {**base, "status": "FAILED", "command": command}
    try:
        with (stage_records / "runtime.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT,
                cwd=EXPERIMENTS_ROOT.parent, env=env, start_new_session=True,
            )

            def _stop_stage(sig, _frame):
                # The torchrun parent and all local GPU ranks belong to the
                # same process group. Signal all of them, not just torchrun.
                if os.name == "posix":
                    os.killpg(process.pid, sig)
                else:
                    process.terminate()
                raise InterruptedError("stage aborted by parent signal")

            old_term = signal.signal(signal.SIGTERM, _stop_stage)
            old_int = signal.signal(signal.SIGINT, _stop_stage)
            try:
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _stop_stage(signal.SIGTERM, None)
            finally:
                signal.signal(signal.SIGTERM, old_term)
                signal.signal(signal.SIGINT, old_int)
                if process.poll() is None:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                        process.wait(timeout=5)
        result["returncode"] = returncode
        from .stage_artifacts import stage_finished
        if returncode == 0 and stage_finished(stage_records, stage_output):
            result["status"] = "PASS"
        else:
            result["reason"] = "stage returned nonzero or outputs are missing; see runtime.log"
    except (subprocess.TimeoutExpired, InterruptedError):
        result["reason"] = "stage stopped or timed out after %d seconds" % timeout
    except (OSError, ValueError) as exc:
        result["reason"] = type(exc).__name__ + ": " + str(exc)
    result["wall_seconds"] = round(time.perf_counter() - start, 6)
    _write_json(status_path, result)
    return result

def execute(*, frameworks: list[str], selected_models: list[str], requested_variants: list[str],
            all_variants: bool, scale: str, steps: int, seed: int, epsilon: float,
            output_root: Path, records_root: Path, python_exec: str, timeout: int,
            dry_run: bool, resume: bool, trace_components: bool = False,
            max_variants: int | None = None,
            no_ancestor: bool = False, skip_analysis: bool = False) -> list[dict]:
    results = []
    output_root = output_root.resolve()
    records_root = records_root.resolve()
    if output_root == records_root:
        raise ValueError("output and records directories must be distinct")
    for model in selected_models:
        possible = variants(model)
        subset = possible if all_variants else list(dict.fromkeys(([] if no_ancestor else ["ancestor"]) + requested_variants))
        if no_ancestor:
            subset = [v for v in subset if v != "ancestor"]
        invalid = set(subset) - set(possible)
        if invalid:
            raise ValueError("unknown variant for %s: %s" % (model, invalid))
        if max_variants:
            subset = subset[:max_variants]
        for f in frameworks:
            shared_path = output_root / model / ("shared_weight." + f + ".pth")
            for v in subset:
                p = profile(model, v, f, scale=scale, steps=steps, seed=seed, perturb_eps=epsilon)
                p["trace_components"] = trace_components
                # The public source does not provide architecture-faithful GPU
                # runtime support for all 69 knobs. Every unsupported variant
                # leaves an explicit record rather than a fabricated pass.
                for phase in PHASES:
                    stage = f + "-" + phase
                    previous_config = records_root / model / v / stage / "config.json"
                    previous_status = previous_config.parent / "status.json"
                    if previous_status.exists() and previous_config.exists():
                        old_status = json.loads(previous_status.read_text(encoding="utf-8"))
                        if old_status.get("status") == "PASS":
                            old_p = json.loads(previous_config.read_text(encoding="utf-8"))
                            if old_p != p:
                                raise ValueError(
                                    "existing PASS uses a different scale/seed/steps/trace/options at %s; "
                                    "use separate output and records roots" % previous_status
                                )
                    rec = _prepare_stage(p, stage, records_root)
                    out = output_root / model / v / stage
                    item = _call_stage(p, phase, out, rec, shared_path,
                                       python_exec=python_exec, timeout=timeout,
                                       dry_run=dry_run, resume=resume)
                    results.append(item)
                    print("%s %s/%s/%s: %s" % (item["status"], model, v, stage, item.get("reason", "")), flush=True)
                if not skip_analysis:
                    _write_analysis(records_root, results, meta={
                        "frameworks": frameworks, "models": selected_models,
                        "steps": steps, "seed": seed, "perturb_eps": epsilon, "scale": scale,
                        "output_root": str(output_root), "records_root": str(records_root),
                        "dry_run": dry_run,
                    })
    return results

def main() -> int:
    parser = argparse.ArgumentParser(description="FrameDiff four native GPU software stacks")
    parser.add_argument("command", choices=["models", "variants", "run", "analyze"])
    parser.add_argument("--frameworks", default="all", help="all or comma-separated names")
    parser.add_argument("--models", dest="selected_models", default="qwen2", help="all or comma-separated models")
    parser.add_argument("--variants", default="", help="extra comma-separated variant names; ancestor always included")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--no-ancestor", action="store_true", help="scheduler-only: run selected variant without rerunning ancestor")
    parser.add_argument("--skip-analysis", action="store_true", help="scheduler-only: avoid concurrent writes to shared summary")
    parser.add_argument("--max-variants", type=int)
    parser.add_argument("--scale", choices=["paper", "smoke"], default="paper")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--records-root", type=Path, default=RECORDS_DEFAULT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--trace-components", action="store_true", help="capture real component-level output tensors in original res/ tree")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "models":
        print("\n".join(models()))
        return 0
    selected_models = _select(args.selected_models, models())
    if args.command == "variants":
        for m in selected_models:
            print(m + ": " + ", ".join(variants(m)))
        return 0
    if args.command == "analyze":
        records = list(args.records_root.glob("*/*/*/status.json"))
        results = [json.loads(x.read_text(encoding="utf-8")) for x in records]
        _write_analysis(args.records_root, results, meta={"reconstructed_from": str(args.records_root)})
        print(str(args.records_root / "analysis" / "summary.md"))
        return 0
    if args.steps < 1 or args.epsilon <= 0 or args.timeout <= 0:
        parser.error("steps, epsilon and timeout must all be positive")
    if args.scale == "paper" and args.steps < 2:
        parser.error("paper-scale needs >=2 steps for optimizer effects; use --scale smoke for one step")
    frameworks = _select(args.frameworks, list(FRAMEWORKS))
    requested_variants = [v for v in args.variants.split(",") if v]
    results = execute(
        frameworks=frameworks, selected_models=selected_models, requested_variants=requested_variants,
        all_variants=args.all_variants, scale=args.scale, steps=args.steps,
        seed=args.seed, epsilon=args.epsilon, output_root=args.output_root,
        records_root=args.records_root, python_exec=args.python, timeout=args.timeout,
        dry_run=args.dry_run, resume=args.resume, trace_components=args.trace_components,
        max_variants=args.max_variants, no_ancestor=args.no_ancestor,
        skip_analysis=args.skip_analysis,
    )
    return int(any(x["status"] == "FAILED" for x in results))


if __name__ == "__main__":
    raise SystemExit(main())
