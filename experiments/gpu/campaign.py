"""One-command FrameDiff four-stack GPU campaign.

From the repo root:
  python -m experiments.gpu.campaign --root /large-disk/framediff-gpu

The first invocation freezes the exact source/config/parameter manifest,
audits the original mutations, preflights native CPU model construction,
checks framework imports and exclusive GPU occupancy, runs ancestor-dependent
CUDA jobs, and writes final analysis. Repeating the SAME command resumes.
No run can turn a semantically unsupported variant into a fake result.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import run, scheduler
from .manifest import create_manifest, markdown_summary, verify_manifest
from .profile import FRAMEWORKS, models, variants
from .reconcile_variants import audit_source_variants, markdown as source_markdown


@contextmanager
def _single_launcher(root: Path):
    """Prevent two operators from scheduling the same frozen output tree."""
    root.mkdir(parents=True, exist_ok=True)
    # Keep orchestration internals out of the public result root. The
    # Ascend artifact exposes only output/ and records/ as sibling trees.
    (root / "records").mkdir(parents=True, exist_ok=True)
    with (root / "records" / ".campaign.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another FrameDiff campaign is already running in " + str(root)) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({
            "host": socket.gethostname(), "pid": os.getpid(),
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        }) + "\n")
        handle.flush()
        yield


@contextmanager
def _terminate_with_cleanup():
    """Turn SIGTERM into Python unwinding so scheduler cleans child job groups."""
    old = signal.getsignal(signal.SIGTERM)
    def _terminate(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM: stop FrameDiff scheduler and children")
    signal.signal(signal.SIGTERM, _terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def _write_new(path: Path, data: str):
    """Do not quietly replace an existing experiment plan or option record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(data)


def _choice(text: str, known: list[str], label: str) -> list[str]:
    if text == "all":
        return list(known)
    values = text.split(",")
    if not values or len(set(values)) != len(values) or any(v not in known for v in values):
        raise ValueError("invalid " + label + ": " + text)
    return values


def _requested(args: argparse.Namespace, selection: dict | None) -> dict:
    available = models()
    selected = (list(selection) if selection is not None and args.models == "all"
                else _choice(args.models, available, "models"))
    frameworks = _choice(args.frameworks, list(FRAMEWORKS), "frameworks")
    gpus = [int(x) for x in args.gpus.split(",")]
    if len(set(gpus)) != len(gpus) or any(x < 0 for x in gpus):
        raise ValueError("GPU ids must be unique nonnegative indices")
    selected_variants = [] if not args.variants else args.variants.split(",")
    if selection is not None and selected_variants:
        raise ValueError("--variants and --selection-file are mutually exclusive")
    if selection is not None:
        if not isinstance(selection, dict) or not selection:
            raise ValueError("--selection-file must map model names to ordered variant lists")
        for name, names in selection.items():
            if name not in available or not isinstance(names, list) or any(not isinstance(v, str) for v in names):
                raise ValueError("invalid model-specific source selection")
    elif selected_variants:
        if any(not name for name in selected_variants):
            raise ValueError("empty variant in --variants")
        for name in selected:
            if set(selected_variants) - set(variants(name)):
                raise ValueError("unknown variant(s) for " + name)
    return {
        "selected_models": selected,
        "selected_frameworks": frameworks,
        "all_variants": selection is None and not selected_variants,
        "selected_variants": selected_variants,
        "selection_by_model": selection,
        "scale": args.scale,
        "gpu_ids": gpus,
        "workers": args.workers,
        "steps": args.steps,
        "seed": args.seed,
        "epsilon": args.epsilon,
    }


def _frozen_plan(root: Path, requested: dict) -> dict:
    folder = root / "records" / "plan"
    legacy = root / "plan"
    if legacy.is_dir() and not folder.exists():
        # Preserve an existing frozen source/seed contract on upgrade:
        # never silently generate a fresh manifest for the same output root.
        folder.parent.mkdir(parents=True, exist_ok=True)
        legacy.rename(folder)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_manifest(manifest)
        for field, value in requested.items():
            if manifest[field] != value:
                raise ValueError(
                    "frozen campaign conflicts with requested " + field + "; "
                    "repeat the original command or choose a new --root"
                )
        # Recovery from a crash after freezing but before writing audit files:
        # the immutable manifest remains authoritative; missing reports may
        # be reconstructed from the verified source tree.
        if not (folder / "source_audit.json").exists() or not (folder / "source_audit.md").exists():
            original = audit_source_variants()
            (folder / "source_audit.json").write_text(
                json.dumps(original, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (folder / "source_audit.md").write_text(
                source_markdown(original), encoding="utf-8"
            )
        if not (folder / "summary.md").exists():
            (folder / "summary.md").write_text(
                markdown_summary(manifest), encoding="utf-8"
            )
        return manifest
    manifest = create_manifest(
        requested["selected_models"], requested["selected_frameworks"],
        scale=requested["scale"], gpu_ids=requested["gpu_ids"],
        workers=requested["workers"], seed=requested["seed"],
        steps=requested["steps"], perturb_eps=requested["epsilon"],
        all_variants=requested["all_variants"],
        selected_variants=requested["selected_variants"],
        selection_by_model=requested["selection_by_model"],
    )
    verify_manifest(manifest)
    # Freeze first; if the process is interrupted while writing supplemental
    # audit reports, the next run can recover them under the same source hash.
    _write_new(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    original = audit_source_variants()
    _write_new(folder / "source_audit.json", json.dumps(original, ensure_ascii=False, indent=2) + "\n")
    _write_new(folder / "source_audit.md", source_markdown(original))
    _write_new(folder / "summary.md", markdown_summary(manifest))
    return manifest


def _tasks_from_manifest(manifest: dict) -> list[scheduler.Task]:
    return [
        scheduler.Task(
            item["model"], item["framework"], item["variant"], item["world_size"],
            tuple(item["reasons"]) if item["status"] == "UNSUPPORTED" else (),
        )
        for item in manifest["jobs"]
    ]


def _check_frameworks(manifest: dict, framework_env: dict):
    """Check every needed interpreter, not just the launcher's Python."""
    if not isinstance(framework_env, dict) or set(framework_env) - set(FRAMEWORKS):
        raise ValueError("unknown framework or invalid JSON in --framework-env")
    environment_versions = {}
    for name in manifest["selected_frameworks"]:
        if not isinstance(framework_env.get(name, {}), dict):
            raise ValueError("framework-env entries must be objects")
        if not any(j["framework"] == name and j["status"] == "PLANNED" for j in manifest["jobs"]):
            continue
        config = framework_env.get(name, {})
        interpreter = str(config.get("python") or sys.executable)
        required = {
            "pytorch-native": ("torch", "transformers"),
            "deepspeed": ("torch", "transformers", "deepspeed"),
            "megatron-core": ("torch", "megatron.core"),
            "transformers-accelerate": ("torch", "transformers", "accelerate"),
        }[name]
        source = (
            "import importlib,importlib.metadata,json,sys,torch;"
            "assert torch.cuda.is_available(),'CUDA unavailable';"
            + ";".join("importlib.import_module(" + repr(pkg) + ")" for pkg in required)
            + ";print('FRAMEDIFF_ENV_JSON='+json.dumps({"
            "'python':sys.executable,'python_version':sys.version.split()[0],"
            "'torch':torch.__version__,'cuda_runtime':torch.version.cuda,"
            "'packages':{x:importlib.metadata.version(x) for x in "
            + repr([p for p in ("transformers", "deepspeed", "accelerate", "megatron-core")
                    if p.replace("-", ".") in required or p in required])
            + "}},sort_keys=True))"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [
            str(run.EXPERIMENTS_ROOT.parent),
            str(config.get("pythonpath", "")),
            env.get("PYTHONPATH", ""),
        ]))
        try:
            result = subprocess.run(
                [interpreter, "-c", source], env=env,
                capture_output=True, text=True, timeout=120, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("framework environment check failed for " + name + ": " + str(exc)) from exc
        if result.returncode:
            raise RuntimeError(
                name + " environment is not ready (interpreter " + interpreter + "):\n"
                + result.stderr[-1800:] + result.stdout[-800:]
            )
        snapshots = [
            line[len("FRAMEDIFF_ENV_JSON="):]
            for line in result.stdout.splitlines()
            if line.startswith("FRAMEDIFF_ENV_JSON=")
        ]
        if len(snapshots) != 1:
            raise RuntimeError("missing environment provenance report from " + name)
        environment_versions[name] = json.loads(snapshots[0])
        environment_versions[name]["extra_pythonpath"] = str(config.get("pythonpath", ""))
        print("ENV PASS", name, interpreter, flush=True)
    return environment_versions


def _check_gpus(gpu_ids: list[int]):
    used = scheduler._gpu_memory_used()
    absent = set(gpu_ids) - set(used)
    if absent:
        raise RuntimeError("requested NVIDIA GPUs do not exist: " + repr(sorted(absent)))
    occupied = {i: used[i] for i in gpu_ids if used[i] > 256}
    if occupied:
        raise RuntimeError(
            "GPU is already occupied; aborting without launching: " + repr(occupied)
        )


def archive_finished_root(root: Path, *, keep_component_tensors: bool = False) -> dict:
    """Pack a completed campaign root into a portable archive.

    The Ascend result layout stays exactly as written; the archive is a single
    compressed bundle alongside it so a long campaign does not accumulate
    per-run tensors on the working volume indefinitely.
    """
    import shutil
    import tarfile

    root = Path(root)
    if not root.is_dir():
        raise ValueError("archive source is not a directory: " + str(root))
    archive = root.parent / (root.name + ".tar.gz")
    skip_component_dirs = not keep_component_tensors
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            relative = path.relative_to(root)
            if skip_component_dirs and "rq1_diff" in relative.parts:
                # Component tensors dominate the size and are only needed while
                # RQ1/RQ2 diffs are being computed.
                continue
            handle.add(path, arcname=str(relative))
    return {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "component_tensors_included": keep_component_tensors,
    }


def _check_preflight(root: Path, manifest: dict, *, skip_cpu_preflight: bool):
    if skip_cpu_preflight or not any(
        j["framework"] in ("pytorch-native", "deepspeed", "transformers-accelerate")
        and j["status"] == "PLANNED" for j in manifest["jobs"]
    ):
        print("CPU native HF constructor preflight not requested/applicable", flush=True)
        return
    target = root / "records" / "plan" / "cpu_model_preflight.json"
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        if old.get("manifest_sha256") == manifest["manifest_sha256"] and not old.get("failed", 1):
            print("CPU model preflight reused:", target, flush=True)
            return
    from .validate_models import audit
    report = audit(manifest["selected_models"], scale="smoke", forward=True)
    failures = [x for x in report["records"] if x["status"] != "BUILT"]
    payload = {
        "manifest_sha256": manifest["manifest_sha256"],
        "failed": len(failures),
        "model_constructor_results": report,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError(
            "%d native model preflight failures; see %s" % (len(failures), target)
        )
    print("CPU model preflight PASS:", len(report["records"]), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One command: audit -> freeze -> preflight -> GPU scheduler -> analysis -> resume"
    )
    parser.add_argument("--root", type=Path, required=True, help="experiment root, containing exactly output/ and records/")
    parser.add_argument("--models", default="all")
    parser.add_argument("--frameworks", default="all")
    parser.add_argument("--variants", default="", help="optional common variant names; omit for all original variants")
    parser.add_argument("--selection-file", type=Path, help="optional reviewed model-specific variant selection JSON")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=8, help="maximum concurrent jobs (default: 8; actual concurrency limited by free GPUs)")
    parser.add_argument("--scale", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--timeout", type=int, default=3600, help="per training stage timeout in seconds")
    parser.add_argument("--framework-env", type=Path, help="JSON map of framework -> Python/PYTHONPATH")
    parser.add_argument("--trace-components", action="store_true")
    parser.add_argument("--skip-cpu-preflight", action="store_true", help="avoid constructor-only CPU preflight")
    parser.add_argument("--dry-run", action="store_true", help="build and verify frozen plan without CUDA/import tests")
    parser.add_argument("--require-all-supported", action="store_true",
                        help="refuse to launch if any task has no faithful CUDA mapping")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.workers < 1 or args.epsilon <= 0 or args.timeout < 1:
        parser.error("steps/workers/epsilon/timeout must be positive")
    root = args.root.expanduser().resolve()
    if root in (run.OUTPUT_DEFAULT.resolve(), run.RECORDS_DEFAULT.resolve()):
        parser.error("choose a dedicated isolated --root, not the historical output directory")
    selection = (json.loads(args.selection_file.read_text(encoding="utf-8"))
                 if args.selection_file else None)
    try:
        requested = _requested(args, selection)
        with _single_launcher(root):
            manifest = _frozen_plan(root, requested)
            options = root / "records" / "plan" / "runtime_options.json"
            current_options = {"trace_components": args.trace_components}
            if options.exists():
                if json.loads(options.read_text(encoding="utf-8")) != current_options:
                    raise ValueError(
                        "trace-components changed for frozen campaign; choose another --root"
                    )
            else:
                _write_new(options, json.dumps(current_options, indent=2) + "\n")
            tasks = _tasks_from_manifest(manifest)
            supported = manifest["status_counts"].get("PLANNED", 0)
            unsupported = manifest["status_counts"].get("UNSUPPORTED", 0)
            print(
                "FROZEN", root, "tasks=", len(tasks), "planned=", supported,
                "unsupported=", unsupported, "stages=", manifest["training_stages"],
                flush=True,
            )
            if args.require_all_supported and unsupported:
                raise RuntimeError(
                    "%d tasks have no verified native CUDA mapping; "
                    "strict mode refuses to misreport a complete campaign" % unsupported
                )
            report = scheduler.run_campaign(
                tasks, gpu_ids=manifest["gpu_ids"], workers=manifest["workers"],
                root=root / "output", records=root / "records",
                scale=manifest["scale"], steps=manifest["steps"], seed=manifest["seed"],
                epsilon=manifest["epsilon"], trace_components=args.trace_components,
                timeout=args.timeout, framework_env={}, dry_run=True,
                resume=True, allow_busy=False,
            )
            assert report["planned_tasks"] == manifest["logical_jobs"]
            if args.dry_run:
                print("DRY RUN COMPLETE (no GPU accessed)", flush=True)
                return 0
            frameworks = (json.loads(args.framework_env.read_text(encoding="utf-8"))
                          if args.framework_env else {})
            environment_versions = _check_frameworks(manifest, frameworks)
            _check_gpus(manifest["gpu_ids"])
            free = shutil.disk_usage(root).free
            # Require headroom proportional to the frozen plan, so a large matrix
            # cannot fill the volume halfway through. A small plan needs only a
            # small margin: a flat multi-gigabyte floor would reject a two-task
            # dry qualification on a normal CI runner.
            needed = int(manifest.get("estimated_output_bytes", 0))
            required = max(512 * 1024 ** 2, int(needed * 1.25))
            if free < required:
                raise RuntimeError(
                    "insufficient free space at %s: %.1f GiB free, plan needs about "
                    "%.1f GiB (estimated output plus headroom)"
                    % (root, free / 1024 ** 3, required / 1024 ** 3)
                )
            _check_preflight(root, manifest, skip_cpu_preflight=args.skip_cpu_preflight)
            # A competing workload may have started while CPU preflight ran.
            _check_gpus(manifest["gpu_ids"])
            environment_lock = root / "records" / "plan" / "environment_lock.json"
            if environment_lock.exists():
                if json.loads(environment_lock.read_text(encoding="utf-8")) != environment_versions:
                    raise RuntimeError(
                        "native framework versions or interpreter paths changed since campaign "
                        "start; use a new --root rather than mixing numerical environments"
                    )
            else:
                _write_new(
                    environment_lock,
                    json.dumps(environment_versions, indent=2, sort_keys=True) + "\n",
                )
            with _terminate_with_cleanup():
                report = scheduler.run_campaign(
                    tasks, gpu_ids=manifest["gpu_ids"], workers=manifest["workers"],
                    root=root / "output", records=root / "records",
                    scale=manifest["scale"], steps=manifest["steps"], seed=manifest["seed"],
                    epsilon=manifest["epsilon"], trace_components=args.trace_components,
                    timeout=args.timeout, framework_env=frameworks,
                    dry_run=False, resume=True, allow_busy=False,
                )
            counts = dict(Counter(report["task_results"].values()))
            print("CAMPAIGN COMPLETE", counts, flush=True)
            print("RESULTS:", root / "records" / "analysis" / "summary.md", flush=True)
            print(
                "Note: UNSUPPORTED variants were recorded but not numerically evaluated.",
                flush=True,
            )
            return int(any(
                status in ("FAILED", "BLOCKED", "INCOMPLETE")
                for status in report["task_results"].values()
            ))
    except KeyboardInterrupt:
        print("FrameDiff campaign interrupted; stopped child jobs; rerun to resume",
              file=sys.stderr, flush=True)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print("FrameDiff campaign aborted:", exc, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
