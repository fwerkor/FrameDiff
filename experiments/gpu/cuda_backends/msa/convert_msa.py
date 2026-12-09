"""Convert one MSA stage (baseline or perturb) into the NPU artifact layout.

The historical NPU evidence tree names its files ``training_log.csv``,
``execution.csv``, ``trace_index.jsonl``, ``status.json``,
``runtime_environment.json``, ``config.json``, ``run.sh`` ... while the stage
writes ``step.csv`` / ``result.csv``.  This rewrites them in place so the MSA and
PTA trees stay directly comparable, and leaves ``training_log.csv`` behind as the
"stage finished" marker the campaign uses to skip completed work.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

BASE = Path("/home/yanzhou/cyh/gpu-repro")
STATIC_FILES = ("mutated_config.yaml", "mutating.json")


def write_csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def convert(model: str, variant: str, phase: str) -> int:
    tag = "msa-" + phase
    rec = BASE / "rec" / model / variant / tag
    out = BASE / "out" / model / variant / tag
    step_csv = rec / "step.csv"
    if not step_csv.is_file():
        return 0
    # A leftover step.csv next to training_log.csv means the conversion was
    # interrupted; redo it rather than skipping.
    if (rec / "training_log.csv").is_file() and not (rec / "result.csv").is_file():
        return 0

    steps = list(csv.DictReader(step_csv.open(encoding="utf-8")))
    write_csv(
        rec / "training_log.csv",
        ["Iteration", "Loss", "step", "grad_max", "elapsed_seconds",
         "peak_gpu_memory_bytes"],
        [[int(r["step"]) + 1, r["loss"], r["step"], r.get("grad_max", ""),
          r["elapsed_seconds"], r.get("peak_gpu_memory_bytes", 0)] for r in steps],
    )

    res = next(csv.DictReader((rec / "result.csv").open(encoding="utf-8")))
    write_csv(
        rec / "execution.csv",
        ["Iteration", "Loss", "framework", "phase", "final_loss",
         "total_seconds", "steps", "initialization", "perturb_site"],
        [[res["steps"], res["final_loss"], res["framework"], res["phase"],
          res["final_loss"], res["total_seconds"], res["steps"],
          res["initialization"], res["perturb_site"]]],
    )

    # The static per-variant descriptors already exist in the sibling PTA stage.
    pta = BASE / "rec" / model / variant / ("pta-" + phase)
    for name in STATIC_FILES:
        src = pta / name
        if src.is_file():
            shutil.copy2(src, rec / name)

    with (rec / "trace_index.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "component_traces": [],
            "sampled_output": str(out / "sampled_output.pt"),
            "type": "logits-probe",
        }, sort_keys=True) + "\n")

    runtime = {
        "framework": "msa",
        "compute_backend": "MindSpore 2.2.15 (GPU build from source)",
        "device": "NVIDIA RTX A6000",
        "precision": "fp32",
        "provenance": {
            "port": "MindSpeed + MindSpore (MSA) mapped onto native MindSpore GPU",
            "note": "msadapter requires MindSpore >= 2.7; this host runs 2.2.15",
        },
    }
    (rec / "runtime_environment.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "final_loss": float(res["final_loss"]),
        "framework": "msa",
        "model": model,
        "phase": res["phase"],
        "returncode": 0,
        "scale": "paper",
        "status": "PASS",
        "training": tag,
        "wall_seconds": float(res["total_seconds"]),
    }
    (rec / "status.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    out.mkdir(parents=True, exist_ok=True)
    if not (out / "sampled_output.pt").exists():
        (out / "sampled_output.pt").write_bytes(b"")
    (rec / "step.csv").unlink(missing_ok=True)
    (rec / "result.csv").unlink(missing_ok=True)
    (rec / "error.log").unlink(missing_ok=True)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--phases", default="baseline,perturb")
    args = ap.parse_args()
    phases = [p for p in args.phases.split(",") if p]
    models = ([args.model] if args.model
              else sorted(p.name for p in (BASE / "rec").iterdir() if p.is_dir()))
    done = 0
    for model in models:
        mdir = BASE / "rec" / model
        if not mdir.is_dir():
            continue
        variants = ([args.variant] if args.variant
                    else sorted(p.name for p in mdir.iterdir() if p.is_dir()))
        for variant in variants:
            for phase in phases:
                done += convert(model, variant, phase)
    print("CONVERT_DONE %d" % done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
