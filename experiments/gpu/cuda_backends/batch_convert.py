#!/usr/bin/env python3
"""Convert every GPU stage output tree into the NPU artifact layout.

Run over a whole model directory so `records/<model>/<variant>/<training>/`
contains exactly the NPU filenames.  The native GPU-only files (step.csv,
result.csv, trace_index.json) are folded into the NPU equivalents and removed so
the two evidence trees diff cleanly.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from make_npu_format import convert

# Roots default to the caller's working tree; override with --gpu-root/--npu-root.
GPU_ROOT = Path(".")
NPU_REF = Path(".")
NATIVE_ONLY = ("step.csv", "result.csv", "trace_index.json")


def convert_one(model: str, variant: str, framework: str, phase: str) -> str:
    training = f"{framework}-{phase}"
    rec = GPU_ROOT / "rec" / model / variant / training
    out = GPU_ROOT / "out" / model / variant / training
    if not (rec / "step.csv").is_file():
        return f"skip {variant} (no step.csv)"

    npu_rec = NPU_REF / "records" / model / variant / "pytorch-native-baseline"
    if not npu_rec.is_dir():
        npu_rec = NPU_REF / "records" / model / "ancestor" / "pytorch-native-baseline"

    convert(
        gpu_records=rec, gpu_output=out, npu_records=npu_rec,
        dest_records=rec, dest_output=out,
        framework=framework, model=model, phase=phase,
    )
    for name in NATIVE_ONLY:
        (rec / name).unlink(missing_ok=True)
    return f"ok   {variant}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-root", type=Path, default=Path("."),
                    help="root holding rec/ and out/")
    ap.add_argument("--npu-root", type=Path, default=Path("."),
                    help="root of the NPU evidence tree")
    ap.add_argument("model")
    ap.add_argument("framework", nargs="?", default="pta")
    ap.add_argument("phase", nargs="?", default="baseline")
    a = ap.parse_args()

    global GPU_ROOT, NPU_REF
    GPU_ROOT, NPU_REF = a.gpu_root, a.npu_root
    model, framework, phase = a.model, a.framework, a.phase
    base = GPU_ROOT / "rec" / model
    done = 0
    for variant_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        msg = convert_one(model, variant_dir.name, framework, phase)
        print(msg)
        if msg.startswith("ok"):
            done += 1
    print(f"converted {done} variant(s) for {model}/{framework}/{phase}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
