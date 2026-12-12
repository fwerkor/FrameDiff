"""Verify every model's pack against its recorded reference, on CUDA.

For each model this unpacks the ancestor baseline pack, runs the generator, and
reports the worst deviation. Any model whose semantics differ (rotation, norm
placement, gating) shows up here as a non-trivial mismatch, which is the signal
to extend the generator rather than to weaken the check.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import msa_load  # noqa: E402

REF = Path("/tmp/fdart/fullnet")
THRESH = 1e-5


def unpack(tar: Path) -> Path:
    d = Path(tempfile.mkdtemp(prefix="vref_"))
    plain = d / "x.tar"
    subprocess.run(["zstd", "-d", "-q", "-f", str(tar), "-o", str(plain)], check=True)
    with tarfile.open(plain) as tf:
        tf.extractall(d)
    hits = list(d.rglob("*c1_embedding_operator*.pt"))
    plain.unlink(missing_ok=True)
    return hits[0].parent


def compare(model: str, refdir: Path, outdir: Path):
    import torch

    md = {f.name: f for f in outdir.glob("*.pt")}
    rd = {f.name: f for f in refdir.glob("*.pt")}
    worst = 0.0
    worst_name = ""
    bad = []
    for n in sorted(md.keys() & rd.keys()):
        a = torch.load(md[n], weights_only=False).float()
        try:
            b = torch.load(rd[n], weights_only=False).float()
        except ModuleNotFoundError:
            b = msa_load.load(rd[n])
        if a.shape != b.shape:
            bad.append((n, -1.0, f"{tuple(a.shape)} vs {tuple(b.shape)}"))
            continue
        d = float((a - b).abs().max())
        if d > worst:
            worst, worst_name = d, n
        if d >= THRESH:
            bad.append((n, d, ""))
    return len(md), len(rd), worst, worst_name, bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--variants", default="ancestor")
    ap.add_argument("--cuda", default="6")
    ap.add_argument("--report", default="/tmp/verify_all.json")
    a = ap.parse_args()

    models = [m for m in a.models.split(",") if m] or sorted(p.name for p in REF.glob("*"))
    rows = []
    for model in models:
        w = REF / model / "shared_weight.pth"
        tar = REF / model / a.variants / "pta-baseline.tar.zst"
        if not tar.exists():
            # Not every model has an ancestor pack; take any materialised one.
            cands = [p for p in sorted((REF / model).glob("*/pta-baseline.tar.zst"))
                     if p.stat().st_size > 1024]
            tar = cands[0] if cands else tar
        if not w.exists() or not tar.exists() or tar.stat().st_size < 1024:
            rows.append({"model": model, "status": "missing-input"})
            continue
        refdir = unpack(tar)
        outdir = Path(tempfile.mkdtemp(prefix=f"vout_{model}_"))
        tokens = HERE / f"tokens_{model}.json"
        if not tokens.exists():
            tokens = Path("/tmp/qwen2_tokens.json")
        cmd = [sys.executable, str(HERE / "emit137.py"), "--weights", str(w),
               "--tokens", str(tokens), "--ref", str(refdir),
               "--out", str(outdir)]
        env = dict(__import__("os").environ, CUDA_VISIBLE_DEVICES=a.cuda)
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            rows.append({"model": model, "status": "emit-failed",
                         "tail": (proc.stderr or "").strip().splitlines()[-3:]})
            continue
        nm, nr, worst, wname, bad = compare(model, refdir, outdir)
        rows.append({"model": model, "status": "ok" if not bad else "mismatch",
                     "mine": nm, "ref": nr, "worst": worst,
                     "worst_name": wname, "n_bad": len(bad),
                     "bad_sample": bad[:3]})
        flag = "OK " if not bad else "BAD"
        print(f"[{flag}] {model:12s} {nm}/{nr} worst={worst:.2e} "
              f"{'('+wname[:44]+')' if worst > THRESH else ''}")
    Path(a.report).write_text(json.dumps(rows, indent=1))
    ok = sum(1 for r in rows if r.get("status") == "ok")
    print(f"\n[summary] {ok}/{len(rows)} models match within {THRESH:g}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
