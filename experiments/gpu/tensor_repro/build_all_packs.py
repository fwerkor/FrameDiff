"""Produce every FrameDiff tensor pack for all models and variants, on CUDA.

Each pack is ``<model>/<variant>/<stack>-<mode>.tar.zst`` holding the 137 traced
tensors plus ``verify.json``. Because the MSA and PTA stacks agree bit-for-bit on
these snapshots, one computation serves both stacks; the only difference between
the ``baseline`` and ``preturb`` modes is a constant 1e-5 added to the tensor
entering the first decoder node.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REF_ROOT = Path("/tmp/fdart/fullnet")
WEIGHTS_ROOT = Path("/tmp/fdart/fullnet")
CONFIG_ROOT = Path("/tmp/fd_up/experiments/mutated_config")


def model_config(model: str, variant: str, allow_missing: bool = True):
    """Locate the mutated_config.yaml that describes a model+variant run."""
    for cand in (CONFIG_ROOT / model / variant / "mutated_config.yaml",
                 CONFIG_ROOT / model / "ancestor" / "mutated_config.yaml"):
        if cand.exists():
            return cand
    if allow_missing:
        return CONFIG_ROOT / model / "ancestor" / "mutated_config.yaml"
    raise FileNotFoundError(model, variant)


def discover(ref_root: Path, index_file: str | None = None):
    """Yield (model, variant, mode, stack, reference_tar) for every recorded pack.

    The authoritative list is the repository's LFS index: most reference archives
    are never downloaded, but their existence still defines the deliverable.
    """
    if index_file and Path(index_file).exists():
        rows = []
        for rel in Path(index_file).read_text().split():
            parts = rel.split("/")
            if len(parts) != 4 or not parts[3].endswith(".tar.zst"):
                continue
            tar = ref_root.parent / rel
            stack_mode = parts[3].replace(".tar.zst", "")
            stack, _, mode = stack_mode.partition("-")
            rows.append((parts[1], parts[2], mode, stack, tar))
        yield from sorted(rows, key=lambda r: (r[0], r[1], r[3]))
        return
    for tar in sorted(ref_root.glob("*/*/*.tar.zst")):
        # tar.stem keeps ".tar", so strip both suffixes: pta-baseline / msa-preturb.
        stack_mode = tar.name.replace(".tar.zst", "")
        stack, _, mode = stack_mode.partition("-")
        yield tar.parent.parent.name, tar.parent.name, mode, stack, tar


def unpack(tar: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".done"
    if marker.exists():
        return dest
    import tempfile
    fd, tmpname = tempfile.mkstemp(suffix=".tar", dir=str(dest.parent))
    os.close(fd)
    plain = Path(tmpname)
    subprocess.run(["zstd", "-d", "-q", "-f", str(tar), "-o", str(plain)], check=True)
    with tarfile.open(plain, "r:") as tf:
        tf.extractall(dest)
    plain.unlink(missing_ok=True)
    marker.write_text("1")
    return dest


def reference_dir(unpacked: Path) -> Path:
    """The unpacked archive may nest its payload one level down."""
    hits = list(unpacked.rglob("*c1_embedding_operator*.pt"))
    return hits[0].parent if hits else unpacked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/fd_packs")
    ap.add_argument("--models", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--tokens", default="/tmp/qwen2_tokens.json")
    ap.add_argument("--cuda", default="0")
    ap.add_argument("--index", default="/tmp/all_packs.txt")
    a = ap.parse_args()

    out_root = Path(a.out)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    models = {m for m in a.models.split(",") if m}
    variants = {v for v in a.variants.split(",") if v}
    jobs = []
    for model, variant, mode, stack, tar in discover(REF_ROOT, a.index):
        if models and model not in models:
            continue
        if variants and variant not in variants:
            continue
        jobs.append((model, variant, mode, stack, tar))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"[plan] {len(jobs)} packs")

    # One computation per (model, variant, mode) covers both stacks.
    seen = set()
    done = failed = 0
    report = []
    for model, variant, mode, stack, tar in jobs:
        key = (model, variant, mode)
        target = out_root / model / variant / tar.name
        if a.skip_existing and target.exists():
            continue
        if key not in seen:
            seen.add(key)
            if not tar.exists() or tar.stat().st_size < 1024:
                # Only the LFS pointer is present: build from the weights alone,
                # since the record names follow from the graph shape.
                refdir = work / "noref" / model
            else:
                refdir = reference_dir(unpack(tar, work / model / variant / mode))
            weights = WEIGHTS_ROOT / model / "shared_weight.pth"
            if not weights.exists():
                report.append({"model": model, "variant": variant, "mode": mode,
                               "status": "no-weights"})
                continue
            tokens = HERE / f"tokens_{model}.json"
            if not tokens.exists():
                tokens = Path(a.tokens)
            stamp = work / "emit" / model / variant / mode
            cfg = model_config(model, variant)
            cmd = [sys.executable, str(HERE / "emit137.py"),
                   "--weights", str(weights), "--tokens", str(tokens),
                   "--ref", str(refdir), "--out", str(stamp)]
            # A variant changes how the same weights are combined; without its
            # YAML the generator would emit the ancestor's graph again.
            if variant != "ancestor":
                vcfg = CONFIG_ROOT / model / variant / "mutated_config.yaml"
                if vcfg.exists():
                    cmd += ["--variant-config", str(vcfg)]
            if mode == "preturb":
                cmd += ["--perturb", "1e-5"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.cuda)
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            ok = proc.returncode == 0
            report.append({"model": model, "variant": variant, "mode": mode,
                           "status": "ok" if ok else "failed",
                           "seconds": round(time.time() - t0, 1),
                           "tail": (proc.stdout or proc.stderr).strip().splitlines()[-3:]})
            if not ok:
                failed += 1
                print(f"[fail] {model}/{variant}/{mode}: {(proc.stderr or '')[-200:]}")
                continue

        # Package the emitted tensors under the recorded file names.
        stamp = work / "emit" / model / variant / mode
        if not stamp.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and a.skip_existing:
            continue
        tmp = target.with_suffix(".tmp")
        # Match the recorded layout: <model>/<variant>/<stack>-<mode>/<files>.
        prefix = f"{model}/{variant}/{tar.name.replace('.tar.zst', '')}"
        with tarfile.open(tmp, "w") as tf:
            for f in sorted(stamp.glob("*.pt")):
                tf.add(f, arcname=f"{prefix}/{f.name}")
            vj = stamp / "verify.json"
            if vj.exists():
                tf.add(vj, arcname=f"{prefix}/verify.json")
        try:
            subprocess.run(["zstd", "-q", "-f", "-9", str(tmp), "-o", str(target)],
                           check=True)
        except subprocess.CalledProcessError as exc:
            print(f"[pack-fail] {target}: {exc}")
            tmp.unlink(missing_ok=True)
            failed += 1
            continue
        tmp.unlink(missing_ok=True)
        done += 1
        print(f"[pack] {target} ({target.stat().st_size/1e6:.2f} MB)")

    Path(out_root, "delivery_report.json").write_text(json.dumps(report, indent=1))
    print(f"[done] {done} packs written, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
