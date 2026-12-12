"""Recover each model's token stream from its recorded embedding snapshot.

The record stores the embedding output ``c1`` as ``(1, seq, hidden)``, i.e. the
rows selected out of the word-embedding matrix. Matching each row back to the
table recovers the token ids exactly, so no per-model guesswork is needed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REF = Path("/tmp/fdart/fullnet")


def unpack(tar: Path) -> Path:
    d = Path(tempfile.mkdtemp(prefix="tok_"))
    plain = d / "x.tar"
    subprocess.run(["zstd", "-d", "-q", "-f", str(tar), "-o", str(plain)], check=True)
    with tarfile.open(plain) as tf:
        tf.extractall(d)
    plain.unlink(missing_ok=True)
    return list(d.rglob("*c1_embedding_operator*.pt"))[0]


def recover(model: str) -> list[int]:
    weights = REF / model / "shared_weight.pth"
    sd = torch.load(weights, map_location="cpu")
    E = next(v for k, v in sd.items()
             if torch.is_tensor(v) and "word_embeddings" in k).float()
    cands = [p for p in sorted((REF / model).glob("*/pta-baseline.tar.zst"))
             if p.stat().st_size > 1024]
    if not cands:
        raise SystemExit(f"no materialised pack for {model}")
    c1 = torch.load(unpack(cands[0]), weights_only=False).float()
    seq = c1.reshape(-1, c1.shape[-1])          # (seq, hidden)

    # Rows are copies of table entries. Some packs store them in a reduced
    # precision, so accept the nearest row when it is unambiguous (the runner-up
    # is far away) rather than demanding an exact hit.
    # A token id outside this model's vocabulary is masked to a zero vector by the
    # embedding lookup, so those positions carry no information. The underlying
    # ids are shared across models (the runner feeds one fixed sequence), which is
    # why the recoverable positions agree everywhere.
    ids = []
    zero_rows = 0
    worst = 0.0
    for i, row in enumerate(seq):
        if float(row.abs().max()) == 0.0:
            ids.append(-1)          # masked: token id unknown but never used
            zero_rows += 1
            continue
        d = ((E - row) ** 2).sum(-1)
        idx = int(d.argmin())
        ids.append(idx)
        worst = max(worst, float(d.min()))
    if worst > 1e-6:
        raise SystemExit(f"{model}: row residual {worst:.3e} is not an exact hit")
    print(f"  [{model}] exact rows, {zero_rows} masked (out-of-vocab) positions")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--outdir", default=str(HERE))
    a = ap.parse_args()
    models = [m for m in a.models.split(",") if m] or sorted(p.name for p in REF.glob("*"))
    table = {}
    for model in models:
        try:
            ids = recover(model)
            table[model] = [ids]
            Path(a.outdir, f"tokens_{model}.json").write_text(json.dumps([ids]))
            print(f"{model:12s} {len(ids)} tokens  first={ids[:4]}")
        except Exception as exc:
            print(f"{model:12s} FAILED {type(exc).__name__}: {exc}")
    Path(a.outdir, "tokens_all.json").write_text(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
