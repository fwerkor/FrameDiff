"""Fill the MSA weight bank for every profile, using the PTA alignment record.

For a variant whose PTA run recorded ``shared-ancestor``, the reference stage
loaded the ancestor checkpoint with ``load_state_dict(..., strict=True)``, which
only succeeds when the key set and every shape match.  Such a variant therefore
starts from *exactly* the ancestor tensors, so the bank entry can be a byte copy
with per-profile metadata on top - no model construction needed.

Only the ``seed-initialized-structure-changed`` variants (and the ancestors) have
to be rebuilt from the seeded initialisation, so ``export_weights_v2.py`` runs
just for those.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import sys

import numpy as np

BASE = "/home/yanzhou/cyh/gpu-repro"
OUT = "/data/yanzhou/fd/msa-weights-v2"


def alignment(model: str, variant: str):
    path = os.path.join(BASE, "rec", model, variant, "pta-baseline", "execution.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    return (rows[-1].get("initialization") or "").strip() or None


def metadata(profile: dict):
    spec = profile.get("special") or {}
    rope = float(spec.get("rotary_base") or 10000.0)
    partial = float(spec.get("rotary_percent") or 1.0)
    # Mixtral is the only family here whose auxiliary balancing term enters the
    # training loss; every other family accumulates it per layer instead.
    aux = float(spec.get("moe_aux_loss_coeff") or 0.0) if profile.get("family") == "mixtral" else -1.0
    return rope, partial, aux


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(BASE, "profiles-v2", "*.json")))
    paths = [p for i, p in enumerate(paths) if i % args.shards == args.shard]

    import json
    copied = 0
    pending = []
    for path in paths:
        name = os.path.basename(path)[:-5]
        model, variant = name.split("-", 1)
        dest = os.path.join(OUT, name + ".npz")
        if os.path.isfile(dest) and not args.overwrite:
            continue
        with open(path, encoding="utf-8") as fh:
            prof = json.load(fh)
        state = alignment(model, variant)
        need_build = (variant == "ancestor" or state not in ("shared-ancestor",))
        if need_build:
            pending.append(name)
            continue
        src = os.path.join(OUT, model + "-ancestor.npz")
        if not os.path.isfile(src):
            pending.append(name)
            continue
        rope, partial, aux = metadata(prof)
        with np.load(src) as base:
            data = {k: base[k] for k in base.files if not k.startswith("__")}
        data["__rope_base__"] = np.float32(rope)
        data["__partial_rotary__"] = np.float32(partial)
        data["__router_aux_coef__"] = np.float32(aux)
        tmp = dest + ".tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, dest)
        copied += 1
        if copied % 50 == 0:
            print("copied %d pending %d" % (copied, len(pending)), flush=True)

    print("BANK_COPY_DONE copied=%d need_build=%d" % (copied, len(pending)))
    with open("/tmp/need_build_%d.txt" % args.shard, "w", encoding="utf-8") as fh:
        fh.write("\n".join(pending) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
