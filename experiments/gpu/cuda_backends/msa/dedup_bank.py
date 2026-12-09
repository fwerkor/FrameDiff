"""Deduplicate the MSA weight bank into content-addressed weight files.

Many variants differ from their ancestor only in a runtime flag, so their
parameter tensors are bit-identical.  Storing one file per variant wasted a
terabyte; instead each distinct parameter set is written once and every variant
references it through a hard link, with the per-profile scalars kept in a small
JSON sidecar.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np

BASE = "/home/yanzhou/cyh/gpu-repro"
SRC = "/data/yanzhou/fd/msa-weights-v2"
DST = "/data/yanzhou/fd/msa-bank"
META = "/data/yanzhou/fd/bank-meta"


def alignment(model: str, variant: str):
    path = os.path.join(BASE, "rec", model, variant, "pta-baseline", "execution.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    return (rows[-1].get("initialization") or "").strip() or None


def weight_digest(path: str) -> str:
    """Hash the tensor payload only, ignoring the metadata scalars."""
    digest = hashlib.sha256()
    with np.load(path) as data:
        for key in sorted(data.files):
            if key.startswith("__"):
                continue
            array = data[key]
            digest.update(key.encode())
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(DST, exist_ok=True)
    os.makedirs(META, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(BASE, "profiles-v2", "*.json")))
    paths = [p for i, p in enumerate(paths) if i % args.shards == args.shard]
    seen = {}
    stats = {"new": 0, "linked": 0, "missing": 0}
    for path in paths:
        name = os.path.basename(path)[:-5]
        model, variant = name.split("-", 1)
        src = os.path.join(SRC, name + ".npz")
        if not os.path.isfile(src):
            stats["missing"] += 1
            continue
        with open(path, encoding="utf-8") as fh:
            prof = json.load(fh)
        spec = prof.get("special") or {}
        meta = {
            "rope_base": float(spec.get("rotary_base") or 10000.0),
            "partial_rotary": float(spec.get("rotary_percent") or 1.0),
            "router_aux_coef": (float(spec.get("moe_aux_loss_coeff") or 0.0)
                                if prof.get("family") == "mixtral" else -1.0),
            "alignment": alignment(model, variant),
        }
        with open(os.path.join(META, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1, sort_keys=True)
            fh.write("\n")

        digest = weight_digest(src)
        target = os.path.join(DST, digest + ".npz")
        link = os.path.join(DST, name + ".npz")
        if os.path.exists(link):
            continue
        if not os.path.isfile(target):
            # Strip the metadata scalars: they now come from the sidecar.
            with np.load(src) as data:
                payload = {k: data[k] for k in data.files if not k.startswith("__")}
            tmp = target + ".tmp.npz"
            np.savez(tmp, **payload)
            os.replace(tmp, target)
            stats["new"] += 1
        os.link(target, link)
        stats["linked"] += 1
        if (stats["new"] + stats["linked"]) % 25 == 0:
            print("bank %s" % stats, flush=True)
    print("BANK_DONE shard=%d %s" % (args.shard, stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
