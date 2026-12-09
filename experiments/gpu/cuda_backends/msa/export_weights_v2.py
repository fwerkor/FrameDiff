"""Export the initial state dict the PTA stage would actually train from.

The PTA stage does::

    torch.manual_seed(p["seed"]); torch.cuda.manual_seed_all(p["seed"])
    model = build_hf_model(p)

and only then tries to load the shared ancestor checkpoint.  For every variant
whose parameter structure changed, that load fails and the run keeps the
*seeded fresh initialisation* (recorded as ``seed-initialized-structure-changed``
in the PTA execution record).  Slicing the ancestor weights instead - which is
what the previous bank did - silently installs weights the reference never had.

This exporter reuses the reference ``model_factory`` itself, so the geometry and
the seeded initialisation are identical by construction.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/tmp/fd_up")

SPECIAL_KEYS = {
    "__rope_base__": "rope_base",
    "__partial_rotary__": "rope_base",  # placeholder, filled per family below
}


def _rope_base(profile: dict) -> float:
    spec = profile.get("special") or {}
    return float(spec.get("rotary_base") or 10000.0)


def _partial(profile: dict) -> float:
    spec = profile.get("special") or {}
    return float(spec.get("rotary_percent") or 1.0)


def _pta_alignment(profile: dict):
    """Read the alignment the PTA run logged for this variant, if it ran."""
    model_name = profile["model_name"]
    variant = profile["variant_name"]
    path = ("/home/yanzhou/cyh/gpu-repro/rec/%s/%s/pta-baseline/execution.csv"
            % (model_name, variant))
    if not os.path.isfile(path):
        return None
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        value = (rows[-1].get("initialization") or "").strip()
        return value or None
    except (OSError, IndexError):
        return None


def _aux_coef(profile: dict) -> float:
    moe = profile.get("moe") or {}
    spec = profile.get("special") or {}
    families = ("mixtral",)
    if profile.get("family") in families:
        return float(spec.get("moe_aux_loss_coeff") or 0.0)
    return -1.0


def export_one(profile_path: str, shared_path: str, dest: str) -> str:
    from experiments.gpu.model_factory import build_hf_model

    with open(profile_path, encoding="utf-8") as fh:
        prof = json.load(fh)
    torch.manual_seed(prof["seed"])
    torch.cuda.manual_seed_all(prof["seed"])
    model = build_hf_model(prof)
    model.eval()

    # Match the alignment the PTA run actually recorded: a variant whose
    # parameter structure differs keeps the seeded fresh initialisation, and only
    # a structurally identical one inherits the shared ancestor weights.
    recorded = _pta_alignment(prof)
    alignment = recorded or "seed-initialized-no-shared-weight"
    if prof["variant_name"] == "ancestor":
        alignment = "seed-identical"
    elif recorded in ("shared-ancestor", "seed-identical"):
        state = torch.load(shared_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    elif recorded == "seed-initialized-structure-changed" and os.path.isfile(shared_path):
        # Reproduce the reference exactly: it calls
        # ``load_state_dict(state, strict=True)`` and only *reports* the failure
        # afterwards. torch has already copied every key whose shape matches, so
        # the surviving state is a mixture of the ancestor tensors and the seeded
        # fresh initialisation - not a clean re-init.
        state = torch.load(shared_path, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state, strict=True)
        except (RuntimeError, KeyError):
            pass

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    sd["__rope_base__"] = np.float32(_rope_base(prof))
    sd["__partial_rotary__"] = np.float32(_partial(prof))
    sd["__router_aux_coef__"] = np.float32(_aux_coef(prof))
    tmp = dest + ".tmp.npz"
    np.savez(tmp, **sd)
    os.replace(tmp, dest)
    return alignment


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="/home/yanzhou/cyh/gpu-repro/profiles-v2")
    ap.add_argument("--shared-root",
                    default="/home/yanzhou/cyh/gpu-repro/out")
    ap.add_argument("--out", default="/data/yanzhou/fd/msa-weights-v2")
    ap.add_argument("--only", default=None, help="single <model>-<variant> name")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--list", default=None, help="file with one <model>-<variant> per line")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.profiles, "*.json")))
    if args.only:
        paths = [p for p in paths if os.path.basename(p) == args.only + ".json"]
    if args.list:
        with open(args.list, encoding="utf-8") as fh:
            wanted = [l.strip() for l in fh if l.strip()]
        index = {os.path.basename(p)[:-5]: p for p in paths}
        paths = [index[n] for n in wanted if n in index]
    else:
        paths = [p for i, p in enumerate(paths) if i % args.shards == args.shard]
    made = 0
    align = {}
    failures = []
    for path in paths:
        name = os.path.basename(path)[:-5]
        dest = os.path.join(args.out, name + ".npz")
        if os.path.isfile(dest) and not args.overwrite:
            continue
        model_name = name.split("-")[0]
        shared = os.path.join(args.shared_root, model_name, "shared_weight.pth")
        try:
            status = export_one(path, shared, dest)
        except Exception as exc:                       # noqa: BLE001
            # Variants the reference itself rejects stay unsupported; record the
            # reason so they are not silently mistaken for finished runs.
            status = "unsupported: " + str(exc).strip().splitlines()[-1][:120]
            with open(os.path.join(args.out, "_unsupported.log"), "a",
                      encoding="utf-8") as fh:
                fh.write("%s\t%s\n" % (name, status))
            failures.append(name)
        align[status] = align.get(status, 0) + 1
        made += 1
        if made % 25 == 0:
            print("exported %d %s" % (made, align), flush=True)
    print("WEIGHTS_DONE made=%d %s unsupported=%d" % (made, align, len(failures)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
