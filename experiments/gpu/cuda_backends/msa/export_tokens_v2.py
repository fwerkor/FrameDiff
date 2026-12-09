"""Export the per-step token bank with the same semantics the PTA stage uses.

The PTA stage generates ``torch.randint(2, vocab, (micro_bs, seq),
generator=g, device='cuda')`` with ``g.manual_seed(seed + step*997 +
sample_rank)``, where ``sample_rank`` is the data-parallel coordinate.  A CPU
generator produces a completely different stream, so the earlier bank made the
MSA runs consume different data than PTA and no loss could ever agree.

Each sample is stored as ``step{step}_rank{r}`` so the MSA runner can replay the
full data-parallel batch instead of a single shard.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="/home/yanzhou/cyh/gpu-repro/profiles-v2")
    ap.add_argument("--out", default="/home/yanzhou/cyh/gpu-repro/msa-tokens-v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.cuda.init()
    paths = sorted(glob.glob(os.path.join(args.profiles, "*.json")))
    made = 0
    for path in paths:
        name = os.path.basename(path)[:-5]
        dest = os.path.join(args.out, name + ".npz")
        if os.path.isfile(dest) and not args.overwrite:
            continue
        with open(path, encoding="utf-8") as fh:
            prof = json.load(fh)
        m = prof["model"]
        seq = int(m["seq_length"])
        vocab = int(m["vocab_size"])
        seed = int(prof["seed"])
        dp = int(prof["parallel"]["dp"])
        bank = {}
        for step in range(int(prof["steps"])):
            for r in range(dp):
                gen = torch.Generator(device=args.device)
                gen.manual_seed(seed + step * 997 + r)
                t = torch.randint(2, vocab, (int(prof["training"]["micro_batch_size"]), seq),
                                  generator=gen, device=args.device)
                bank["step%d_rank%d" % (step, r)] = t.cpu().numpy().astype(np.int32)
        tmp = dest + ".tmp.npz"
        np.savez(tmp, **bank)
        os.replace(tmp, dest)
        made += 1
        if made % 50 == 0:
            print("exported %d" % made, flush=True)
    print("TOKENS_DONE made=%d total=%d" % (made, len(paths)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
