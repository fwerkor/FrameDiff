"""Torch forward-only reference with per-layer dumps, for bisecting MSA drift.

Runs a single sample (no data-parallel replication, no backward) so it fits on the
shared A6000, and mirrors the reference model construction exactly.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch


def main() -> int:
    prof = json.load(open(sys.argv[1]))
    sd_path, tok_path = sys.argv[2], sys.argv[3]
    rank = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    dump = sys.argv[5] if len(sys.argv) > 5 else "/tmp/torch_layers.npz"

    sys.path.insert(0, "/tmp/fd_up")
    from experiments.gpu.model_factory import build_hf_model

    raw = dict(np.load(sd_path))
    for k in list(raw):
        if k.startswith("__"):
            raw.pop(k)
    torch.manual_seed(prof["seed"])
    torch.cuda.manual_seed_all(prof["seed"])
    model = build_hf_model(prof).cuda().eval()
    missing, unexpected = model.load_state_dict(
        {k: torch.from_numpy(v) for k, v in raw.items()}, strict=False)
    if missing or unexpected:
        print("MISSING", missing[:5], "UNEXPECTED", unexpected[:5])

    bank = dict(np.load(tok_path))
    key = "step0_rank%d" % rank if ("step0_rank%d" % rank) in bank else "step0"
    tokens = torch.from_numpy(bank[key].astype(np.int64)).cuda()

    dumps = {}
    hooks = []
    layers = (model.transformer.h if hasattr(model, "transformer")
              else model.model.layers)
    for i, layer in enumerate(layers):
        def cap(_m, _i, out, i=i):
            dumps["L%d" % i] = out.detach().float().cpu().numpy()
        hooks.append(layer.register_forward_hook(cap))

    with torch.no_grad():
        out = model(input_ids=tokens, use_cache=False)
    logits = (out["logits"] if isinstance(out, dict) else out.logits).float()
    for h in hooks:
        h.remove()
    tg = tokens[:, 1:]
    ce = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        tg.reshape(-1), reduction="mean")
    print("TORCH_FWD_LOSS = %.9f" % float(ce))
    dumps["logits"] = logits.cpu().numpy()
    np.savez(dump, **dumps)
    print("dumped", len(dumps), "tensors to", dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
