"""Torch reference for the reference module's own native architectures.

Identical weights, identical tokens, identical two-step AdamW schedule - only the
framework differs, so any residual gap is a defect in the MindSpore reimplementation.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/tmp/fd_up")

def main() -> int:
    prof = json.load(open(sys.argv[1]))
    sd_path, tok_path = sys.argv[2], sys.argv[3]
    phase = sys.argv[4] if len(sys.argv) > 4 else "baseline"

    from experiments.gpu.model_factory import build_hf_model

    raw = dict(np.load(sd_path))
    meta = {k: float(raw.pop(k)) for k in list(raw) if k.startswith("__")}
    torch.manual_seed(prof["seed"])
    torch.cuda.manual_seed_all(prof["seed"])
    model = build_hf_model(prof).cuda()
    state = {k: torch.from_numpy(v) for k, v in raw.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("MISSING", missing[:5], "UNEXPECTED", unexpected[:5])
    tr = prof["training"]
    opt = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"],
                            betas=(tr["adam_beta1"], tr["adam_beta2"]),
                            eps=tr["adam_eps"], weight_decay=tr["weight_decay"])
    eps = float(prof["perturb_eps"]) if phase == "perturb" else 0.0
    bank = dict(np.load(tok_path))
    dp = int(prof["parallel"]["dp"])

    for step in range(prof["steps"]):
        tokens_all = [torch.from_numpy(bank[f"step{step}_rank{r}"].astype(np.int64)).cuda()
                      for r in range(dp)]
        h = None
        if eps:
            emb = model.get_input_embeddings()

            def hook(_m, _i, out, eps=eps):
                return out + eps
            h = emb.register_forward_hook(hook)
        opt.zero_grad(set_to_none=True)
        local = None
        for r, tok in enumerate(tokens_all):
            out = model(input_ids=tok, labels=tok, use_cache=False)
            loss = out["loss"] if isinstance(out, dict) else out.loss
            loss = loss.float().mean() if loss.dim() else loss.float()
            (loss / dp).backward()
            if r == 0:
                local = float(loss.detach())
        if h is not None:
            h.remove()
        opt.step()
        print("REF_STEP step=%d loss=%.9f" % (step, local), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
