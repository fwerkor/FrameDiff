"""Torch forward with fine-grained per-component dumps for MSA bisecting."""
from __future__ import annotations

import json
import sys

import numpy as np
import torch


def main() -> int:
    prof = json.load(open(sys.argv[1]))
    sd_path, tok_path = sys.argv[2], sys.argv[3]
    dump = sys.argv[4] if len(sys.argv) > 4 else "/tmp/torch_parts.npz"

    sys.path.insert(0, "/tmp/fd_up")
    from experiments.gpu.model_factory import build_hf_model

    raw = dict(np.load(sd_path))
    for k in list(raw):
        if k.startswith("__"):
            raw.pop(k)
    torch.manual_seed(prof["seed"])
    torch.cuda.manual_seed_all(prof["seed"])
    model = build_hf_model(prof).cuda().eval()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in raw.items()}, strict=False)

    bank = dict(np.load(tok_path))
    key = "step0_rank0" if "step0_rank0" in bank else "step0"
    tokens = torch.from_numpy(bank[key].astype(np.int64)).cuda()

    out = {}
    hooks = []
    emb = model.get_input_embeddings()
    hooks.append(emb.register_forward_hook(
        lambda _m, _i, o: out.__setitem__("emb", o.detach().float().cpu().numpy())))
    backbone = (model.transformer if hasattr(model, "transformer") else model.model)
    layer0 = (backbone.h if hasattr(backbone, "h") else backbone.layers)[0]
    layer0_attn = getattr(layer0, "self_attn", None) or getattr(layer0, "attn", None)
    def _cap(name):
        def hook(_m, _i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            out[name] = t.detach().float().cpu().numpy()
        return hook
    hooks.append(layer0_attn.register_forward_hook(_cap("attn0")))
    layer0_mlp = getattr(layer0, "mlp", None) or getattr(layer0, "block_sparse_moe", None)
    hooks.append(layer0_mlp.register_forward_hook(_cap("mlp0")))
    if hasattr(layer0, "input_layernorm"):
        hooks.append(layer0.input_layernorm.register_forward_hook(
            lambda _m, _i, o: out.__setitem__("norm0", o.detach().float().cpu().numpy())))

    with torch.no_grad():
        res = model(input_ids=tokens, use_cache=False)
    for h in hooks:
        h.remove()
    logits = res["logits"] if isinstance(res, dict) else res.logits
    np.savez(dump, logits=logits.float().cpu().numpy(), **out)
    print("TORCH_PARTS", {k: tuple(v.shape) for k, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
