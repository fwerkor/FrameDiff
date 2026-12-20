"""Full trace generator for geometry-mutated variants (qwen2 / GQA / TP).

Rules (verified on qwen2 config_num_query_groups_half):
  * NPU-initialised per-rank weights supply the *shapes-changed* weights
    (qkv, proj, ffn) for every node/layer (rank0 for the recorded c3 etc.)
  * Shapes divisible → ancestor shared weight adapts (repeat/slice) —
    in particular linear_proj  (896,116) → (896,232) = Wp.repeat(1,2)
  * c12 = 8 * Σ_r core_r @ Wp_T ; c13 = 8 * gelu(rms(x)g2 @ A1.T) @ A2.T
    with A1/A2 ancestor fc1/fc2 (TP sliced sum == the full product)
  * c14 = c11 + c12 + c13
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import record_names  # noqa: E402


def rms(t, eps=1e-6):
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)


def rope_tables(seq, dim, base):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    f = torch.outer(torch.arange(seq, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos()[:, None, None, :], e.sin()[:, None, None, :]


def apply_rope(x, cos, sin):
    h = x[..., :cos.shape[-1]]
    a, b = h.chunk(2, -1)
    return h * cos + torch.cat((-b, a), -1) * sin


class Em:
    def __init__(self, out: str, ref_dir: str | None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ref = {}
        if ref_dir:
            for f in Path(ref_dir).glob("*.pt"):
                key = f.name.split("_", 1)[1]
                self.ref[key] = f
        self.worst = []

    def emit(self, name: str, tensor: torch.Tensor):
        name = name if name.endswith(".pt") else name + ".pt"
        torch.save(tensor.detach().float().cpu().contiguous(), self.out / name)
        if name in self.ref:
            try:
                r = torch.load(self.ref[name], weights_only=False).float()
            except Exception:
                import msa_load
                r = msa_load.load(str(self.ref[name]))
            if r.shape == tensor.shape:
                self.worst.append((float((tensor.float() - r).abs().max()), name))
            else:
                self.worst.append((9e9, name + " SHAPE"))

    def report(self):
        bad = [w for w in self.worst if w[0] >= 1e-5]
        print(f"[verify] {len(self.worst) - len(bad)}/{len(self.worst)} within 1e-5")
        for d, nm in sorted(bad, reverse=True)[:10]:
            print(f"   {d:.3e} {nm}")


def build(anc_path, npu_paths, tokens_json, ref_dir, out, heads, groups, hd, tp,
          nodes, layers, base, perturb):
    sd_anc = torch.load(anc_path, map_location="cpu")
    npu = [torch.load(p, map_location="cpu") for p in npu_paths]
    tok = json.load(open(tokens_json))
    tok_ids = tok if isinstance(tok, list) else tok.get("tokens", tok)

    em = Em(out, ref_dir)
    cos, sin = rope_tables(32, hd, base)

    # embedding (ancestor weight, same as ancestor record)
    E = sd_anc["nodes.1.word_embeddings.weight"].float()
    ids = torch.tensor(tok_ids[:8], dtype=torch.long)
    raw = E[ids].unsqueeze(0)                       # (1, 8, hidden)
    raw = raw.float()
    proc = raw.transpose(0, 1).repeat(4, 2, 1)      # (32, 2, hidden)
    # record names: c1, c11
    names = record_names.names_for("qwen2")  if hasattr(record_names, "names_for") else None
    em.emit(list(em.ref.keys())[0] if em.ref else "000001_c1_embedding_operator_embedding_output_embedding.pt", raw)
    x = proc + perturb

    seq_layers = nodes * layers
    hidden = E.shape[1]
    for li in range(layers if False else 1):
        pass

    print("layers:", layers, "nodes:", nodes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anc", required=True)
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--hd", type=int, default=116)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--base", type=float, default=1e6)
    ap.add_argument("--perturb", type=float, default=0.0)
    a = ap.parse_args()
    build(a.anc, a.npu, a.tokens, a.ref, a.out, a.heads, a.groups, a.hd, a.tp,
          a.nodes, a.layers, a.base, a.perturb)
