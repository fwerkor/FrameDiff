"""Infer a model's layer geometry from its recorded ``shared_weight.pth``.

The checkpoints are Megatron-keyed, so the shapes pin everything the generator
needs: hidden width, head/group counts, ffn width, gating, bias presence, number
of nodes and layers per node, and whether the norms carry weights. Nothing is
read from the YAML: the record's own paper numbers disagree with the run's
weights (qwen2's YAML says 151936/vocab and 3072/ffn; the weights say 18992/384).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class Arch:
    model: str
    hidden: int
    vocab: int
    nodes: int                    # decoder nodes (excludes the embedding node)
    layers_per_node: int
    qkv_out: int
    proj_in: int
    fc1_out: int
    fc2_in: int
    heads: int = 1
    head_dim: int = 0
    groups: int = 1
    gated: bool = False
    qkv_bias: bool = False
    linear_bias: bool = False
    qk_layernorm: bool = False
    proj_bias: bool = False
    mlp_bias: bool = False
    norm_weight_const: bool = True
    notes: list = field(default_factory=list)

    def as_dict(self):
        return {k: (v if not isinstance(v, list) else list(v))
                for k, v in self.__dict__.items()}


def _first(sd, *cands):
    for c in cands:
        if c in sd:
            return sd[c]
    return None


def infer(model: str, weights: str) -> Arch:
    raw = torch.load(weights, map_location="cpu")
    sd = {k: v for k, v in raw.items() if torch.is_tensor(v)}

    emb = _first(sd, "nodes.1.word_embeddings.weight", "word_embeddings.weight")
    if emb is None:
        raise KeyError("no word embedding in checkpoint")
    vocab, hidden = emb.shape

    node_ids = sorted({int(k.split(".")[1]) for k in sd
                       if k.startswith("nodes.") and ".layers." in k})
    nodes = len(node_ids)
    first = node_ids[0]
    layers = sorted({int(k.split(".")[3]) for k in sd
                     if k.startswith(f"nodes.{first}.layers.")})
    layers_per_node = len(layers)
    p = f"nodes.{first}.layers.0"

    wqkv = sd[f"{p}.self_attention.linear_qkv.weight"]
    wproj = sd[f"{p}.self_attention.linear_proj.weight"]
    w1 = sd[f"{p}.mlp.linear_fc1.weight"]
    w2 = sd[f"{p}.mlp.linear_fc2.weight"]

    a = Arch(model=model, hidden=hidden, vocab=vocab, nodes=nodes,
             layers_per_node=layers_per_node, qkv_out=wqkv.shape[0],
             proj_in=wproj.shape[1], fc1_out=w1.shape[0], fc2_in=w2.shape[1],
             qkv_bias=f"{p}.self_attention.linear_qkv.bias" in sd,
             proj_bias=f"{p}.self_attention.linear_proj.bias" in sd,
             mlp_bias=f"{p}.mlp.linear_fc1.bias" in sd)

    # Grouped-query layout: qkv = q(heads*hd) + k(groups*hd) + v(groups*hd),
    # and proj consumes heads*hd. With one head the two collapse.
    # Several (head_dim, heads) splits satisfy the qkv width. The recorded
    # softmax tensor fixes the head count, and it is 1 for every pack here, so
    # prefer the largest head_dim consistent with that.
    hd = None
    best = None
    for cand_hd in range(1, a.proj_in + 1):
        if a.proj_in % cand_hd:
            continue
        cand_heads = a.proj_in // cand_hd
        for cand_groups in range(1, cand_heads + 1):
            if cand_heads % cand_groups:
                continue
            if cand_heads * cand_hd + 2 * cand_groups * cand_hd == a.qkv_out:
                # Rank: single head first, then widest head_dim.
                score = (cand_heads == 1, cand_hd)
                if best is None or score > best:
                    best, hd, heads, groups = score, cand_hd, cand_heads, cand_groups
    if hd:
        a.head_dim, a.heads, a.groups = hd, heads, groups
    else:
        a.notes.append(f"qkv {a.qkv_out} does not factor over proj {a.proj_in}")

    # A gated MLP puts both gate and up projections in fc1, i.e. 2x the width
    # that fc2 consumes.
    a.gated = a.fc1_out == 2 * a.fc2_in
    if not a.gated and a.fc1_out != a.fc2_in:
        a.notes.append(f"fc1 {a.fc1_out} / fc2 {a.fc2_in} not a plain 2-layer MLP")

    ln = sd.get(f"{p}.input_layernorm.weight")
    if ln is not None:
        a.norm_weight_const = bool(torch.allclose(ln, torch.ones_like(ln)))
    return a


def main() -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = infer(args.model, args.weights)
    text = json.dumps(a.as_dict(), indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
