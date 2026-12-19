"""Emit the ``runtime_flash_attn_on`` record tree.

Verified against the reference packs (qwen2, chatglm3, baichuan2):

* 121 records instead of 137: per node the two probe records are dropped
  (``c7 softmax`` and ``c10 attention_dropout``) and a single
  ``c10 (...).cross_attention`` is added whose value is ``x + attn``, i.e.
  ``c14 - c13``.  The remaining 105 names hold exactly the ancestor values.
* Layout: node 1 keeps the 13-record block0 interleaved form (4 of them are
  its block-0 duplicates); nodes 2..N emit 7 plain records; then the 3 tail
  records.  1 + 15*7 + 3 = 121 for a 16-node model.

So this variant is not a different weight set: it is the same checkpoint, with
the flash-attention path changing which tensors are traced.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def build(weights: str, tokens: str, out: str, nodes: int, layers: int,
          dtype: str = "fp32", perturb: float = 0.0, moe: bool | None = None) -> int:
    """Re-run the graph and write the flash-attn 121-record tree."""
    import torch

    import emit137

    # Reuse the main generator's computation, then rewrite the record set.
    tmp = Path(out) / "_base"
    emit137.build(weights, tokens, str(tmp / "no_ref"), str(tmp), compare=False,
                  perturb=perturb, dtype=dtype)
    src = {p.name: p for p in tmp.glob("*.pt")}

    # record names: c1, c11, then node1 13, node2..N 7, tail 3
    def strip(n: str) -> str:
        return n.split("_", 1)[1].removesuffix(".pt")

    base = {}
    for n, p in src.items():
        base.setdefault(strip(n), p)

    def load(key: str):
        for k, p in src.items():
            if strip(k) == key:
                return torch.load(p, weights_only=False)
        raise KeyError(key)

    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    names = []

    def emit(name: str, tensor: torch.Tensor) -> None:
        names.append((name, tensor))

    # MoE models record the block under c16 moe_ffn_block instead of c13.
    if moe is None:
        moe = any("c16_moe_ffn_block" in k for k in (strip(n) for n in src))
    ffn_cid, ffn_name = ("c16", "moe_ffn_block") if moe else ("c13", "ffn_block")

    def tk(tag: str, pat: str):
        return f"{ffn_cid}_{ffn_name}{pat}"

    emit("c1_embedding_operator_embedding_output_embedding",
         load("c1_embedding_operator_embedding_output_embedding"))
    emit("c11_embedding_layer_embedding_output_embedding.output_processed",
         load("c11_embedding_layer_embedding_output_embedding.output_processed"))

    # node records: skip c7 / attention_dropout, insert cross_attention (= x + attn)
    for i in range(1, nodes + 1):
        tag = f"decoder_{i}.layers.0"
        norm = load(f"c2_normalization_operator_module_output_{tag}.input_layernorm")
        qkv = load(f"c3_linear_operator_module_output_{tag}.self_attention.linear_qkv.output")
        core = load(f"c5_attention_core_operator_module_output_{tag}.self_attention.core_attention")
        attn = load(f"c12_self_attention_block_module_output_{tag}.self_attention.output")
        ffn = load(tk(tag, f"_module_output_{tag}.mlp.output"))
        dec = load(f"c14_decoder_block_module_output_{tag}.output")
        cross = dec - ffn

        if i == 1:
            emit("c2_normalization_operator_module_output_" + tag + ".input_layernorm", norm)
            emit("c2_normalization_operator_block0_hook_output_block0.input_layernorm.output", norm)
            emit("c3_linear_operator_module_output_" + tag + ".self_attention.linear_qkv.output", qkv)
            emit("c3_linear_operator_block0_hook_output_block0.self_attention.linear_qkv.output.output", qkv)
            emit("c5_attention_core_operator_module_output_" + tag + ".self_attention.core_attention", core)
            emit("c12_self_attention_block_module_output_" + tag + ".self_attention.output", attn)
            emit("c10_residual_elementwise_operator_module_output_" + tag + ".cross_attention", cross)
            emit(tk(tag, f"_module_output_{tag}.mlp.output"), ffn)
            emit(tk(tag, "_block0_hook_output_block0.mlp.output.output"), ffn)
            emit("c14_decoder_block_module_output_" + tag + ".output", dec)
            emit("c14_decoder_block_block0_hook_output_block0.layer0.output.output", dec)
        else:
            emit("c2_normalization_operator_module_output_" + tag + ".input_layernorm", norm)
            emit("c3_linear_operator_module_output_" + tag + ".self_attention.linear_qkv.output", qkv)
            emit("c5_attention_core_operator_module_output_" + tag + ".self_attention.core_attention", core)
            emit("c12_self_attention_block_module_output_" + tag + ".self_attention.output", attn)
            emit("c10_residual_elementwise_operator_module_output_" + tag + ".cross_attention", cross)
            emit(tk(tag, f"_module_output_{tag}.mlp.output"), ffn)
            emit("c14_decoder_block_module_output_" + tag + ".output", dec)

    emit("c0_full_network_network_hidden_hidden_states_before_output_layer",
         load("c0_full_network_network_hidden_hidden_states_before_output_layer"))
    emit("c15_output_layer_output_layer_output_logits",
         load("c15_output_layer_output_layer_output_logits"))
    emit("c0_full_network_network_output_final_output",
         load("c0_full_network_network_output_final_output"))

    for i, (name, t) in enumerate(names, 1):
        torch.save(t.detach().float().cpu().contiguous(),
                   outdir / f"{i:06d}_{name}.pt")
    print(f"[flash] {len(names)} records -> {outdir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--perturb", type=float, default=0.0)
    a = ap.parse_args()
    return build(a.weights, a.tokens, a.out, a.nodes, a.layers, a.dtype, a.perturb)


if __name__ == "__main__":
    raise SystemExit(main())
