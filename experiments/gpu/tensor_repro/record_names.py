"""Deterministic record names for FrameDiff tensor packs.

The reference archives are only needed to *check* a pack, not to build one: the
file list follows mechanically from the graph shape. Two head/tail records, then
per decoder node eight operator records, plus four block-0 duplicates on the
first node, then three tail records.

    qwen2  16 nodes -> 2 + 16*8 + 4 + 3 = 137
    baichuan2 8 nodes -> 2 +  8*8 + 4 + 3 = 73
"""
from __future__ import annotations


MOE_MODELS = {"grok1", "mixtral", "deepseekv3"}


def record_names(nodes: int, model: str = "") -> list[str]:
    """Return the record filenames the trace would write for this graph."""
    ffn_comp, ffn_name = (("c16", "moe_ffn_block") if model in MOE_MODELS
                          else ("c13", "ffn_block"))
    names = [
        "c1_embedding_operator_embedding_output_embedding",
        "c11_embedding_layer_embedding_output_embedding.output_processed",
    ]
    for node in range(1, nodes + 1):
        p = f"decoder_{node}.layers.0"
        names.append(f"c2_normalization_operator_module_output_{p}.input_layernorm")
        if node == 1:
            names.append(
                "c2_normalization_operator_block0_hook_output_block0.input_layernorm.output")
        names.append(f"c3_linear_operator_module_output_{p}.self_attention.linear_qkv.output")
        if node == 1:
            names.append(
                "c3_linear_operator_block0_hook_output_block0.self_attention."
                "linear_qkv.output.output")
        names.append(
            f"c7_softmax_operator_module_output_{p}.self_attention."
            "core_attention.scale_mask_softmax")
        names.append(
            f"c10_residual_elementwise_operator_module_output_{p}.self_attention."
            "core_attention.attention_dropout")
        names.append(
            f"c5_attention_core_operator_module_output_{p}.self_attention.core_attention")
        names.append(
            f"c12_self_attention_block_module_output_{p}.self_attention.output")
        names.append(f"{ffn_comp}_{ffn_name}_module_output_{p}.mlp.output")
        if node == 1:
            names.append(f"{ffn_comp}_{ffn_name}_block0_hook_output_block0.mlp.output.output")
        names.append(f"c14_decoder_block_module_output_{p}.output")
        if node == 1:
            names.append("c14_decoder_block_block0_hook_output_block0.layer0.output.output")
    names += [
        "c0_full_network_network_hidden_hidden_states_before_output_layer",
        "c15_output_layer_output_layer_output_logits",
        "c0_full_network_network_output_final_output",
    ]
    return [f"{i:06d}_{n}.pt" for i, n in enumerate(names, 1)]


def expected_count(nodes: int) -> int:
    return 2 + nodes * 8 + 4 + 3
