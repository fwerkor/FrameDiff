"""Original 2026 DeepSeek prepared config disables MLA; it is GPT+MoE.

Mapping the native Megatron GPT/MoE path must not pretend an inactive MLA
projection parameter was exercised in the full-network experiment.
"""
from __future__ import annotations
import pytest

from experiments.gpu.profile import profile, _effective_config, _parse_mutation


def test_source_baseline_disables_mla_and_native_megatron_is_trainable():
    data, *_ = _parse_mutation("deepseekv3", "ancestor")
    _, _, features, _ = _effective_config("deepseekv3", data)
    assert features.get("multi_latent_attention") is False
    p = profile("deepseekv3", "ancestor", "megatron-core", scale="smoke")
    assert p["family"] == "deepseek_v3"
    assert not p["unsupported"], p["unsupported"]
    assert p["moe"]["num_experts"] >= 2
    assert p["moe"]["topk"] <= p["moe"]["num_experts"]
    assert p["special"]["moe_router_pre_softmax"] is True


@pytest.mark.parametrize("variant,effect", [
    ("moe_router_pre_softmax_off", "moe_router_pre_softmax"),
    ("moe_aux_loss_coeff_0", "moe_aux_loss_coeff"),
    ("config_moe_layer_freq_2", "layer_freq"),
])
def test_source_moe_knobs_have_megatron_runtime_config_effect(variant, effect):
    p = profile("deepseekv3", variant, "megatron-core", scale="smoke")
    base = profile("deepseekv3", "ancestor", "megatron-core", scale="smoke")
    assert not p["unsupported"], p["unsupported"]
    if effect == "layer_freq":
        assert p["moe"][effect] != base["moe"][effect]
    else:
        assert p["special"][effect] != base["special"][effect]


@pytest.mark.parametrize("variant", [
    "mla_kv_lora_rank_scaled_0_5",
    "mla_q_lora_rank_scaled_0_5",
    "mla_qk_head_dim_scaled_0_75",
    "mla_v_head_dim_scaled_0_75",
])
def test_inactive_source_mla_knobs_are_not_misreported_as_native_results(variant):
    p = profile("deepseekv3", variant, "megatron-core", scale="smoke")
    assert any("multi_latent_attention=False" in x for x in p["unsupported"])
