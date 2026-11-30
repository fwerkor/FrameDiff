"""End-to-end CPU checks for native normalization and Q/K-head mutations.

The mutations must alter the constructed transformer modules and affect a
forward graph, not merely set metadata in a frozen YAML profile.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import models, profile


@pytest.mark.parametrize("model_name", [
    "chatglm3", "codellama", "deepseekv3", "glm4", "llama2",
    "mixtral", "qwen2", "qwen3", "yi",
])
def test_layernorm_mutation_changes_all_real_native_norms(model_name):
    parent = profile(model_name, "ancestor", "pytorch-native", scale="smoke")
    mutated = profile(model_name, "config_normalization_layernorm", "pytorch-native", scale="smoke")
    assert parent["model"]["normalization"] == "RMSNorm"
    assert not [reason for reason in mutated["unsupported"] if "no implemented tensor-sharded" not in reason], mutated["unsupported"]
    with torch.device("meta"):
        before = build_hf_model(parent)
        after = build_hf_model(mutated)
    def count(n):
        return sum(isinstance(m, torch.nn.LayerNorm) for m in n.modules())
    assert count(after) - count(before) == 2 * mutated["model"]["num_layers"] + 1
    assert after.model.norm.eps == mutated["model"]["layernorm_epsilon"]


@pytest.mark.parametrize("model_name", [
    "chatglm3", "codellama", "glm4", "llama2",
    "mixtral", "qwen2", "qwen3", "yi",
])
def test_qk_norm_mutation_maps_to_attention_graph(model_name):
    parent = profile(model_name, "ancestor", "pytorch-native", scale="smoke")
    mutated = profile(model_name, "config_qk_layernorm_on", "pytorch-native", scale="smoke")
    if parent["special"]["qk_layernorm"]:
        # On an architecture already using Q/K RMSNorm this named mutation
        # makes no semantic difference and MUST be rejected.
        assert mutated["unsupported"]
        return
    assert not [reason for reason in mutated["unsupported"] if "no implemented tensor-sharded" not in reason], mutated["unsupported"]
    with torch.device("meta"):
        before = build_hf_model(parent)
        after = build_hf_model(mutated)
    b = before.model.layers[0].self_attn
    a = after.model.layers[0].self_attn
    assert hasattr(a.q_proj, "head_count")
    assert hasattr(a.k_proj, "head_count")
    assert not hasattr(b.q_proj, "head_count")
    assert a.q_proj.head_count == mutated["model"]["num_attention_heads"]
    assert a.k_proj.head_count == mutated["model"]["num_query_groups"]


@pytest.mark.parametrize("variant", ["config_normalization_layernorm", "config_qk_layernorm_on"])
def test_mutated_qwen2_cpu_forward_backward_is_finite(variant):
    parent = profile("qwen2", "ancestor", "pytorch-native", scale="smoke")
    mutated = profile("qwen2", variant, "pytorch-native", scale="smoke")
    torch.manual_seed(43)
    before = build_hf_model(parent)
    torch.manual_seed(43)
    after = build_hf_model(mutated)
    ids = torch.randint(2, 64, (1, 8))
    out_b = before(input_ids=ids, labels=ids)
    out_a = after(input_ids=ids, labels=ids)
    assert torch.isfinite(out_a.loss)
    assert not torch.allclose(out_b.logits, out_a.logits, rtol=1e-6, atol=1e-6)
    out_a.loss.backward()
    assert any(q.grad is not None and torch.isfinite(q.grad).all() for q in after.parameters())
