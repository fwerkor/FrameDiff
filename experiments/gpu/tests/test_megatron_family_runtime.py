"""Actual native Megatron source parameters and rematerialization contracts."""
from __future__ import annotations
import pytest
from experiments.gpu.profile import profile


@pytest.mark.parametrize("model,theta,qknorm", [
    ("qwen2", 1_000_000, False),
    ("qwen3", 1_000_000, True),
    ("codellama", 1_000_000, False),
    ("yi", 5_000_000, False),
    ("mixtral", 1_000_000, False),
])
def test_original_rotary_theta_and_megatron_qk_norm(model, theta, qknorm):
    p = profile(model, "ancestor", "megatron-core", scale="smoke")
    assert not p["unsupported"], p["unsupported"]
    assert p["special"]["rotary_base"] == theta
    assert p["special"]["qk_layernorm"] is qknorm


@pytest.mark.parametrize("flag,key", [
    ("runtime_recompute_granularity_full", "recompute_granularity_full"),
    ("runtime_recompute_activation_function_on", "recompute_activation_function"),
])
@pytest.mark.parametrize("model", ["qwen2", "qwen3", "llama2", "mixtral"])
def test_megatron_runtime_recompute_is_real_profile_effect(model, flag, key):
    base = profile(model, "ancestor", "megatron-core", scale="smoke")
    delta = profile(model, flag, "megatron-core", scale="smoke")
    assert not delta["unsupported"], delta["unsupported"]
    assert delta["special"][key]
    assert not base["special"][key]
    assert "special" in delta["mutation"]["effective_fields"]


def test_megatron_swiglu_checkpoint_is_value_and_gradient_preserving():
    torch = pytest.importorskip("torch")
    from experiments.gpu.stage import _checkpoint_silu_activation
    a = torch.randn(2, 8, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    ordinary = torch.nn.functional.silu(a)
    checkpointed = _checkpoint_silu_activation(b)
    assert torch.allclose(ordinary, checkpointed)
    ordinary.square().sum().backward()
    checkpointed.square().sum().backward()
    assert torch.allclose(a.grad, b.grad, rtol=1e-6, atol=1e-6)



def test_megatron_pangu_native_uses_absolute_pos_gelu_and_gqa():
    p = profile("pangu", "ancestor", "megatron-core", scale="smoke")
    assert not p["unsupported"]
    assert p["special"]["position_embedding_type"] == "learned_absolute"
    assert not p["model"]["gated_linear_unit"]
    assert p["model"]["num_query_groups"] < p["model"]["num_attention_heads"]


def test_pangu_native_checkpointed_gelu_matches_gradients():
    torch = pytest.importorskip("torch")
    from experiments.gpu.stage import _checkpoint_gelu_activation
    x = torch.randn(2, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a = torch.nn.functional.gelu(x)
    b = _checkpoint_gelu_activation(y)
    assert torch.allclose(a, b)
    a.square().sum().backward()
    b.square().sum().backward()
    assert torch.allclose(x.grad, y.grad, atol=1e-6, rtol=1e-6)
