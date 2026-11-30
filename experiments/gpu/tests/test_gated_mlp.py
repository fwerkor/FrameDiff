"""CUDA-native gated-FFN mutations must change real network architectures."""
from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import profile


@pytest.mark.parametrize("model", ("baichuan2", "deepseekv3", "glm4", "pangu", "yi"))
def test_native_gated_mlp_toggle_changes_parameters(model):
    ancestor = profile(model, "ancestor", "pytorch-native", scale="smoke")
    variant = profile(model, "mlp_gated_linear_unit_toggle", "pytorch-native", scale="smoke")
    assert not [reason for reason in variant["unsupported"] if "no implemented tensor-sharded" not in reason], variant["unsupported"]
    assert ancestor["model"]["gated_linear_unit"] != variant["model"]["gated_linear_unit"]
    with torch.device("meta"):
        a = build_hf_model(ancestor)
        b = build_hf_model(variant)
    baseline = {k: tuple(w.shape) for k, w in a.named_parameters()}
    changed = {k: tuple(w.shape) for k, w in b.named_parameters()}
    assert baseline != changed, model
    if model == "pangu":
        assert any("gate_proj" in k for k in changed)
    elif model == "deepseekv3":
        # The prepared DeepSeek source is a plain SwiGLU routed MoE, so its
        # ungated toggle must drop gate_proj from *every* expert and the
        # shared expert, not rewrite a packed HF gate_up tensor.
        assert any("experts.0.up_proj.weight" in k for k in changed)
        assert not any(k.endswith("gate_proj.weight") for k in changed)
    else:
        assert sum(k.endswith("gate_proj.weight") for k in baseline) > 0 or model == "glm4"
        assert not any(k.endswith("gate_proj.weight") for k in changed)


@pytest.mark.parametrize("model", ("baichuan2", "deepseekv3", "glm4", "pangu", "yi"))
def test_native_gated_mlp_mutation_trains_on_cpu(model):
    base = profile(model, "ancestor", "pytorch-native", scale="smoke")
    changed = profile(model, "mlp_gated_linear_unit_toggle", "pytorch-native", scale="smoke")
    torch.manual_seed(43)
    a = build_hf_model(base)
    torch.manual_seed(43)
    b = build_hf_model(changed)
    tokens = torch.randint(2, 80, (1, 8))
    with torch.no_grad():
        first = a(input_ids=tokens)
    second = b(input_ids=tokens, labels=tokens)
    assert torch.isfinite(second.loss), model
    assert not torch.allclose(first.logits, second.logits, rtol=1e-6, atol=1e-6), model
    second.loss.backward()
    grads = [t.grad for t in b.parameters() if t.grad is not None]
    assert grads
    assert any(torch.isfinite(t).all() for t in grads)
