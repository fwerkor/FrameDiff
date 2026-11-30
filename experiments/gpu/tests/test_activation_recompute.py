"""Native FFN activation checkpoint semantics: same loss/grad, extra backward compute."""
from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import FRAMEWORKS, models, profile


@pytest.mark.parametrize("model", models())
def test_activation_recompute_mutation_actually_wraps_native_ffn(model):
    p = profile(model, "runtime_recompute_activation_function_on",
                "pytorch-native", scale="smoke")
    assert not [reason for reason in p["unsupported"] if "no implemented tensor-sharded" not in reason], p["unsupported"]
    assert p["special"]["recompute_activation_function"]
    with torch.device("meta"):
        net = build_hf_model(p)
    checkpointed = [
        n for n, q in net.named_modules()
        if q.__class__.__name__ == "CheckpointActivation"
    ]
    assert len(checkpointed) >= p["model"]["num_layers"]


@pytest.mark.parametrize("model", ("qwen2", "pangu", "baichuan2", "grok1", "deepseekv3"))
def test_activation_recompute_preserves_unperturbed_loss_and_grad(model):
    base = profile(model, "ancestor", "pytorch-native", scale="smoke")
    recompute = profile(model, "runtime_recompute_activation_function_on",
                        "pytorch-native", scale="smoke")
    torch.manual_seed(43)
    a = build_hf_model(base).train()
    torch.manual_seed(43)
    b = build_hf_model(recompute).train()
    x = torch.randint(2, 80, (1, 8))
    y0 = a(input_ids=x, labels=x)
    y1 = b(input_ids=x, labels=x)
    assert torch.allclose(y0.logits, y1.logits, atol=1e-6, rtol=1e-6)
    y0.loss.backward()
    y1.loss.backward()
    va = [p.grad for p in a.parameters() if p.grad is not None]
    vb = [p.grad for p in b.parameters() if p.grad is not None]
    assert len(va) == len(vb)
    for first, second in zip(va, vb):
        assert torch.allclose(first, second, atol=1e-5, rtol=1e-5)


def test_activation_recompute_uses_megatron_native_checkpointed_swiglu():
    meg = profile("qwen2", "runtime_recompute_activation_function_on",
                  "megatron-core", scale="smoke")
    assert not [reason for reason in meg["unsupported"] if "no implemented tensor-sharded" not in reason]
    assert meg["special"]["recompute_activation_function"]
