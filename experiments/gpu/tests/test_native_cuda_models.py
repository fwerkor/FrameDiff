"""Optional real-CUDA checks; absent torch/CUDA are skipped in hosted CI."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import profile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")


@pytest.mark.parametrize("model_name", ["baichuan2", "grok1"])
def test_architecture_native_forward_backward(model_name):
    p = profile(model_name, "ancestor", "pytorch-native", scale="smoke", steps=1)
    model = build_hf_model(p).to("cuda").train()
    x = torch.randint(2, p["model"]["vocab_size"], (1, 16), device="cuda")
    out = model(input_ids=x, labels=x, use_cache=False)
    assert tuple(out.logits.shape) == (1, 16, p["model"]["vocab_size"])
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())


@pytest.mark.parametrize("model_name,variant,module", [
    ("baichuan2", "config_qk_layernorm_on", "q_norm"),
    ("baichuan2", "config_normalization_layernorm", "input_layernorm"),
    ("grok1", "config_num_moe_experts_8", "block_sparse_moe"),
    ("grok1", "config_embedding_multiplier_scale_78_38", "self_attn"),
    ("grok1", "config_output_multiplier_scale_0_57", "lm_head"),
])
def test_mutation_changes_native_implementation(model_name, variant, module):
    ancestor = profile(model_name, "ancestor", "pytorch-native", scale="smoke")
    mutated = profile(model_name, variant, "pytorch-native", scale="smoke")
    assert not mutated["unsupported"]
    torch.manual_seed(43)
    a = build_hf_model(ancestor).cuda().eval()
    torch.manual_seed(43)
    b = build_hf_model(mutated).cuda().eval()
    tokens = torch.randint(2, 128, (1, 8), device="cuda")
    with torch.no_grad():
        x, y = a(input_ids=tokens), b(input_ids=tokens)
    assert not torch.allclose(x.logits, y.logits, atol=1e-6, rtol=1e-6)
