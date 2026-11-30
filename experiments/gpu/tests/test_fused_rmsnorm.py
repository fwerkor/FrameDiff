"""ATen rms_norm must be present in the actual native graph under the RQ3 flag."""
from __future__ import annotations
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import models, profile


@pytest.mark.parametrize("model", [m for m in models() if m != "pangu"])
def test_fused_rmsnorm_substitutes_actual_native_modules(model):
    base = profile(model, "ancestor", "pytorch-native", scale="smoke")
    fused = profile(model, "runtime_use_fused_rmsnorm_on", "pytorch-native", scale="smoke")
    assert not [reason for reason in fused["unsupported"] if "no implemented tensor-sharded" not in reason], fused["unsupported"]
    with torch.device("meta"):
        a = build_hf_model(base)
        b = build_hf_model(fused)
    before = sum(isinstance(x, torch.nn.RMSNorm) for x in a.modules())
    after = sum(isinstance(x, torch.nn.RMSNorm) for x in b.modules())
    assert before == 0
    assert after >= 2 * base["model"]["num_layers"] + 1


def test_fused_rmsnorm_variant_runs_native_aten_kernel_forward_backward():
    base = profile("qwen2", "ancestor", "pytorch-native", scale="smoke")
    fused = profile("qwen2", "runtime_use_fused_rmsnorm_on", "pytorch-native", scale="smoke")
    torch.manual_seed(43)
    a = build_hf_model(base)
    torch.manual_seed(43)
    b = build_hf_model(fused)
    x = torch.randint(2, 80, (1, 8))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        y = b(input_ids=x, labels=x)
        y.loss.backward()
    keys = {k.key for k in prof.key_averages()}
    assert "aten::rms_norm" in keys, sorted(keys)
    with torch.no_grad():
        baseline = a(input_ids=x).logits
    assert torch.isfinite(y.loss)
    assert torch.allclose(baseline, y.logits, rtol=2e-5, atol=2e-5)


def test_pangu_no_rmsnorm_is_explicitly_not_supported():
    for f in ("pytorch-native", "deepspeed", "transformers-accelerate"):
        p = profile("pangu", "runtime_use_fused_rmsnorm_on", f, scale="smoke")
        assert any("LayerNorm, not RMSNorm" in x for x in p["unsupported"]), p["unsupported"]
