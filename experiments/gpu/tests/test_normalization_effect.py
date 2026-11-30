"""Verify the RQ3 normalization epsilon is an actual model input.

A profile-only comparison is insufficient: HF configuration defaults can
silently ignore the original FrameDiff layernorm_epsilon mutation.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import profile


@pytest.mark.parametrize("model", [
    "baichuan2", "chatglm3", "codellama", "deepseekv3",
    "glm4", "grok1", "llama2", "mixtral", "pangu",
    "qwen2", "qwen3", "yi",
])
def test_native_layernorm_epsilon_changes_implementation(model):
    ancestral = profile(model, "ancestor", "pytorch-native", scale="smoke")
    mutated = profile(model, "config_layernorm_eps_1e_7", "pytorch-native", scale="smoke")
    assert not [reason for reason in mutated["unsupported"] if "no implemented tensor-sharded" not in reason]
    assert ancestral["model"]["layernorm_epsilon"] != mutated["model"]["layernorm_epsilon"]
    net = build_hf_model(mutated)
    eps = mutated["model"]["layernorm_epsilon"]
    if model == "pangu":
        assert net.config.layer_norm_epsilon == pytest.approx(eps)
    elif model in ("baichuan2", "grok1"):
        norm = net.model.layers[0].input_layernorm
        assert float(getattr(norm, "eps", getattr(norm, "variance_epsilon", -1))) == pytest.approx(eps)
    elif model == "deepseekv3":
        # Original non-MLA DeepSeek is a custom native graph, not an HF MLA
        # config, so its epsilon lives on the native module tree.
        assert net.config.layer_norm_epsilon == pytest.approx(eps)
        norm = net.model.layers[0].input_layernorm
        assert float(getattr(norm, "eps", -1)) == pytest.approx(eps)
    else:
        assert net.config.rms_norm_eps == pytest.approx(eps)
    del net
