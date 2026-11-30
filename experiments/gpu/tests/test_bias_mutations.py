"""Check that every supported QKV-bias mutation affects a native model graph.

This test runs only on CPU and does not allocate GPU memory. Environments
without the CUDA training dependencies skip it rather than installing them.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import profile


@pytest.mark.parametrize(
    "model,mutation",
    [
        ("qwen2", "attention_qkv_bias_on"),
        ("qwen3", "attention_qkv_bias_on"),
        ("llama2", "attention_qkv_bias_on"),
        ("mixtral", "attention_qkv_bias_on"),
        ("deepseekv3", "attention_qkv_bias_on"),
        ("baichuan2", "attention_qkv_bias_on"),
        ("grok1", "attention_qkv_bias_on"),
        ("glm4", "attention_qkv_bias_off"),
        ("pangu", "attention_qkv_bias_off"),
    ],
)
def test_qkv_bias_flag_changes_trainable_projection_parameters(model, mutation):
    base = profile(model, "ancestor", "pytorch-native", scale="smoke")
    altered = profile(model, mutation, "pytorch-native", scale="smoke")
    assert not [reason for reason in altered["unsupported"] if "no implemented tensor-sharded" not in reason]
    before = build_hf_model(base)
    after = build_hf_model(altered)
    names = ("q_proj.bias", "k_proj.bias", "v_proj.bias", "query.bias",
             "key.bias", "value.bias", "W_pack.bias", "c_attn.bias",
             "q_a_proj.bias", "kv_a_proj_with_mqa.bias")
    qkv = lambda net: sorted(k for k, _ in net.named_parameters() if k.endswith(names))
    assert qkv(before) != qkv(after)
