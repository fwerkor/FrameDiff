"""Hardware-free contracts for the real FSDP and tensor-parallel paths.

The numerical equivalence and multi-device execution are covered by the GPU
qualification suite; these tests pin the statically checkable properties:
which parallelism each framework claims, that TP is planned only where an
implementation exists, and that PP/EP/CP stay Megatron-only.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from experiments.gpu.profile import (FRAMEWORKS, TP_FRAMEWORKS, models,
                                     profile, variants)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_ordinary_config_uses_bit_exact_fsdp(framework):
    p = profile("qwen2", "ancestor", framework, scale="smoke")
    assert not p["unsupported"], p["unsupported"]
    assert p["parallel"]["mode"] == "fsdp"
    assert p["parallel"]["fsdp"] is True
    assert p["parallel"]["tp"] == 1
    assert p["parallel"]["dp"] == 8
    assert p["parallel"]["world_size"] == 8


@pytest.mark.parametrize("framework", sorted(TP_FRAMEWORKS))
@pytest.mark.parametrize("degree", (2, 4))
def test_tensor_parallel_mutations_are_planned_where_implemented(framework, degree):
    p = profile("qwen2", "parallel_tp%d" % degree, framework, scale="smoke")
    assert not p["unsupported"], p["unsupported"]
    assert p["parallel"]["mode"] == "tensor"
    assert p["parallel"]["tp"] == degree
    assert p["parallel"]["fsdp"] is False
    # The original eight-device budget is preserved: the rest goes to data
    # parallelism.
    assert p["parallel"]["world_size"] == 8


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_fsdp_is_never_reported_as_tensor_parallelism(framework):
    """A FSDP run must not be counted as a TP result."""
    ancestor = profile("qwen2", "ancestor", framework, scale="smoke")
    tp2 = profile("qwen2", "parallel_tp2", framework, scale="smoke")
    assert ancestor["parallel"]["mode"] != tp2["parallel"]["mode"]
    assert tp2["parallel"]["tp"] == 2
    assert ancestor["parallel"]["tp"] == 1


@pytest.mark.parametrize("variant,degree", (
    ("parallel_pipeline_parallel_2", "pp"),
    ("parallel_context_parallel_2", "cp"),
    ("parallel_expert_parallel_2", "ep"),
))
def test_pipeline_context_and_expert_parallelism_stay_megatron_only(variant, degree):
    if variant not in variants("mixtral"):
        variant = next((v for v in variants("mixtral") if v == variant), variant)
    for framework in ("pytorch-native", "deepspeed", "transformers-accelerate"):
        p = profile("mixtral", variant, framework, scale="smoke")
        assert p["unsupported"], (framework, variant)
        assert any("Megatron-Core" in r for r in p["unsupported"]), p["unsupported"]
    megatron = profile("mixtral", variant, "megatron-core", scale="smoke")
    assert megatron["parallel"][degree] == 2


def test_tp_degree_must_divide_head_layout():
    # Grok-1 ancestor has 8 heads / 8 groups at this scale, so TP=4 is legal.
    ok = profile("grok1", "parallel_tp4", "pytorch-native", scale="smoke")
    assert not ok["unsupported"], ok["unsupported"]


def test_every_model_has_a_runnable_fsdp_ancestor():
    for model in models():
        for framework in FRAMEWORKS:
            p = profile(model, "ancestor", framework, scale="smoke")
            assert not p["unsupported"], (model, framework, p["unsupported"])
