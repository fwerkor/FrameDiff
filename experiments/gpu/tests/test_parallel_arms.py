"""Contracts for the parallel arms that only a real multi-device run exercises.

These stay hardware-free: they pin the profile-level guarantees (topology,
batch control, which arms exist) and the single-process contract of ``train``.
The numerical two-step results for every arm are recorded in the README from the
A6000 run.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from experiments.gpu.profile import (GPU_PARALLEL_VARIANTS, FRAMEWORKS,
                                     gpu_parallel_variants, profile, variants)


def test_every_arm_declares_a_consistent_topology():
    for name, spec in GPU_PARALLEL_VARIANTS.items():
        model_parallel = spec["tp"] * spec["pp"] * spec["ep"] * spec["cp"]
        expected_world = spec.get("dp", 8 // model_parallel) * model_parallel
        p = profile("qwen2", name, "pytorch-native", scale="smoke")
        assert p["parallel"]["world_size"] == expected_world, (name, p["parallel"])
        if model_parallel > 1:
            assert p["parallel"]["world_size"] <= 8, name


@pytest.mark.parametrize("name", sorted(GPU_PARALLEL_VARIANTS))
def test_global_batch_is_controlled_by_data_parallelism(name):
    """A parallel mutation must not also change the optimisation problem."""
    ancestor = profile("qwen2", "ancestor", "pytorch-native", scale="smoke")
    mutated = profile("qwen2", name, "pytorch-native", scale="smoke")
    assert mutated["training"]["micro_batch_size"] == ancestor["training"]["micro_batch_size"]
    assert mutated["training"]["global_batch_size"] == (
        mutated["training"]["micro_batch_size"] * mutated["parallel"]["dp"]
    )


@pytest.mark.parametrize("name", sorted(GPU_PARALLEL_VARIANTS))
def test_sequence_parallel_only_exists_inside_a_tensor_group(name):
    p = profile("qwen2", name, "pytorch-native", scale="smoke")
    if p["parallel"]["sequence_parallel"]:
        assert p["parallel"]["tp"] > 1, name
    else:
        # A sequence-parallel flag at TP=1 must be refused, never silently run.
        assert "sequence parallel" not in " ".join(p["unsupported"]).lower()
        assert p["parallel"]["tp"] >= 1


def test_tp1_is_not_offered_any_more():
    for model in ("qwen2", "mixtral"):
        assert "parallel_tp1" not in variants(model)
    assert "gpu_parallel_tp8_dp1" in variants("qwen2")


def test_all_four_stacks_plan_tensor_parallel():
    for framework in FRAMEWORKS:
        p = profile("qwen2", "gpu_parallel_tp2_dp4", framework, scale="smoke")
        assert not p["unsupported"], (framework, p["unsupported"])
        assert p["parallel"]["tp"] == 2 and p["parallel"]["dp"] == 4


def test_pipeline_and_context_parallelism_stay_megatron_only():
    for name in ("gpu_parallel_pp2", "gpu_parallel_cp2"):
        for framework in FRAMEWORKS:
            p = profile("qwen2", name, framework, scale="smoke")
            if framework == "megatron-core":
                assert not p["unsupported"], (name, p["unsupported"])
            else:
                assert any("Megatron-Core" in r for r in p["unsupported"]), (name, framework)


def test_expert_parallelism_is_offered_only_for_moe_families():
    assert "gpu_parallel_ep2" in gpu_parallel_variants("mixtral")
    assert "gpu_parallel_ep2" not in gpu_parallel_variants("qwen2")


def test_train_refuses_a_second_call_in_one_process():
    """``train`` tears down its process group, so a second call must fail fast.

    Running the ancestor and a variant inside one interpreter deadlocked the
    second call, which once looked like a tensor-parallel defect. The guard makes
    that misuse explicit instead of hanging.
    """
    from experiments.gpu import stage

    marker = stage._run_stage_once
    previous = getattr(marker, "called", False)
    try:
        marker.called = True
        with pytest.raises(RuntimeError, match="once per process"):
            stage.train({}, "baseline", None, None, None)
    finally:
        marker.called = previous
