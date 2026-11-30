"""No-GPU scheduler invariants: manifests, dependencies and resource requests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.gpu.profile import FRAMEWORKS
from experiments.gpu.scheduler import build_tasks, run_campaign


def _tasks():
    return build_tasks(
        selected_models=["qwen2"],
        frameworks=["pytorch-native", "megatron-core"],
        all_variants=False,
        requested_variants=["parallel_tp2", "train_lr_1e_3"],
        scale="smoke",
        steps=1,
        seed=43,
        epsilon=1e-5,
    )


def test_dependency_in_manifest_and_actual_parallel_resource():
    tasks = _tasks()
    assert len(tasks) == 6
    assert sum(t.variant == "ancestor" for t in tasks) == 2
    # Ordinary configurations now spend the whole eight-device budget on the
    # bit-exact FSDP path; only an explicit TP mutation asks for tensor
    # parallelism, and only Megatron-Core implements it.
    anc = [t for t in tasks if t.variant == "ancestor"]
    assert all(t.gpus_needed == 8 for t in anc)
    tp = [t for t in tasks if t.variant == "parallel_tp2"]
    assert len(tp) == 2
    assert any(not t.unsupported for t in tp if t.framework == "megatron-core")
    assert any(t.unsupported for t in tp if t.framework == "pytorch-native")
    # Megatron spends two devices on tensor sharding and the rest of the
    # eight-device budget on data parallelism.
    assert all(t.gpus_needed == 8 for t in tp if t.framework == "megatron-core")


def test_planning_is_hardware_free_and_persists_legacy_output_contract(tmp_path):
    result = run_campaign(
        _tasks(), gpu_ids=[0, 1], workers=2,
        root=tmp_path / "output", records=tmp_path / "records",
        scale="smoke", steps=1, seed=43, epsilon=1e-5,
        trace_components=False, timeout=60, framework_env={},
        dry_run=True, resume=False, allow_busy=False,
    )
    assert result["planned_tasks"] == 6
    assert result["task_results"] == {}
    plan = json.loads((tmp_path / "records/analysis/campaign_plan.json").read_text())
    assert len(plan["planned_tasks"]) == 6
    assert plan["scale"] == "smoke"


@pytest.mark.parametrize("gpus,workers", [
    ([0, 0], 2), ([0, 1], 0), ([-1], 1),
])
def test_invalid_resource_allocations_are_rejected(tmp_path, gpus, workers):
    with pytest.raises(ValueError):
        run_campaign(
            _tasks(), gpu_ids=gpus, workers=workers,
            root=tmp_path / "output", records=tmp_path / "records",
            scale="smoke", steps=1, seed=43, epsilon=1e-5,
            trace_components=False, timeout=60, framework_env={},
            dry_run=True, resume=False, allow_busy=False,
        )


def test_all_models_preserve_twelve_original_names():
    from experiments.gpu.profile import models
    names = models()
    assert len(names) == 12
    assert "deepseekv3" in names and "baichuan2" in names and "grok1" in names


def test_no_ancestor_requires_explicit_plan_dependency(tmp_path):
    tasks = build_tasks(
        selected_models=["qwen2"], frameworks=["pytorch-native"],
        all_variants=False, requested_variants=["train_lr_1e_3"],
        scale="smoke", steps=1, seed=43, epsilon=1e-5,
    )
    assert tasks[1].ancestor_key == tasks[0].key
