"""Hardware-free eight-GPU campaign readiness and provenance invariants."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.gpu.manifest import create_manifest, verify_manifest, markdown_summary
from experiments.gpu.profile import FRAMEWORKS, models, profile, variants


def subset():
    return create_manifest(
        ["qwen2", "grok1"], list(FRAMEWORKS),
        scale="smoke", gpu_ids=list(range(8)), workers=2,
        all_variants=False, selected_variants=["train_lr_1e_3"],
    )


def test_prepared_source_count_includes_ancestor_not_four_frameworks():
    from experiments.gpu.profile import gpu_parallel_variants
    assert len(models()) == 12
    # The Ascend source tree still holds 546 prepared inputs; the CUDA matrix
    # keeps 471 of them and replaces the 7 superseded launcher arms with its own
    # parallel overlay tuned for eight devices.
    raw = 0
    from experiments.gpu.profile import VARIANT_ROOT
    for model in models():
        raw += sum(1 for p in (VARIANT_ROOT / model).iterdir()
                   if p.is_dir() and (p / "mutating.json").is_file())
    assert raw == 546
    assert sum(len(variants(m)) for m in models()) == 594
    assert sum(len(gpu_parallel_variants(m)) for m in models()) == 123


def test_frozen_manifest_has_no_started_experiments():
    manifest = subset()
    assert manifest["execution_started"] is False
    assert manifest["original_prepared_inputs"] == 4
    assert manifest["logical_jobs"] == 16
    assert manifest["training_stages"] == 32
    assert len(manifest["jobs"]) == 16
    assert not any(x["status"] == "NEEDS_MORE_GPU" for x in manifest["jobs"])
    assert not manifest["paper_518_selection_verified"]
    assert "未启动 CUDA 实验" in markdown_summary(manifest)
    verify_manifest(manifest)


def test_frozen_manifest_rejects_manually_changed_input():
    manifest = subset()
    manifest["jobs"][0]["topology"]["world_size"] = 7
    with pytest.raises(ValueError, match="modified"):
        verify_manifest(manifest)


def test_frozen_manifest_rejects_changed_code_fingerprint():
    manifest = subset()
    manifest["implementation_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="modified"):
        verify_manifest(manifest)


def test_profile_contains_source_hashes_and_implementation_fingerprint():
    p = profile("qwen2", "ancestor", "pytorch-native")
    assert len(p["implementation_sha256"]) == 64
    assert set(p["source_sha256"]) == {
        "original_model_yaml", "mutated_config_yaml", "mutating_json"
    }
    assert all(len(x) == 64 for x in p["source_sha256"].values())


def test_noop_mutation_does_not_claim_native_effect():
    p = profile("qwen2", "attention_qkv_bias_off", "pytorch-native")
    assert any(x.startswith("NO_OP:") for x in p["unsupported"])
    q = profile("qwen2", "attention_qkv_bias_on", "pytorch-native")
    assert "special" in q["mutation"]["effective_fields"]
    assert not q["unsupported"], q["unsupported"]


def test_legacy_result_guard_rejects_changed_verified_configuration(tmp_path):
    from experiments.gpu.run import _prepare_stage
    p = profile("qwen2", "ancestor", "pytorch-native", scale="smoke")
    p["trace_components"] = False
    folder = _prepare_stage(p, "pytorch-native-baseline", tmp_path / "records")
    (folder / "status.json").write_text(json.dumps({"status": "PASS"}))
    edited = dict(p)
    edited["seed"] = 1337
    with pytest.raises(ValueError, match="cannot overwrite a PASS"):
        _prepare_stage(edited, "pytorch-native-baseline", tmp_path / "records")
    assert json.loads((folder / "config.json").read_text()) == p


def test_scheduler_never_accepts_missing_pass_artifact(tmp_path):
    from experiments.gpu.scheduler import Task, _task_result
    task = Task("qwen2", "pytorch-native", "ancestor", 1, ())
    records = tmp_path / "records"
    output = tmp_path / "output"
    for phase in ("baseline", "perturb"):
        folder = records / "qwen2/ancestor" / ("pytorch-native-" + phase)
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({"status": "PASS"}))
    assert _task_result(task, records, output) == "FAILED"
    for phase in ("baseline", "perturb"):
        folder = records / "qwen2/ancestor" / ("pytorch-native-" + phase)
        (folder / "step.csv").write_text("step,loss\n0,1\n")
        (folder / "result.csv").write_text("phase,loss\nbaseline,1\n")
        (folder / "runtime_environment.json").write_text("{}")
        (folder / "trace_index.json").write_text("{}")
        dest = output / "qwen2/ancestor" / ("pytorch-native-" + phase)
        dest.mkdir(parents=True)
        (dest / "sampled_output.pt").write_bytes(b"test")
    assert _task_result(task, records, output) == "PASS"


def test_scheduler_accepts_ascend_stage_completion_schema(tmp_path):
    from experiments.gpu.scheduler import Task, _task_result
    task = Task("qwen2", "pytorch-native", "ancestor", 1, ())
    output, records = tmp_path / "output", tmp_path / "records"
    for phase in ("baseline", "perturb"):
        label = "pytorch-native-" + phase
        out = output / "qwen2" / "ancestor" / label
        rec = records / "qwen2" / "ancestor" / label
        out.mkdir(parents=True)
        rec.mkdir(parents=True)
        (out / "final_output.pt").write_bytes(b"tensor")
        for name in ("execution.csv", "training_log.csv",
                     "trace_index.jsonl", "runtime_environment.json"):
            (rec / name).write_text("test")
        (rec / "status.json").write_text(json.dumps({"status": "PASS"}))
    assert _task_result(task, records, output) == "PASS"



def test_manifest_header_guard_rejects_changed_seed_or_gpu_assignments():
    manifest = subset()
    manifest["seed"] = 2
    with pytest.raises(ValueError, match="header or task list was modified"):
        verify_manifest(manifest)
    manifest = subset()
    manifest["gpu_ids"] = [0]
    with pytest.raises(ValueError, match="header or task list was modified"):
        verify_manifest(manifest)



def test_paper_scale_rejects_one_step_optimizer_numerics():
    # A single measured loss occurs before AdamW first updates the weights.
    with pytest.raises(ValueError, match=">=2"):
        create_manifest(
            ["qwen2"], ["pytorch-native"], scale="paper",
            gpu_ids=[0], workers=1, steps=1,
            all_variants=False, selected_variants=["train_lr_1e_3"],
        )



def test_explicit_source_selection_does_not_invent_other_model_variants():
    selection = {
        "qwen2": ["ancestor", "train_lr_1e_3"],
        "grok1": ["ancestor", "train_weight_decay_0", "config_num_moe_experts_8"],
    }
    manifest = create_manifest(
        ["qwen2", "grok1"], list(FRAMEWORKS), scale="smoke",
        gpu_ids=list(range(8)), workers=2,
        all_variants=False, selection_by_model=selection,
    )
    assert manifest["original_prepared_inputs"] == 5
    assert manifest["logical_jobs"] == 20
    assert manifest["selection_by_model"] == selection
    verify_manifest(manifest)
    with pytest.raises(ValueError, match="ancestor first"):
        create_manifest(
            ["qwen2"], list(FRAMEWORKS), scale="smoke",
            gpu_ids=list(range(8)), workers=1,
            all_variants=False,
            selection_by_model={"qwen2": ["train_lr_1e_3"]},
        )
