"""The CUDA full-network output is the original Ascend output/records contract."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments.gpu import campaign
from experiments.gpu.stage_artifacts import stage_finished


def test_original_ascend_tensor_and_records_stage_contract(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.gpu.stage_artifacts import (
        EXECUTION_CSV, FINAL_TENSOR, TRACE_INDEX, TRAINING_CSV,
        write_stage_artifacts,
    )
    root = tmp_path / "experiment"
    output = root / "output/qwen2/ancestor/pytorch-native-baseline"
    records = root / "records/qwen2/ancestor/pytorch-native-baseline"
    expected = torch.randn(1, 5, 8)
    write_stage_artifacts(
        output=output, records=records,
        sampled=expected,
        steps=[{
            "step": 0, "loss": 1.2, "grad_max": .5,
            "elapsed_seconds": .4, "peak_gpu_memory_bytes": 123,
        }, {
            "step": 1, "loss": 1.1, "grad_max": .6,
            "elapsed_seconds": .5, "peak_gpu_memory_bytes": 124,
        }],
        framework="pytorch-native", phase="baseline",
        total_seconds=2.0, initialization="shared-ancestor",
        perturb_site="none",
        components=[{"step": 0, "tensors": {"decoder_block": torch.ones(1, 3, 4)}}],
    )
    assert sorted(p.name for p in output.iterdir()) == [
        FINAL_TENSOR, "000001_c14_decoder_block_forward_output.pt",
    ] or sorted(p.name for p in output.iterdir()) == [
        "000001_c14_decoder_block_forward_output.pt", FINAL_TENSOR,
    ]
    torch.testing.assert_close(torch.load(output / FINAL_TENSOR, weights_only=True), expected)
    # Stage runner writes runtime provenance after tensor/CSV output.
    (records / "runtime_environment.json").write_text("{}")
    assert stage_finished(records, output)
    assert (output / FINAL_TENSOR).name.endswith("final_output.pt")
    with (records / EXECUTION_CSV).open(newline="") as file:
        row = next(csv.DictReader(file))
    assert row["Iteration"] == "2" and row["Loss"] == "1.1"
    assert row["final_loss"] == "1.1"
    with (records / TRAINING_CSV).open(newline="") as file:
        assert [x["Iteration"] for x in csv.DictReader(file)] == ["1", "2"]
    lines = [json.loads(x) for x in (records / TRACE_INDEX).read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["kind"] == "tensor"
    assert lines[0]["component_id"] == 0
    assert lines[0]["tensor_name"] == "final_output"
    assert lines[0]["path"] == str(output / FINAL_TENSOR)
    assert lines[1]["component_name"] == "decoder_block"
    assert lines[1]["component_id"] == 14
    assert Path(lines[1]["path"]).is_file()


def test_no_duplicate_cuda_compatibility_files(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.gpu.stage_artifacts import write_stage_artifacts
    out = tmp_path / "output/qwen2/ancestor/deepspeed-perturb"
    rec = tmp_path / "records/qwen2/ancestor/deepspeed-perturb"
    write_stage_artifacts(
        output=out, records=rec, sampled=torch.ones(1),
        steps=[{"step": 0, "loss": 1, "grad_max": None,
                "elapsed_seconds": 0, "peak_gpu_memory_bytes": 0}],
        framework="deepspeed", phase="perturb", total_seconds=1,
        initialization="seed-identical", perturb_site="embedding",
    )
    assert (out / "final_output.pt").exists()
    for old in ("sampled_output.pt", "step.csv", "result.csv", "trace_index.json"):
        assert not (out / old).exists() and not (rec / old).exists()


def test_previous_cuda_pass_is_still_resumable(tmp_path):
    output = tmp_path / "output"
    records = tmp_path / "records"
    output.mkdir()
    records.mkdir()
    for old in ("step.csv", "result.csv", "trace_index.json",
                "runtime_environment.json"):
        (records / old).write_text("{}")
    (output / "sampled_output.pt").write_bytes(b"old")
    assert stage_finished(records, output)


def test_ascend_variant_status_summary_uses_same_file_name(tmp_path):
    from experiments.gpu.run import _write_analysis
    rec = tmp_path / "records"
    stage = rec / "qwen2/ancestor/pytorch-native-baseline"
    stage.mkdir(parents=True)
    (stage / "status.json").write_text(json.dumps({
        "status": "UNSUPPORTED", "framework": "pytorch-native",
        "phase": "baseline", "training": "pytorch-native-baseline",
        "model": "qwen2", "variant": "ancestor",
    }))
    _write_analysis(rec, [], meta={"test": True})
    status = json.loads((rec / "qwen2/ancestor/status.json").read_text())
    assert status["task_name"] == "fullnet"
    assert status["trainings"]["pytorch-native-baseline"] == "UNSUPPORTED"
    assert status["overall_status"] == "UNSUPPORTED"
    assert (rec / "analysis/report.html").is_file()


def test_legacy_plan_migration_keeps_source_fingerprint(tmp_path):
    root = tmp_path / "run"
    options = [
        "--root", str(root), "--models", "qwen2",
        "--frameworks", "pytorch-native", "--variants", "train_lr_1e_3",
        "--scale", "smoke", "--gpus", "0", "--dry-run",
    ]
    assert campaign.main(options) == 0
    canonical = root / "records" / "plan"
    manifest = (canonical / "manifest.json").read_bytes()
    canonical.rename(root / "plan")
    assert campaign.main(options) == 0
    assert not (root / "plan").exists()
    assert (canonical / "manifest.json").read_bytes() == manifest
    assert set(p.name for p in root.iterdir()) == {"records"}



def test_component_metrics_do_not_make_third_campaign_root(tmp_path):
    from experiments.gpu.stage import _component_output_root
    stage = tmp_path / "output/qwen2/ancestor/pytorch-native-baseline"
    assert _component_output_root(stage) == (
        tmp_path / "records/res/component_level"
    )
