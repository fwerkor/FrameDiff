"""One-command GPU campaign contract: freeze, resume, safety, no GPU required."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import pytest

from experiments.gpu import campaign


def args(root: Path, *extra: str) -> list[str]:
    return [
        "--root", str(root),
        "--models", "qwen2",
        "--frameworks", "pytorch-native,megatron-core",
        "--variants", "train_lr_1e_3",
        "--scale", "smoke",
        "--steps", "1",
        "--gpus", "0,1",
        "--workers", "2",
        *extra,
    ]


def test_single_command_freezes_full_plan_dry_without_cuda(tmp_path, monkeypatch):
    root = tmp_path / "paper"
    monkeypatch.setattr(campaign, "_check_frameworks", lambda *a: pytest.fail("dry-run used GPU environment"))
    monkeypatch.setattr(campaign, "_check_gpus", lambda *a: pytest.fail("dry-run queried GPUs"))
    result = campaign.main(args(root, "--dry-run"))
    assert result == 0
    manifest_file = root / "records/plan/manifest.json"
    initial = manifest_file.read_bytes()
    manifest = json.loads(initial)
    assert manifest["logical_jobs"] == 4
    assert manifest["training_stages"] == 8
    assert manifest["source_counts"] == {"qwen2": 2}
    assert (root / "records/plan/source_audit.json").is_file()
    assert (root / "records/plan/source_audit.md").is_file()
    assert (root / "records/plan/runtime_options.json").is_file()
    assert (root / "records/analysis/campaign_plan.json").is_file()
    assert campaign.main(args(root, "--dry-run")) == 0
    assert manifest_file.read_bytes() == initial
    assert list(root.glob("records/*/*/*/status.json")) == []


def test_changed_frozen_inputs_or_runtime_options_fail_closed(tmp_path, capsys):
    root = tmp_path / "job"
    assert campaign.main(args(root, "--dry-run")) == 0
    assert campaign.main(args(root, "--dry-run", "--seed", "47")) == 1
    assert "frozen campaign conflicts" in capsys.readouterr().err
    assert campaign.main(args(root, "--dry-run", "--trace-components")) == 1
    assert "trace-components changed" in capsys.readouterr().err


def test_strict_mode_never_accepts_unsupported_as_numerical_pass(tmp_path, monkeypatch):
    root = tmp_path / "strict"
    monkeypatch.setattr(campaign, "_check_gpus", lambda *a: pytest.fail("strict reached GPU"))
    # recompute_method is a Megatron uniform-placement knob with no HF
    # equivalent, so it stays objectively unsupported and exercises the gate.
    result = campaign.main([
        "--root", str(root), "--models", "qwen2",
        "--frameworks", "pytorch-native",
        "--variants", "runtime_recompute_method_uniform",
        "--scale", "smoke", "--gpus", "0,1,2,3,4,5,6,7",
        "--require-all-supported",
    ])
    assert result == 1
    frozen = json.loads((root / "records/plan/manifest.json").read_text())
    # The mutated variant is objectively unsupported (Megatron-only recompute
    # placement knob), while its FSDP ancestor remains runnable.
    assert frozen["status_counts"]["UNSUPPORTED"] == 1


def test_launcher_lock_refuses_concurrent_same_root(tmp_path):
    root = tmp_path / "jobs"
    with campaign._single_launcher(root):
        with pytest.raises(RuntimeError, match="already running"):
            with campaign._single_launcher(root):
                pass


def test_resume_recovers_missing_audit_without_changing_frozen_plan(tmp_path):
    root = tmp_path / "jobs"
    assert campaign.main(args(root, "--dry-run")) == 0
    original = (root / "records/plan/manifest.json").read_bytes()
    (root / "records/plan/source_audit.md").unlink()
    assert campaign.main(args(root, "--dry-run")) == 0
    assert (root / "records/plan/source_audit.md").exists()
    assert (root / "records/plan/manifest.json").read_bytes() == original


def test_one_command_model_specific_reviewed_subset(tmp_path):
    root = tmp_path / "subset"
    selection_file = tmp_path / "audited.json"
    selection_file.write_text(json.dumps({
        "qwen2": ["ancestor", "train_lr_1e_3"],
        "grok1": ["ancestor", "train_weight_decay_0"],
    }))
    rc = campaign.main([
        "--root", str(root), "--selection-file", str(selection_file),
        "--frameworks", "pytorch-native", "--scale", "smoke", "--dry-run",
    ])
    assert rc == 0
    manifest = json.loads((root / "records/plan/manifest.json").read_text())
    assert manifest["original_prepared_inputs"] == 4
    assert manifest["logical_jobs"] == 4


def test_busy_gpu_check_rejects_foreign_occupancy(monkeypatch):
    monkeypatch.setattr(
        campaign.scheduler, "_gpu_memory_used", lambda: {0: 5, 1: 660},
    )
    campaign._check_gpus([0])
    with pytest.raises(RuntimeError, match="already occupied"):
        campaign._check_gpus([0, 1])
    with pytest.raises(RuntimeError, match="do not exist"):
        campaign._check_gpus([2])


def test_gpu_preflight_is_not_skipped_when_running_from_existing_dry_run(tmp_path, monkeypatch):
    root = tmp_path / "job"
    assert campaign.main(args(root, "--dry-run")) == 0
    called = []
    monkeypatch.setattr(campaign, "_check_frameworks", lambda *a: called.append("framework"))
    def refuse(gpus):
        called.append("occupancy")
        raise RuntimeError("GPU externally occupied")
    monkeypatch.setattr(campaign, "_check_gpus", refuse)
    assert campaign.main(args(root)) == 1
    assert called == ["framework", "occupancy"]
    assert not list(root.glob("records/*/*/*/status.json"))


def test_paper_campaign_locks_native_runtime_versions_across_resume(tmp_path, monkeypatch):
    root = tmp_path / "locked-env"
    arguments = [
        "--root", str(root), "--models", "qwen2",
        "--frameworks", "pytorch-native",
        "--variants", "train_lr_1e_3",
        "--scale", "smoke", "--gpus", "0",
    ]
    monkeypatch.setattr(campaign, "_check_gpus", lambda *a: None)
    monkeypatch.setattr(campaign, "_check_preflight", lambda *a, **k: None)
    def no_cuda_tasks(tasks, **kwargs):
        return {"planned_tasks": len(tasks), "task_results": {}}
    monkeypatch.setattr(campaign.scheduler, "run_campaign", no_cuda_tasks)
    monkeypatch.setattr(campaign, "_check_frameworks", lambda *a: {
        "pytorch-native": {"torch": "2.12", "python": "/venv-a/bin/python"}
    })
    assert campaign.main(arguments) == 0
    lock = root / "records/plan/environment_lock.json"
    assert json.loads(lock.read_text())["pytorch-native"]["torch"] == "2.12"
    monkeypatch.setattr(campaign, "_check_frameworks", lambda *a: {
        "pytorch-native": {"torch": "2.13", "python": "/venv-a/bin/python"}
    })
    assert campaign.main(arguments) == 1
    assert json.loads(lock.read_text())["pytorch-native"]["torch"] == "2.12"


def test_eight_gpu_campaign_defaults_to_eight_workers(tmp_path):
    """No --workers flag: eight-GPU launch schedules up to eight jobs."""
    root = tmp_path / "default-workers"
    assert campaign.main([
        "--root", str(root),
        "--models", "qwen2", "--frameworks", "pytorch-native",
        "--variants", "train_lr_1e_3",
        "--scale", "smoke", "--steps", "1", "--dry-run",
    ]) == 0
    manifest = json.loads((root / "records/plan/manifest.json").read_text())
    assert manifest["workers"] == 8
    assert manifest["gpu_ids"] == list(range(8))
    assert manifest["training_stages"] == 4
    assert campaign.main([
        "--root", str(root),
        "--models", "qwen2", "--frameworks", "pytorch-native",
        "--variants", "train_lr_1e_3",
        "--scale", "smoke", "--steps", "1", "--dry-run",
    ]) == 0
    # Changing a frozen campaign from 8 to 2 workers is prohibited:
    # no silent rescheduling with different parallelism.
    assert campaign.main([
        "--root", str(root),
        "--models", "qwen2", "--frameworks", "pytorch-native",
        "--variants", "train_lr_1e_3",
        "--scale", "smoke", "--steps", "1", "--dry-run", "--workers", "2",
    ]) == 1
