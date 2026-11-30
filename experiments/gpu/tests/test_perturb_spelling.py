"""Correct phase spelling in new GPU artifacts, read old evidence losslessly."""
from __future__ import annotations

import csv
import json

from experiments.gpu import run, scheduler
from experiments.gpu.manifest import create_manifest
from experiments.gpu.profile import profile
from experiments.gpu.stage_artifacts import existing_stage_dir


def test_new_campaign_and_stage_paths_use_perturb_only(tmp_path):
    manifest = create_manifest(
        ["qwen2"], ["pytorch-native"], scale="smoke",
        gpu_ids=[0], workers=1, steps=2,
        all_variants=False, selected_variants=["train_lr_1e_3"],
    )
    assert manifest["jobs"][0]["phases"] == ["baseline", "perturb"]
    assert run.PHASES == ("baseline", "perturb")
    assert not any("preturb" in phase for job in manifest["jobs"] for phase in job["phases"])
    results = run.execute(
        frameworks=["pytorch-native"], selected_models=["qwen2"],
        requested_variants=["train_lr_1e_3"], all_variants=False,
        scale="smoke", steps=2, seed=43, epsilon=1e-5,
        output_root=tmp_path / "output", records_root=tmp_path / "records",
        python_exec="python3", timeout=10, dry_run=True, resume=True,
    )
    assert len(results) == 4
    assert all(item["training"].endswith(("baseline", "perturb")) for item in results)
    assert (tmp_path / "records/qwen2/ancestor/pytorch-native-perturb/status.json").is_file()
    assert not (tmp_path / "records/qwen2/ancestor/pytorch-native-preturb").exists()


def test_existing_cuda_legacy_stage_status_is_read_only(tmp_path):
    rec_root = tmp_path / "records"
    out_root = tmp_path / "output"
    task = scheduler.Task("qwen2", "pytorch-native", "ancestor", 1, ())
    for phase in ("baseline", "preturb"):
        label = "pytorch-native-" + phase
        output = out_root / "qwen2" / "ancestor" / label
        records = rec_root / "qwen2" / "ancestor" / label
        output.mkdir(parents=True)
        records.mkdir(parents=True)
        (output / "final_output.pt").write_bytes(b"preserved original tensor")
        for filename in ("execution.csv", "training_log.csv", "trace_index.jsonl",
                         "runtime_environment.json"):
            (records / filename).write_text("{}")
        (records / "status.json").write_text(json.dumps({"status": "PASS"}))
    assert scheduler._task_result(task, rec_root, out_root) == "PASS"
    assert existing_stage_dir(
        rec_root, "qwen2", "ancestor", "pytorch-native-perturb"
    ).name == "pytorch-native-preturb"
    assert not (rec_root / "qwen2/ancestor/pytorch-native-perturb").exists()


def test_existing_cuda_old_phase_analysis_is_normalized(tmp_path):
    rec_root = tmp_path / "records"
    p = profile("qwen2", "ancestor", "pytorch-native", scale="smoke")
    for phase in ("baseline", "preturb"):
        label = "pytorch-native-" + phase
        folder = rec_root / "qwen2" / "ancestor" / label
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(p))
        (folder / "status.json").write_text(json.dumps({
            "model": "qwen2", "variant": "ancestor", "framework": "pytorch-native",
            "training": label, "phase": phase, "status": "PASS",
            "scale": "smoke", "wall_seconds": 1.0,
        }))
        with (folder / "execution.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["final_loss", "initialization"])
            writer.writeheader()
            writer.writerow({"final_loss": "1.5" if phase == "baseline" else "1.6",
                             "initialization": "seed-identical"})
    run._write_analysis(rec_root, [], meta={})
    metrics = list(csv.DictReader((rec_root / "analysis/data/metrics.csv").open()))
    assert len(metrics) == 1 and float(metrics[0]["max_abs_loss_delta"]) > 0
    summary = json.loads((rec_root / "qwen2/ancestor/status.json").read_text())
    assert "pytorch-native-perturb" in summary["trainings"]
    assert "pytorch-native-preturb" not in summary["trainings"]
    assert (rec_root / "qwen2/ancestor/pytorch-native-preturb").exists()
