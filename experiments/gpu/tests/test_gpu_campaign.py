"""Hardware-free invariants; native accelerator coverage is tested separately."""
from __future__ import annotations
import json
from pathlib import Path

import pytest

from experiments.gpu.profile import FRAMEWORKS, models, profile, variants
from experiments.gpu.run import execute


def test_paper_manifest_exact_count():
    from experiments.gpu.profile import gpu_parallel_variants
    assert len(models()) == 12
    source = sum(len(variants(m)) - len(gpu_parallel_variants(m)) for m in models())
    overlay = sum(len(gpu_parallel_variants(m)) for m in models())
    # 471 retained Ascend inputs (546 on disk minus the 7 superseded launcher
    # arms x 12 models) plus the CUDA-only parallel overlay.
    assert source == 471
    assert overlay == 123
    assert sum(len(variants(m)) for m in models()) == 594
    assert variants("qwen2")[0] == "ancestor"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_baseline_is_supported_for_qwen2(framework):
    p = profile("qwen2", "ancestor", framework, scale="smoke")
    # Every stack has a qualified eight-device path: FSDP keeps the arithmetic
    # bit-identical to a single device, so the ancestor is runnable everywhere.
    assert not p["unsupported"], p["unsupported"]
    assert p["parallel"]["tp"] == 1
    assert p["parallel"]["dp"] == 8
    assert p["parallel"]["mode"] == "fsdp"
    assert p["parallel"]["world_size"] == 8
    assert p["model"]["hidden_size"] == 256
    assert p["model"]["seq_length"] == 32
    assert p["steps"] == 1


def test_precision_and_optimizer_variants_are_effective():
    src = profile("qwen2", "ancestor", "pytorch-native")
    bf16 = profile("qwen2", "precision_bf16_on", "pytorch-native")
    assert bf16["training"]["precision"] == "bf16"
    assert not bf16["unsupported"], bf16["unsupported"]
    lr = profile("qwen2", "train_lr_1e_3", "pytorch-native")
    assert lr["training"]["learning_rate"] == 0.001
    assert lr["training"]["learning_rate"] != src["training"]["learning_rate"]
    wd = profile("qwen2", "train_weight_decay_0", "pytorch-native")
    assert wd["training"]["weight_decay"] == 0.0


def test_real_megatron_topology_and_no_fake_tp_for_pytorch():
    tp = profile("qwen2", "parallel_tp2", "megatron-core", scale="smoke")
    assert tp["parallel"]["tp"] == 2
    assert tp["parallel"]["mode"] == "tensor"
    # A TP mutation spends two devices on tensor sharding and the rest on data
    # parallelism, matching the original eight-device budget.
    assert tp["parallel"]["world_size"] == 8
    assert not tp["unsupported"]
    # The non-Megatron stacks now shard through torch DTensor / DeepSpeed
    # AutoTP, so TP is a real (not substituted) path for them as well.
    for framework in ("pytorch-native", "deepspeed", "transformers-accelerate"):
        native = profile("qwen2", "parallel_tp2", framework, scale="smoke")
        assert not native["unsupported"], (framework, native["unsupported"])
        assert native["parallel"]["mode"] == "tensor"


def test_new_architectures_are_native_not_aliases():
    for model in ("baichuan2", "grok1", "glm4", "chatglm3"):
        for framework in FRAMEWORKS:
            p = profile(model, "ancestor", framework)
            assert p["family"] in ("baichuan2", "grok1", "glm")
            # All four stacks now construct a real graph for these families;
            # Megatron represents them as native GPTModel configurations.
            assert not p["unsupported"], (model, framework, p["unsupported"])
    # Fused flash attention is a real SDPA backend pin for SDPA families.
    assert not profile("qwen2", "runtime_flash_attn_on", "pytorch-native")["unsupported"]


def test_native_source_variant_changes_are_read():
    p = profile("qwen2", "config_layernorm_eps_1e_7", "pytorch-native")
    assert p["model"]["layernorm_epsilon"] == pytest.approx(1e-7)
    assert p["mutation"]["changes"] == ["layernorm_epsilon"]
    assert "model" in p["mutation"]["effective_fields"]
    assert not p["unsupported"], p["unsupported"]


def test_legacy_output_and_record_layout(tmp_path):
    out = tmp_path / "output"
    rec = tmp_path / "records"
    result = execute(
        frameworks=list(FRAMEWORKS),
        selected_models=["qwen2"], requested_variants=["train_weight_decay_0"],
        all_variants=False, scale="smoke", steps=1, seed=43, epsilon=1e-5,
        output_root=out, records_root=rec, python_exec="python3",
        timeout=30, dry_run=True, resume=False,
    )
    assert len(result) == 4 * 2 * 2
    assert sum(x["status"] == "PLANNED" for x in result) == 16
    assert sum(x["status"] == "UNSUPPORTED" for x in result) == 0
    for fw in FRAMEWORKS:
        for variant in ("ancestor", "train_weight_decay_0"):
            for phase in ("baseline", "perturb"):
                directory = rec / "qwen2" / variant / (fw + "-" + phase)
                assert (directory / "config.json").is_file()
                assert (directory / "mutated_config.yaml").is_file()
                assert (directory / "mutating.json").is_file()
                assert (directory / "status.json").is_file()
    summary = json.loads((rec / "analysis/data/summary.json").read_text())
    assert summary["status_counts"]["PLANNED"] == 16
    assert summary["status_counts"].get("UNSUPPORTED", 0) == 0
    assert (rec / "analysis/summary.md").exists()


def test_never_rewrite_ascend_stage_dirs(tmp_path):
    keep = tmp_path / "output/qwen2/ancestor/pta-baseline/dont-touch.pt"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"original")
    execute(
        frameworks=["pytorch-native"],
        selected_models=["qwen2"], requested_variants=[],
        all_variants=False, scale="smoke", steps=1, seed=43, epsilon=1e-5,
        output_root=tmp_path / "output", records_root=tmp_path / "records",
        python_exec="python3", timeout=30, dry_run=True, resume=False,
    )
    assert keep.read_bytes() == b"original"


def test_completed_stage_cannot_be_overwritten_by_another_scale(tmp_path):
    out, records = tmp_path / "output", tmp_path / "records"
    args = dict(
        frameworks=["pytorch-native"], selected_models=["qwen2"], requested_variants=[],
        all_variants=False, steps=1, seed=43, epsilon=1e-5, output_root=out,
        records_root=records, python_exec="python3", timeout=15,
        dry_run=True, resume=False,
    )
    execute(scale="smoke", **args)
    status = records / "qwen2/ancestor/pytorch-native-baseline/status.json"
    data = json.loads(status.read_text())
    data["status"] = "PASS"
    status.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different scale/seed/steps"):
        execute(scale="paper", **args)
    assert json.loads(status.read_text())["status"] == "PASS"



def test_reduced_smoke_preserves_scalar_mutation_effects():
    for model in ("qwen2", "baichuan2", "grok1"):
        initial = profile(model, "ancestor", "pytorch-native", scale="smoke")
        hidden = profile(model, "config_hidden_size_scaled_0_75", "pytorch-native", scale="smoke")
        ffn = profile(model, "config_ffn_hidden_size_scaled_0_75", "pytorch-native", scale="smoke")
        assert hidden["model"]["hidden_size"] != initial["model"]["hidden_size"]
        assert ffn["model"]["ffn_hidden_size"] != initial["model"]["ffn_hidden_size"]


def test_new_native_grok_moe_expert_mutation():
    a = profile("grok1", "ancestor", "pytorch-native", scale="smoke")
    b = profile("grok1", "config_num_moe_experts_8", "pytorch-native", scale="smoke")
    assert a["moe"]["num_experts"] == 4
    assert b["moe"]["num_experts"] == 8
    assert "moe" in b["mutation"]["effective_fields"]
    assert not b["unsupported"], b["unsupported"]



def test_megatron_cp2_is_real_and_cp_is_megatron_only():
    p = profile("qwen2", "parallel_context_parallel_2", "megatron-core", scale="smoke")
    assert p["parallel"]["cp"] == 2
    assert p["parallel"]["mode"] == "context"
    assert not p["unsupported"]
    assert profile("qwen2", "parallel_context_parallel_2", "pytorch-native")["unsupported"]



def test_pangu_gpt2_gqa_variants_must_not_be_reported_as_executed():
    # Native HF GPT2 performs full multi-head attention and silently ignores
    # num_key_value_heads. A runnable profile would falsify RQ3 attribution.
    for name in (
        "config_num_query_groups_1",
        "config_num_query_groups_half",
        "config_num_query_groups_equal_heads",
    ):
        p = profile("pangu", name, "pytorch-native", scale="smoke")
        assert any("no KV-group projection" in reason for reason in p["unsupported"]), p["unsupported"]


def test_fsdp_default_budget_and_explicit_tp_without_fallback():
    # Ordinary configurations spend all eight devices on the bit-exact FSDP
    # path rather than on tensor parallelism; that keeps baseline and
    # perturbation numerically comparable with single-device history.
    for name in ("ancestor", "train_lr_1e_3", "config_num_query_groups_1", "config_num_query_groups_half"):
        p = profile("qwen2", name, "megatron-core", scale="paper")
        assert p["parallel"]["tp"] == 1
        assert p["parallel"]["dp"] == 8
        assert p["parallel"]["mode"] == "fsdp"
        assert p["parallel"]["world_size"] == 8
    # Explicit topology changes still select the requested model parallelism,
    # and the remaining devices go to data parallelism within the same budget.
    for name, value in (("parallel_tp1", 1), ("parallel_tp2", 2), ("parallel_tp4", 4)):
        p = profile("qwen2", name, "megatron-core")
        assert p["parallel"]["tp"] == value
        assert p["parallel"]["world_size"] == 8
    p = profile("qwen2", "parallel_pipeline_parallel_2", "megatron-core")
    assert p["parallel"]["tp"] == 1 and p["parallel"]["pp"] == 2
    # A framework without a Megatron-style layer schedule cannot claim PP.
    for framework in ("pytorch-native", "deepspeed", "transformers-accelerate"):
        p = profile("qwen2", "parallel_pipeline_parallel_2", framework)
        assert p["unsupported"]
        assert any("Megatron-Core" in r for r in p["unsupported"])
        # But the plain FSDP ancestor is runnable on every stack.
        assert not profile("qwen2", "ancestor", framework)["unsupported"]
        # And real tensor parallelism is implemented natively for them.
        assert not profile("qwen2", "parallel_tp2", framework)["unsupported"]
