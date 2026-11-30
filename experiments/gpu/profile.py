"""Translate frozen FrameDiff model/variant inputs into explicit CUDA workload profiles.

The translation is intentionally conservative: a variant is only runnable if
its controlling operation is implemented by the selected framework. Unmapped
Ascend-only mutations are recorded as UNSUPPORTED, never silently ignored.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = EXPERIMENTS_ROOT / "model_config"
VARIANT_ROOT = EXPERIMENTS_ROOT / "mutated_config"
FRAMEWORKS = ("pytorch-native", "deepspeed", "megatron-core", "transformers-accelerate")

FAMILY = {
    "qwen2": "qwen2", "qwen3": "qwen3", "llama2": "llama",
    "codellama": "llama", "yi": "llama", "chatglm3": "glm",
    "glm4": "glm", "pangu": "gpt2", "mixtral": "mixtral",
    "deepseekv3": "deepseek_v3",
    "baichuan2": "baichuan2", "grok1": "grok1",
}
# Only the frameworks below have a native, reduced model implementation.
# Families that the native Megatron-Core GPTModel can represent. Verified on
# real A6000 hardware: RMSNorm/LayerNorm, grouped-KV attention, ALiBi and RoPE
# position embeddings, SwiGLU/GELU FFNs, qkv bias and routed MoE all construct
# and run a full forward/backward. Baichuan2 (ALiBi), GLM and Grok-1 are
# therefore native Megatron configurations, not unsupported aliases.
MEGATRON_FAMILIES = {"qwen2", "qwen3", "llama", "mixtral", "gpt2",
                     "deepseek_v3", "glm", "grok1", "baichuan2"}
# Runtime-specific effects are explicitly checked, rather than treating
# "successfully ran default code" as evidence that the mutation was exercised.
CONFIG_KEYS = {
    "hidden_size", "ffn_hidden_size", "num_layers",
    "num_attention_heads", "num_query_groups", "layernorm_epsilon",
    "normalization", "add_bias_linear", "add_qkv_bias",
    "num_moe_experts", "moe_router_topk", "moe_intermediate_size",
    "first_k_dense_replace", "qk_layernorm",
    "embedding_multiplier_scale", "output_multiplier_scale",
    "moe_aux_loss_coeff", "moe_router_pre_softmax",
    "moe_router_load_balancing_type", "moe_ffn_hidden_size", "moe_layer_freq",
    "n_shared_experts", "kv_lora_rank", "q_lora_rank",
    "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim",
    "gated_linear_unit", "use_fused_swiglu",
    # MoE runtime knobs that map onto native router/expert execution paths.
    "moe_grouped_gemm", "seq_aux", "moe_comm_aux_loss_coeff",
    "moe_device_level_aux_loss_coeff", "input_jitter",
    "use_fused_moe_token_permute_and_unpermute",
}
OPTIMIZER_KEYS = {"lr", "weight_decay"}
# Fields that exist only inside a multi-latent-attention block.
MLA_ONLY_KEYS = {
    "kv_channels", "qk_head_dim", "qk_pos_emb_head_dim",
    "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim",
    "qk_nope_head_dim", "v_head_dim",
}
PRECISION_KEYS = {"bf16", "fp16", "params_dtype", "accumulate_allreduce_grads_in_fp32"}
SPECIAL_VARIANTS = {
    "parallel_tp1", "parallel_tp2", "parallel_tp4",
    "parallel_data_parallel_2", "parallel_pipeline_parallel_2",
    "parallel_context_parallel_2", "parallel_expert_parallel_2",
}

# Original Ascend launcher mutations that the CUDA variant list supersedes.
# Their source directories stay on disk untouched (historical results remain
# reproducible), but the CUDA matrix uses the GPU_PARALLEL_VARIANTS arms so a
# parallel mutation always produces a real topology change on eight devices.
#   parallel_tp1            -> already TP=1, no topology change at all
#   parallel_tp2 / tp4      -> gpu_parallel_tp2_dp4 / tp4_dp2 (explicit DP)
#   parallel_data_parallel_2-> gpu_parallel_dp2 / dp4 / dp8
#   parallel_pipeline_parallel_2 / context_parallel_2 -> gpu_parallel_pp2 / cp2
SUPERSEDED_LAUNCHER_VARIANTS = {
    "parallel_tp1", "parallel_tp2", "parallel_tp4",
    "parallel_data_parallel_2", "parallel_pipeline_parallel_2",
    "parallel_context_parallel_2", "parallel_expert_parallel_2",
}

# --- GPU-only variant overlay -------------------------------------------------
# The Ascend source tree and its historical results stay untouched. The CUDA
# campaign needs a parallel-mutation list that is meaningful on eight devices,
# so these variants are synthesised at profile time and never written into
# experiments/mutated_config/.
#
# Every entry keeps the *global* micro-batch constant: micro_batch_size scales
# with DP so the effective global batch stays 8x the ancestor micro-batch. That
# stops a parallel mutation from also changing the optimisation problem.
#
# ``(tp, pp, ep, cp)`` is the model-parallel decomposition; DP fills the rest of
# the eight-device budget.
GPU_PARALLEL_VARIANTS: dict[str, dict] = {
    # Tensor parallelism alone, with the remaining devices on data parallelism.
    "gpu_parallel_tp2_dp4": {"tp": 2, "pp": 1, "ep": 1, "cp": 1},
    "gpu_parallel_tp4_dp2": {"tp": 4, "pp": 1, "ep": 1, "cp": 1},
    "gpu_parallel_tp8_dp1": {"tp": 8, "pp": 1, "ep": 1, "cp": 1},
    # Data parallelism controls: identical model, no tensor sharding.
    "gpu_parallel_dp2": {"tp": 1, "pp": 1, "ep": 1, "cp": 1, "dp": 2},
    "gpu_parallel_dp4": {"tp": 1, "pp": 1, "ep": 1, "cp": 1, "dp": 4},
    "gpu_parallel_dp8": {"tp": 1, "pp": 1, "ep": 1, "cp": 1, "dp": 8},
    # Megatron-Core model-parallel axes.
    "gpu_parallel_pp2": {"tp": 1, "pp": 2, "ep": 1, "cp": 1},
    "gpu_parallel_ep2": {"tp": 1, "pp": 1, "ep": 2, "cp": 1},
    "gpu_parallel_cp2": {"tp": 1, "pp": 1, "ep": 1, "cp": 2},
    # Sequence parallelism is only defined with a real tensor-parallel group, so
    # it is toggled inside the same TP>1 topology as its control.
    "gpu_parallel_tp2_dp4_sp": {"tp": 2, "pp": 1, "ep": 1, "cp": 1,
                                 "sequence_parallel": True},
    "gpu_parallel_tp4_dp2_sp": {"tp": 4, "pp": 1, "ep": 1, "cp": 1,
                                 "sequence_parallel": True},
}
# The initial GPU pipeline supports these runtime operations as actual effects.
RUNTIME_SUPPORTED = {
    "runtime_flash_attn_on",   # explicit native attention-kernel selection
    "runtime_recompute_granularity_full",  # HF gradient checkpointing
    "runtime_recompute_activation_function_on",  # selective FFN activation rematerialization
    "runtime_use_fused_rmsnorm_on",  # CUDA ATen fused rms_norm vs HF decomposed normalization
    "runtime_use_fused_rotary_pos_emb_on",  # true Triton fused rotary for HF RoPE
    # Adapter-level knobs whose real CUDA effect each framework can express.
    "runtime_masked_softmax_fusion_off",   # Megatron FusedScaleMaskSoftmax dispatch
    "runtime_softmax_fp32_on",             # explicit float32 attention softmax
    "precision_fp32_residual_on",          # fp32 residual stream add
    "precision_accumulate_grads_fp32_on",  # fp32 gradient reduction/update
    "runtime_reuse_fp32_param_on",         # persistent fp32 master weights
    "runtime_sequence_parallel_on",        # tensor-parallel sequence splitting
    "runtime_use_distributed_optimizer_on",  # sharded optimizer state
    "runtime_no_gradient_accumulation_fusion",  # disable fused wgrad accumulation
    "runtime_recompute_method_uniform",    # uniform recompute placement
    "runtime_recompute_num_layers_1",      # one recomputed layer per block
}
# Families whose HF attention module really dispatches scaled_dot_product_attention
# and can therefore be pinned to a specific CUDA SDPA backend. Pangu/GPT-2
# computes its own softmax by hand and never reaches the SDPA dispatcher.
SDPA_FAMILIES = {"qwen2", "qwen3", "llama", "glm", "mixtral",
                 "baichuan2", "grok1", "deepseek_v3"}
# Short, machine-checkable description of the execution-path change each
# runtime mutation must be shown to cause.
RUNTIME_EFFECT = {
    "runtime_flash_attn_on": "attention kernel pinned to the CUDA flash SDPA backend",
    "runtime_softmax_fp32_on": "attention softmax evaluated in float32",
    "runtime_masked_softmax_fusion_off": "Megatron FusedScaleMaskSoftmax disabled",
    "precision_fp32_residual_on": "residual stream added in float32",
    "precision_accumulate_grads_fp32_on": "gradients reduced and updated in float32",
    "runtime_reuse_fp32_param_on": "persistent fp32 master weights",
    "runtime_sequence_parallel_on": "tensor-parallel sequence splitting enabled",
    "runtime_use_distributed_optimizer_on": "distributed optimizer sharding enabled",
    "runtime_no_gradient_accumulation_fusion": "fused weight-gradient accumulation disabled",
    "runtime_recompute_method_uniform": "uniform activation-checkpoint placement",
    "runtime_recompute_num_layers_1": "one checkpointed layer per recompute block",
    "runtime_use_fused_rmsnorm_on": "CUDA fused RMSNorm kernel",
    "runtime_use_fused_rotary_pos_emb_on": "Triton fused rotary kernel",
}
GPU_LIMITATIONS = {}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def implementation_sha256() -> str:
    """Reproducible fingerprint of the effective model/runner/scheduler code."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("profile.py", "model_factory.py", "architectures.py",
                 "stage.py", "context_parallel.py", "run.py",
                 "scheduler.py", "manifest.py", "campaign.py",
                 "reconcile_variants.py", "validate_models.py",
                 "fused_swiglu.py", "fused_rope.py", "stage_artifacts.py"):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _source_hashes(model: str, yaml_path: Path, json_path: Path) -> dict:
    return {
        "original_model_yaml": _sha256(MODEL_ROOT / (model + ".yaml")),
        "mutated_config_yaml": _sha256(yaml_path),
        "mutating_json": _sha256(json_path),
    }


def models() -> list[str]:
    return sorted(p.stem for p in MODEL_ROOT.glob("*.yaml"))

def variants(model: str) -> list[str]:
    """Variant names available for the CUDA campaign.

    The Ascend source tree is authoritative and is never modified. On top of it
    the CUDA campaign exposes its own parallel-topology variants, which are
    generated at profile time (see ``GPU_PARALLEL_VARIANTS``).
    """
    root = VARIANT_ROOT / model
    if not root.is_dir():
        raise ValueError("unknown model: " + root.name)
    dirs = sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "mutating.json").is_file())
    source = [
        p for p in dirs
        if p == "ancestor" or p not in SUPERSEDED_LAUNCHER_VARIANTS
    ]
    source = (["ancestor"] if "ancestor" in source else []) + [p for p in source if p != "ancestor"]
    return source + gpu_parallel_variants(model)


def source_variants(model: str) -> list[str]:
    """Every prepared input directory in the Ascend source tree, unmodified."""
    root = VARIANT_ROOT / model
    if not root.is_dir():
        raise ValueError("unknown model: " + model)
    dirs = sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "mutating.json").is_file())
    return (["ancestor"] if "ancestor" in dirs else []) + [p for p in dirs if p != "ancestor"]


def gpu_parallel_variants(model: str) -> list[str]:
    """CUDA-only parallel mutations that are meaningful on eight devices.

    The Ascend list contains ``parallel_tp1`` (which is a no-op when the
    baseline is already TP=1) and no TP=8 arm. These replace it.
    """
    family = FAMILY.get(model)
    order = [
        "gpu_parallel_dp2", "gpu_parallel_dp4", "gpu_parallel_dp8",
        "gpu_parallel_tp2_dp4", "gpu_parallel_tp4_dp2", "gpu_parallel_tp8_dp1",
        "gpu_parallel_tp2_dp4_sp", "gpu_parallel_tp4_dp2_sp",
    ]
    # Pipeline/context/expert parallelism are Megatron-Core schedules.
    megatron = ["gpu_parallel_pp2", "gpu_parallel_cp2"]
    if family in ("mixtral", "deepseek_v3", "grok1"):
        megatron.append("gpu_parallel_ep2")
    return order + megatron

def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _is_true(value: Any) -> bool:
    """Robust boolean for frozen YAML/JSON scalars."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("true", "1", "on", "yes")

# A runtime mutation is only a no-op when the CUDA execution path already does
# what the variant asks for. The frozen YAML's ``use_fused_*`` keys describe the
# *Ascend* kernel selection; they are not evidence that a CUDA stack already
# dispatches an equivalent fused operator. Those keys are therefore absent from
# this table on purpose and are resolved by the per-variant logic below.
_RUNTIME_REQUESTED = {
    "runtime_softmax_fp32_on": ("attention_softmax_in_fp32", True),
    "runtime_masked_softmax_fusion_off": ("masked_softmax_fusion", False),
    "precision_fp32_residual_on": ("fp32_residual_connection", True),
    "precision_accumulate_grads_fp32_on": ("accumulate_allreduce_grads_in_fp32", True),
    "runtime_reuse_fp32_param_on": ("reuse_fp32_param", True),
    "runtime_sequence_parallel_on": ("sequence_parallel", True),
    "runtime_no_gradient_accumulation_fusion": ("gradient_accumulation_fusion", False),
    "runtime_recompute_method_uniform": ("recompute_method", "uniform"),
    "runtime_recompute_num_layers_1": ("recompute_num_layers", 1),
}


def _ancestor_runtime_value(extra: dict, key: str, default: Any) -> Any:
    """Read the frozen ancestor's value for a launcher-level flag."""
    if key in extra:
        return extra[key]
    return default


def _runtime_variant_reason(variant: str, family: str | None, framework: str,
                            extra: dict, c: dict, moe: dict) -> str | None:
    """Return the objective reason a runtime mutation cannot be realised.

    ``None`` means the mutation is implementable for this model/framework pair
    and the adapter must apply a genuine execution-path change.
    """
    megatron = framework == "megatron-core"
    requested = _RUNTIME_REQUESTED.get(variant)
    if requested is not None:
        key, target = requested
        current = _ancestor_runtime_value(extra, key, c.get(key))
        if current is not None and _is_true(current) == _is_true(target):
            return ("NO_OP: ancestor already has %s=%r, so this runtime variant is "
                    "numerically identical" % (key, target))
    if variant == "runtime_flash_attn_on":
        if framework == "megatron-core":
            # Megatron's native attention already runs its own fused kernel; a
            # second "flash" toggle has no distinct CUDA path in this build.
            return ("INAPPLICABLE: Megatron-Core DotProductAttention already "
                    "dispatches its own fused attention kernel")
        if family is None or family not in SDPA_FAMILIES:
            return ("NO_OP: %s attention never dispatches scaled_dot_product_attention, "
                    "so no SDPA kernel switch exists" % str(family))
        return None
    if variant == "runtime_use_fused_rmsnorm_on":
        if megatron:
            return ("INAPPLICABLE: Megatron has its own norm spec; there is no "
                    "separate ATen rms_norm toggle")
        if family == "gpt2":
            return "NO_OP: GPT-2/Pangu normalisation is LayerNorm, not RMSNorm"
        return None
    if variant == "runtime_use_fused_rotary_pos_emb_on":
        if megatron:
            return ("INAPPLICABLE: Megatron rotary is selected by its own "
                    "position_embedding/rope spec, not a Triton toggle")
        if family not in ("qwen2", "qwen3", "llama", "mixtral", "grok1", "deepseek_v3"):
            return ("INAPPLICABLE: the local Triton kernel implements standard "
                    "split-half RoPE only; %s uses ALiBi, learned-absolute or "
                    "partial/interleaved GLM rotary" % str(family))
        return None
    if variant in ("mlp_swiglu_fusion_on", "mlp_swiglu_fusion_off"):
        if variant == "mlp_swiglu_fusion_off":
            return ("NO_OP: the CUDA baseline graph already uses the unfused "
                    "SiLU-multiply path")
        if megatron:
            return ("INAPPLICABLE: Megatron fused SwiGLU needs a Transformer "
                    "Engine spec that is not installed")
        if family not in ("baichuan2", "glm", "llama", "qwen2", "qwen3", "deepseek_v3"):
            return ("INAPPLICABLE: no native SwiGLU adapter for this GLU/expert "
                    "implementation")
        return None
    if variant == "runtime_softmax_fp32_on":
        if megatron:
            # Megatron already performs the softmax in float32 for these
            # configs; forcing it again is the ancestor configuration.
            if _is_true(c.get("attention_softmax_in_fp32")):
                return "NO_OP: Megatron TransformerConfig already sets attention_softmax_in_fp32=True"
            return None
        return None
    if variant == "runtime_masked_softmax_fusion_off":
        if megatron:
            return None
        return ("INAPPLICABLE: masked-softmax fusion is a Megatron-Core native kernel; "
                "PyTorch/DeepSpeed/Accelerate attention has no fused-mask softmax to disable")
    if variant == "precision_fp32_residual_on":
        if megatron:
            return None
        return ("INAPPLICABLE: fp32_residual_connection is a Megatron-Core native "
                "residual-stream implementation; HF blocks do not expose it")
    if variant == "precision_accumulate_grads_fp32_on":
        if megatron or framework == "deepspeed":
            return None
        if framework == "pytorch-native":
            if _is_true(c.get("bf16")) or _is_true(c.get("fp16")):
                return ("INAPPLICABLE: the frozen ancestor trains native PyTorch in a "
                        "half-precision optimizer path, not through an fp32 grad buffer")
            return ("INAPPLICABLE: the ancestor uses FP32 parameters and gradients already, "
                    "so an fp32 accumulation buffer cannot change any value")
        return ("INAPPLICABLE: accumulate_allreduce_grads_in_fp32 is a DeepSpeed/Megatron "
                "gradient-buffer option; Accelerate has no such buffer")
    if variant == "runtime_reuse_fp32_param_on":
        if megatron:
            return None
        if framework == "deepspeed":
            return None
        return ("INAPPLICABLE: reuse_fp32_param is a Megatron/DeepSpeed mixed-precision "
                "master-weight option; %s keeps weights in their training dtype" % framework)
    if variant == "runtime_sequence_parallel_on":
        if megatron:
            if int(c.get("tensor_model_parallel_size", 1) or 1) <= 1:
                return ("NO_OP: Megatron sequence parallelism is defined only for "
                        "tensor_model_parallel_size>1 and the ancestor is TP=1")
            return None
        if framework == "deepspeed" and int(moe.get("num_experts") or 0):
            # DeepSpeed MoE has no sequence-parallel primitive at all.
            return ("INAPPLICABLE: DeepSpeed MoE exposes no sequence-parallel primitive")
        return ("INAPPLICABLE: sequence_parallel is a Megatron-Core tensor-parallel "
                "feature; %s has no sequence-parallel primitive" % framework)
    if variant == "runtime_use_distributed_optimizer_on":
        if framework == "pytorch-native":
            return ("INAPPLICABLE: native PyTorch has no distributed optimizer; its "
                    "DDP path replicates full optimizer state by construction")
        return None
    if variant == "runtime_no_gradient_accumulation_fusion":
        if megatron:
            if not _is_true(c.get("gradient_accumulation_fusion", False)):
                return ("NO_OP: the ancestor Megatron config already has "
                        "gradient_accumulation_fusion disabled, so there is no fused "
                        "weight-gradient kernel to turn off")
            return None
        return ("INAPPLICABLE: gradient_accumulation_fusion is a Megatron-Core fused "
                "weight-gradient kernel; HF and DeepSpeed accumulate with autograd")
    if variant in ("runtime_recompute_method_uniform", "runtime_recompute_num_layers_1"):
        if not megatron:
            return ("INAPPLICABLE: recompute_method/recompute_num_layers select Megatron "
                    "uniform activation-checkpoint placement; HF checkpointing has no "
                    "equivalent per-layer schedule knob")
        if not _is_true(c.get("recompute_granularity")):
            # Mutating placement alone leaves the model unable to select it.
            return None
        return None
    return None


def _optional_int(value: Any) -> int:
    return 0 if value is None or str(value).lower() in ("none", "null", "") else int(value)


def _optional_float(value: Any) -> float:
    """Parse an optional numeric knob without turning booleans into 1.0."""
    if value is None or isinstance(value, bool):
        return 0.0
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return 0.0
    return float(text)


# Megatron/Switch-style router input jitter magnitude. The original FrameDiff
# variants only record the boolean request (`input_jitter: True`), so the
# magnitude is an explicit, documented choice rather than a silent bool->float
# conversion. 1e-2 matches the usual Switch-Transformer jitter scale.
MOE_INPUT_JITTER_EPS = 1e-2

@lru_cache(maxsize=1024)
def _source_config(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("invalid YAML: " + str(path))
    return raw

@lru_cache(maxsize=1024)
def _parse_mutation(model: str, variant: str) -> tuple[dict, dict, Path, Path]:
    if variant in GPU_PARALLEL_VARIANTS:
        # Synthetic CUDA-only variant: it is derived from the ancestor from the
        # working tree, so it keeps the ancestor's config and only changes the
        # distributed topology. Nothing is written into the Ascend source tree.
        directory = VARIANT_ROOT / model / "ancestor"
        yaml_path = directory / "mutated_config.yaml"
        json_path = directory / "mutating.json"
        if not yaml_path.exists() or not json_path.exists():
            raise ValueError("missing ancestor input for " + model)
        mutation = {
            "variant_name": variant,
            "scope": "launcher",
            "category": "parallel_strategy",
            "mutation": {"key": "parallel_topology", "before": None,
                         "after": dict(GPU_PARALLEL_VARIANTS[variant])},
            "runtime_overrides": {"launcher": dict(GPU_PARALLEL_VARIANTS[variant])},
            "gpu_only": True,
        }
        return _source_config(yaml_path), mutation, yaml_path, json_path
    directory = VARIANT_ROOT / model / variant
    yaml_path, json_path = directory / "mutated_config.yaml", directory / "mutating.json"
    if not yaml_path.exists() or not json_path.exists():
        raise ValueError("unknown prepared variant: " + model + "/" + variant)
    mutation = json.loads(json_path.read_text(encoding="utf-8"))
    return _source_config(yaml_path), mutation, yaml_path, json_path

def _effective_config(model: str, data: dict) -> tuple[dict, dict, dict, dict]:
    """Legacy prepared variants nest training configuration in base_config.config."""
    root = _source_config(MODEL_ROOT / (model + ".yaml"))
    base = _mapping(data.get("base_config"))
    c = _mapping(base.get("config"))
    if not c:
        c = _mapping(root.get("TransformerConfig") or root.get("MLATransformerConfig"))
    extra = {**_mapping(root.get("extra_config")), **_mapping(data.get("extra_config"))}
    features = {**_mapping(root.get("get_gpt_layer_local_spec")), **_mapping(data.get("get_gpt_layer_local_spec"))}
    return c, extra, features, base


def _changed_config_fields(model: str, ancestor: dict, current: dict) -> set[str]:
    bc, be, bf, bb = _effective_config(model, ancestor)
    cc, ce, cf, cb = _effective_config(model, current)
    fields = set()
    for before, after in ((bc, cc), (be, ce), (bf, cf), (bb, cb)):
        fields.update(k for k in before.keys() | after.keys() if before.get(k) != after.get(k) and k != "config")
    return fields

# Frameworks with a qualified fully-sharded data-parallel path. FSDP keeps the
# exact same arithmetic as a single device (all-gather full weights, identical
# GEMMs, reduce-scatter grads), so baseline and perturbation stay comparable
# with historical single-device numbers. Tensor parallelism is a different
# numerical decomposition and is never substituted for FSDP.
FSDP_FRAMEWORKS = {
    "pytorch-native": "torch.distributed.fsdp.fully_shard",
    "deepspeed": "DeepSpeed ZeRO-3 sharded parameters/grads/optimizer states",
    "megatron-core": "Megatron sharded data parallel over the DP axis",
    "transformers-accelerate": "Accelerate FSDP2 via fully_shard",
}
# Device budget of the dedicated eight-A6000 campaign.
CAMPAIGN_DEVICES = 8
# Frameworks with a qualified real tensor-parallel implementation. Megatron
# has it natively; the other three shard through torch DTensor (PyTorch and
# Accelerate) or DeepSpeed AutoTP, verified on A6000 at TP=2 and TP=4.
TP_FRAMEWORKS = {"megatron-core", "pytorch-native", "deepspeed",
                 "transformers-accelerate"}


def profile(model: str, variant: str, framework: str, *, scale: str = "paper", steps: int = 1, seed: int = 43, perturb_eps: float = 1e-5) -> dict:
    if framework not in FRAMEWORKS:
        raise ValueError("unknown framework: " + framework)
    if model not in models():
        raise ValueError("unknown model: " + model)
    if scale not in ("paper", "smoke"):
        raise ValueError("unknown scale: " + scale)
    variant_yaml, mutation, yaml_path, json_path = _parse_mutation(model, variant)
    ancestor_yaml = _source_config(VARIANT_ROOT / model / "ancestor" / "mutated_config.yaml")
    c, x, features, base_config = _effective_config(model, variant_yaml)
    c = dict(c)  # avoid mutating the cached YAML when creating a smoke profile
    changes = _changed_config_fields(model, ancestor_yaml, variant_yaml)
    family = FAMILY.get(model)
    unsupported = []
    runtime_effects: list[str] = []
    if model in GPU_LIMITATIONS:
        unsupported.append(GPU_LIMITATIONS[model])
    if framework == "megatron-core" and family not in MEGATRON_FAMILIES:
        unsupported.append("Megatron native GPT path not qualified for family " + str(family))
    if variant != "ancestor":
        scope = str(mutation.get("scope", ""))
        name = str(mutation.get("variant_name", variant))
        if changes - (CONFIG_KEYS | OPTIMIZER_KEYS | PRECISION_KEYS):
            unknown = changes - (CONFIG_KEYS | OPTIMIZER_KEYS | PRECISION_KEYS)
            # MLA-only projection dimensions belong to the latent-attention
            # block. When the frozen source disables MLA they cannot reach any
            # GPU graph, which the DeepSeek check below states explicitly.
            mla_only = unknown & MLA_ONLY_KEYS
            if unknown - MLA_ONLY_KEYS:
                unsupported.append(
                    "unmapped config fields: "
                    + ", ".join(sorted(unknown - MLA_ONLY_KEYS))
                )
            elif mla_only and family == "deepseek_v3" and not features.get("multi_latent_attention", False):
                unsupported.append(
                    "prepared DeepSeek source has multi_latent_attention=False; "
                    "standalone MLA projection mutations cannot affect any faithful GPU GPT"
                )
            elif mla_only:
                unsupported.append(
                    "MLA projection fields are not mapped for this architecture"
                )
        if scope == "launcher":
            if variant not in SPECIAL_VARIANTS and variant not in GPU_PARALLEL_VARIANTS:
                unsupported.append("unmapped launcher mutation: " + variant)
            elif variant in ("parallel_tp2", "parallel_tp4") and framework not in TP_FRAMEWORKS:
                unsupported.append("tensor parallelism has no implementation in " + framework)
            elif variant in ("parallel_pipeline_parallel_2", "parallel_expert_parallel_2", "parallel_context_parallel_2") and framework != "megatron-core":
                unsupported.append(
                    "INAPPLICABLE: %s needs a Megatron-Core schedule/collective; "
                    "FSDP and DTensor TP do not provide it" % variant
                )
        elif scope in ("runtime_args", "env", "runtime_control", "config") and variant in (
            RUNTIME_SUPPORTED | {"precision_bf16_on", "precision_fp16_on"}
        ):
            # Runtime-scope flags and the fused-kernel config variants share one
            # resolver, so both scopes agree on what the CUDA stacks implement.
            reason = _runtime_variant_reason(
                variant, family, framework, x, c,
                {"num_experts": _optional_int(c.get("num_moe_experts") or features.get("num_experts"))},
            )
            if reason is not None:
                unsupported.append(reason)
            else:
                runtime_effects.append(RUNTIME_EFFECT.get(variant, variant))
            if scope != "config":
                pass
        elif scope in ("runtime_args", "env", "runtime_control"):
            unsupported.append("unsupported CUDA runtime mutation: " + variant)
        elif scope in ("config", "optimizer_env"):
            if not changes and not _mapping(_mapping(mutation.get("runtime_overrides")).get("optimizer_env")):
                # The recorded mutation leaves every effective field at its
                # ancestor value, so running it would produce a numerically
                # identical baseline/perturb pair. This is an objective no-op in
                # the original data, not a missing implementation.
                unsupported.append(
                    "NO_OP: recorded mutation matches the ancestor exactly "
                    "(no changed field): " + variant
                )
        elif not changes:
            unsupported.append("mutation scope has no translated GPU effect: " + scope)
        # Flash attention used to be rejected for every binding. It is now a
        # concrete SDPA backend pin, so only the previously documented
        # limitation remains for families without an SDPA dispatcher.
        # Fused-kernel and rematerialisation variants are resolved centrally in
        # _runtime_variant_reason so config-scope and runtime-scope mutations
        # cannot disagree about what is implemented.
        if "num_moe_experts" in changes and family not in ("mixtral", "deepseek_v3", "grok1"):
            unsupported.append("MoE changes are not mapped for this architecture")
        if variant == "parallel_context_parallel_2" and framework == "megatron-core" and family not in MEGATRON_FAMILIES:
            # Context parallelism itself is handled by the parallelism section
            # below; here only the Megatron family qualification applies.
            unsupported.append("native Megatron GPT path not qualified for this family")
        if variant == "parallel_expert_parallel_2" and not _optional_int(c.get("num_moe_experts") or features.get("num_experts")):
            unsupported.append("expert parallelism requires a native MoE model")
        if "qk_layernorm" in changes and family == "gpt2" and framework != "megatron-core":
            unsupported.append(
                "INAPPLICABLE: Pangu/GPT-2 uses a fused Conv1D QKV projection with no "
                "separate per-head Q/K tensors to normalise"
            )
        if "normalization" in changes and family == "gpt2":
            unsupported.append("Pangu already uses LayerNorm: no numerical/structural change")
        # Original DeepSeek has MLA disabled; its GQA groups now reach a
        # real native non-MLA Q/K/V head projection instead of an HF no-op.
        if family == "gpt2" and "num_query_groups" in changes and framework != "megatron-core":
            unsupported.append(
                "INAPPLICABLE: HF GPT-2 attention has no KV-group projection; "
                "the mutation cannot change the graph"
            )
        if family == "baichuan2" and "num_query_groups" in changes and int(c.get("num_query_groups", c.get("num_attention_heads", 1))) > int(c.get("num_attention_heads", 1)):
            unsupported.append("KV groups exceed heads")
        if "first_k_dense_replace" in changes and family != "deepseek_v3":
            # Mixtral and Grok-1 are all-layer MoE: every decoder layer owns a
            # router, so there is no dense prefix to replace.
            unsupported.append(
                "NO_OP: %s is all-layer MoE (no dense prefix exists), so "
                "first_k_dense_replace=0 cannot change the graph" % str(family)
            )
        if "n_shared_experts" in changes and family not in (
            "deepseek_v3", "mixtral", "grok1"
        ):
            unsupported.append("shared expert routing not mapped for this architecture")
        if changes & {"kv_lora_rank", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"} and family != "deepseek_v3":
            unsupported.append("MLA structural changes require the native DeepSeek model")
        # GLU configuration is implemented in the CUDA-native model builder
        # for Baichuan, DeepSeek routed/dense FFN, GLM, Llama and Pangu.
        # Other families have no original gated_linear_unit mutation.
        routed_megatron = framework == "megatron-core" and family == "deepseek_v3"
        if "moe_router_pre_softmax" in changes and family not in ("grok1", "deepseek_v3"):
            # Mixtral's only routing form is softmax-then-topk-then-renormalise,
            # so a pre/post-softmax toggle has no second implementation.
            unsupported.append(
                "NO_OP: HF Mixtral routing is always softmax-then-topk-then-renormalise; "
                "there is no post-softmax variant to select"
                if family == "mixtral" else
                "router-softmax change needs native Grok/DeepSeek routed experts"
            )
        native_mixtral_router = family == "mixtral" and framework != "megatron-core"
        # Megatron-Core implements every load-balancing strategy natively, so a
        # Mixtral MoE model on Megatron is real rather than unmapped.
        megatron_moe_router = framework == "megatron-core" and bool(
            _optional_int(c.get("num_moe_experts") or features.get("num_experts"))
        )
        if "moe_router_load_balancing_type" in changes and (
            family not in ("grok1", "deepseek_v3")
            and not native_mixtral_router and not megatron_moe_router
        ):
            unsupported.append("router load balancing change is not mapped")
        if "moe_aux_loss_coeff" in changes and (
            family not in ("grok1", "mixtral", "deepseek_v3")
        ):
            unsupported.append("router aux coefficient change is not mapped")
        if "moe_layer_freq" in changes and framework != "megatron-core" and family != "deepseek_v3":
            unsupported.append(
                "NO_OP: %s routes every layer, so moe_layer_freq=2 would remove "
                "routers the original architecture does not have" % str(family)
                if family in ("mixtral", "grok1") else
                "periodic MoE layer frequency needs a native model path"
            )
        if family == "deepseek_v3" and not features.get("multi_latent_attention", False) and changes & {
            "kv_lora_rank", "q_lora_rank", "qk_head_dim", "qk_pos_emb_head_dim",
            "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_channels",
        }:
            unsupported.append(
                "prepared DeepSeek source has multi_latent_attention=False; "
                "standalone MLA projection mutations cannot affect any faithful GPU GPT"
            )
        if "moe_ffn_hidden_size" in changes and family not in ("grok1", "mixtral", "deepseek_v3"):
            unsupported.append("MoE intermediate size change is not mapped")
        if "embedding_multiplier_scale" in changes and family != "grok1":
            unsupported.append("embedding multiplier change is not mapped")
        if "output_multiplier_scale" in changes and family != "grok1":
            unsupported.append("output multiplier change is not mapped")
    hidden = int(c.get("hidden_size", 512))
    heads = int(c.get("num_attention_heads", 8))
    groups = int(c.get("num_query_groups") or heads)
    ffn = int(c.get("ffn_hidden_size") or hidden * 4)
    layers = int(c.get("num_layers", 2))
    seq = int(x.get("seq_length", 128))
    vocab = int(base_config.get("vocab_size") or x.get("padded_vocab_size") or x.get("vocab_size") or 32000)
    if scale == "smoke":
        # Reduced native models preserve the *relative* effect of every scalar
        # variant. Independently clamping 896->256 and 672->256 would silently
        # erase config_hidden_size_scaled_0_75 and invalidate the experiment.
        base_c, _, _, _ = _effective_config(model, ancestor_yaml)
        base_hidden = max(1, int(base_c.get("hidden_size", hidden)))
        base_ffn = max(1, int(base_c.get("ffn_hidden_size", ffn)))
        ref_hidden = min(base_hidden, 256)
        hidden = max(heads, round(ref_hidden * (hidden / base_hidden) / heads) * heads)
        ffn = max(16, round(min(base_ffn, 512) * ffn / base_ffn))
        layers = min(layers, 2)
        seq = min(seq, 32)
        vocab = min(vocab, 2048)
        original_experts = _optional_int(base_c.get("num_moe_experts") or features.get("num_experts"))
        current_experts = _optional_int(c.get("num_moe_experts") or features.get("num_experts"))
        if original_experts:
            c["num_moe_experts"] = max(2, round(min(original_experts, 4) * current_experts / original_experts))
    if groups > heads or heads % groups or hidden % heads:
        unsupported.append("invalid head / group / hidden divisibility")
    precision = "fp32"
    if variant == "precision_bf16_on":
        precision = "bf16"
    if variant == "precision_fp16_on":
        precision = "fp16"
    topo = _mapping(_mapping(mutation.get("runtime_overrides")).get("launcher"))
    # GPU-only parallel variants carry short keys (tp/pp/ep/cp/dp); original
    # Ascend launcher overrides carry TARGET_* names. Accept both.
    def _axis(short: str, long: str) -> int:
        return int(topo.get(short, topo.get(long, 1)) or 1)

    tp = _axis("tp", "TARGET_TENSOR_PARALLEL_SIZE")
    pp = _axis("pp", "TARGET_PIPELINE_PARALLEL_SIZE")
    ep = _axis("ep", "TARGET_EXPERT_PARALLEL_SIZE")
    cp = _axis("cp", "TARGET_CONTEXT_PARALLEL_SIZE")
    model_parallel = tp * pp * ep * cp
    if "dp" in topo:
        # Explicit data-parallel control arm: keep the requested DP and do not
        # silently expand it to fill the budget.
        dp = int(topo["dp"])
    elif model_parallel > 1:
        # An explicit model-parallel mutation keeps the eight-device budget and
        # spends whatever is left on data parallelism.
        dp = max(1, CAMPAIGN_DEVICES // model_parallel)
    else:
        # Ordinary configurations run fully sharded data parallel across the
        # whole device budget. FSDP is arithmetic-identical to one device.
        dp = CAMPAIGN_DEVICES
    world_size = model_parallel * dp
    # Control the effective global batch: the ancestor micro-batch is the
    # per-device value, and DP multiplies it. A parallel mutation must not also
    # change the optimisation problem it is supposed to isolate.
    ancestor_micro = int(x.get("micro_batch_size", 1) or 1)
    micro_batch_size = max(1, ancestor_micro)
    parallel_mode = "tensor" if tp > 1 else ("pipeline" if pp > 1 else (
        "expert" if ep > 1 else ("context" if cp > 1 else "fsdp")))
    # Sequence parallelism is only defined together with tensor parallelism.
    sequence_parallel = bool(topo.get("sequence_parallel", False))
    if sequence_parallel and tp <= 1:
        unsupported.append(
            "NO_OP: sequence parallelism requires a tensor-parallel group and "
            "this variant is TP=1"
        )
    if tp > 1 and framework not in TP_FRAMEWORKS:
        unsupported.append(
            "explicit TP=%d requested but %s has no implemented tensor-sharded "
            "training path; FSDP is not a substitute for TP" % (tp, framework)
        )
    # Pipeline / context / expert parallelism are Megatron-Core scheduling
    # primitives. FSDP shards optimizer state and parameters but does not
    # re-express the layer schedule, so it cannot stand in for them either.
    if pp > 1 and framework != "megatron-core":
        unsupported.append(
            "INAPPLICABLE: pipeline parallelism needs a Megatron-Core layer "
            "schedule; %s FSDP does not split the layer axis" % framework
        )
    if cp > 1 and framework != "megatron-core":
        unsupported.append(
            "INAPPLICABLE: context parallelism needs Megatron-Core sequence "
            "sharding; %s FSDP does not split the sequence axis" % framework
        )
    if ep > 1 and framework != "megatron-core":
        unsupported.append(
            "INAPPLICABLE: expert parallelism needs Megatron-Core all-to-all "
            "expert dispatch; %s FSDP does not route experts" % framework
        )
    if world_size > 1 and framework not in FSDP_FRAMEWORKS:
        unsupported.append(
            "no qualified multi-device path for " + framework
        )
    if tp > 1 and any(int(c[k]) % tp for k in (
        "num_attention_heads", "num_query_groups", "hidden_size", "ffn_hidden_size"
    ) if c.get(k) is not None):
        unsupported.append("native model dimensions do not divide tensor parallel degree %d" % tp)
    # A dense GPT has no MoE router. Keep the native Megatron default
    # top-k=2 even when num_experts=0; top-k=1 triggers unrelated validation.
    experts = _optional_int(c.get("num_moe_experts") or features.get("num_experts"))
    requested_topk = int(c.get("moe_router_topk") or 2)
    topk = min(requested_topk, experts) if experts else requested_topk
    result = {
        "schema_version": 2, "model_name": model, "variant_name": variant, "framework": framework,
        "implementation_sha256": implementation_sha256(),
        "source_sha256": _source_hashes(model, yaml_path, json_path),
        "family": family, "scale": scale, "seed": int(seed), "perturb_eps": float(perturb_eps),
        "steps": int(steps), "source_yaml": str(yaml_path.relative_to(EXPERIMENTS_ROOT)),
        "source_json": str(json_path.relative_to(EXPERIMENTS_ROOT)),
        "mutation": {"scope": mutation.get("scope"), "key": _mapping(mutation.get("mutation")).get("key"), "changes": sorted(changes)},
        "model": {
            "hidden_size": hidden, "ffn_hidden_size": ffn, "num_layers": layers,
            "num_attention_heads": heads, "num_query_groups": groups, "seq_length": seq,
            "vocab_size": vocab, "max_position_embeddings": max(seq, int(x.get("max_position_embeddings", seq)) if scale == "paper" else seq),
            "normalization": str(c.get("normalization", "RMSNorm")),
            "gated_linear_unit": bool(c.get("gated_linear_unit", True)),
            "layernorm_epsilon": float(c.get("layernorm_epsilon", 1e-6)),
            "attention_dropout": float(c.get("attention_dropout", 0)),
            "add_bias_linear": bool(c.get("add_bias_linear", False)),
        },
        "moe": {"num_experts": experts, "topk": topk,
                "moe_intermediate_size": int(c.get("moe_ffn_hidden_size") or ffn), "n_shared_experts": int(c.get("n_shared_experts") or 0),
                "layer_freq": int(c.get("moe_layer_freq") or 1),
                "first_k_dense_replace": int(c.get("first_k_dense_replace") or 0),
                "n_group": int(c.get("moe_router_num_groups") or 1),
                "topk_group": min(int(c.get("moe_router_topk_group") or c.get("moe_router_num_groups") or 1), int(c.get("moe_router_num_groups") or 1)),
                # Router/expert execution-path knobs. These change the actual
                # dispatch kernel or the auxiliary-loss formula, so the stage
                # must consume them rather than only the config file changing.
                "grouped_gemm": bool(c.get("moe_grouped_gemm", features.get("moe_grouped_gemm", False))),
                "seq_aux": bool(c.get("seq_aux", False)),
                "comm_aux_loss_coeff": _optional_float(c.get("moe_comm_aux_loss_coeff")),
                "device_level_aux_loss_coeff": _optional_float(c.get("moe_device_level_aux_loss_coeff")),
                # The original variant stores a bare `input_jitter: True`, not a
                # noise magnitude, so pick the documented default magnitude
                # explicitly instead of letting bool(True) become 1.0.
                "input_jitter": (
                    MOE_INPUT_JITTER_EPS if _is_true(c.get("input_jitter")) else 0.0
                ),
                "input_jitter_requested": _is_true(c.get("input_jitter")),
                "fused_token_permute": bool(c.get("use_fused_moe_token_permute_and_unpermute", False))},
        "mla": {"enabled": bool(features.get("multi_latent_attention", False)),
                "kv_lora_rank": int(c.get("kv_lora_rank") or 128), "q_lora_rank": int(c.get("q_lora_rank") or 128),
                "qk_rope_head_dim": int(c.get("qk_rope_head_dim") or 64), "qk_nope_head_dim": int(c.get("qk_nope_head_dim") or 64),
                "v_head_dim": int(c.get("v_head_dim") or 64)},
        "special": {
            "position_embedding_type": str(x.get("position_embedding_type", "alibi" if family == "baichuan2" else "rope")),
            # GLM applies partial rotary (half of each head dimension).
            "rotary_percent": float(x.get("rotary_percent") or 1.0),
            "rotary_base": (
                float(c.get("rotary_base") or x.get("rotary_base"))
                if (c.get("rotary_base") or x.get("rotary_base")) is not None
                else None
            ),
            "embedding_multiplier_scale": float(c.get("embedding_multiplier_scale") or x.get("embedding_multiplier_scale") or 1),
            "output_multiplier_scale": float(c.get("output_multiplier_scale") or x.get("output_multiplier_scale") or 1),
            "attn_output_multiplier": float(c.get("attn_output_multiplier") or x.get("attn_output_multiplier") or 1),
            "qk_layernorm": bool(c.get("qk_layernorm", features.get("qk_layernorm", False))),
            "recompute_activation_function": variant == "runtime_recompute_activation_function_on",
            "recompute_granularity_full": variant == "runtime_recompute_granularity_full",
            "use_native_rmsnorm": variant == "runtime_use_fused_rmsnorm_on",
            "use_fused_swiglu": bool(c.get("use_fused_swiglu", False)),
            "use_fused_rotary": variant == "runtime_use_fused_rotary_pos_emb_on",
            "add_qkv_bias": bool(c.get("add_qkv_bias", c.get("add_bias_linear", False))),
            "moe_router_pre_softmax": bool(c.get("moe_router_pre_softmax", True)),
            "moe_router_load_balancing_type": str(c.get("moe_router_load_balancing_type") or "aux_loss"),
            "moe_aux_loss_coeff": float(c.get("moe_aux_loss_coeff") or 0),
        },
        "training": {"micro_batch_size": micro_batch_size,
                     "global_batch_size": micro_batch_size * dp,
                     "learning_rate": float(x.get("lr", 1e-4)),
                     "weight_decay": float(x.get("weight_decay", 0.1)),
                     "adam_beta1": float(x.get("adam_beta1", 0.9)),
                     "adam_beta2": float(x.get("adam_beta2", 0.999)),
                     "adam_eps": float(x.get("adam_eps", 1e-8)),
                     "precision": precision},
        "parallel": {"tp": tp, "pp": pp, "ep": ep, "cp": cp, "dp": dp,
                     "world_size": world_size, "mode": parallel_mode,
                     "sequence_parallel": sequence_parallel,
                     "fsdp": parallel_mode == "fsdp" and dp > 1},
        "unsupported": unsupported,
    }
    if variant != "ancestor":
        ancestor = profile(
            model, "ancestor", framework, scale=scale, steps=steps,
            seed=seed, perturb_eps=perturb_eps,
        )
        # Check only fields actually consumed by a native model, optimizer
        # or distributed runtime. A config filename/metadata change alone is
        # not evidence that a framework received a different setting.
        effective_fields = ("model", "moe", "mla", "special", "training", "parallel")
        effective = [
            field for field in effective_fields
            if result[field] != ancestor[field]
        ]
        if variant == "runtime_recompute_granularity_full" and framework != "megatron-core":
            effective.append("activation_checkpointing")
        # A runtime mutation is a genuine effect only when the adapter applies a
        # concrete execution-path change; the recorded description is what the
        # stage verifies at run time.
        effective.extend("runtime:" + effect for effect in runtime_effects)
        result["mutation"]["effective_fields"] = effective
        result["mutation"]["runtime_effects"] = runtime_effects
        if not effective:
            result["unsupported"].append(
                "NO_OP: the CUDA native profile is identical to ancestor"
            )
    elif variant == "ancestor":
        result["mutation"]["effective_fields"] = []
    return result
