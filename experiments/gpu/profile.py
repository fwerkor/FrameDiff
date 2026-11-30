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
MEGATRON_FAMILIES = {"qwen2", "qwen3", "llama", "mixtral", "gpt2", "deepseek_v3"}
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
}
OPTIMIZER_KEYS = {"lr", "weight_decay"}
PRECISION_KEYS = {"bf16", "fp16", "params_dtype", "accumulate_allreduce_grads_in_fp32"}
SPECIAL_VARIANTS = {
    "parallel_tp1", "parallel_tp2", "parallel_tp4",
    "parallel_data_parallel_2", "parallel_pipeline_parallel_2",
    "parallel_context_parallel_2", "parallel_expert_parallel_2",
}
# The initial GPU pipeline supports these runtime operations as actual effects.
RUNTIME_SUPPORTED = {
    "runtime_flash_attn_on",   # torch SDPA flash kernel preference; checked at runtime
    "runtime_recompute_granularity_full",  # HF gradient checkpointing
    "runtime_recompute_activation_function_on",  # selective FFN activation rematerialization
    "runtime_use_fused_rmsnorm_on",  # CUDA ATen fused rms_norm vs HF decomposed normalization
    "runtime_use_fused_rotary_pos_emb_on",  # true Triton fused rotary for HF RoPE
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
    root = VARIANT_ROOT / model
    if not root.is_dir():
        raise ValueError("unknown model: " + model)
    dirs = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "mutating.json").is_file())
    return (["ancestor"] if "ancestor" in dirs else []) + [p for p in dirs if p != "ancestor"]

def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _optional_int(value: Any) -> int:
    return 0 if value is None or str(value).lower() in ("none", "null", "") else int(value)

@lru_cache(maxsize=1024)
def _source_config(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("invalid YAML: " + str(path))
    return raw

@lru_cache(maxsize=1024)
def _parse_mutation(model: str, variant: str) -> tuple[dict, dict, Path, Path]:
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

def _experimental_tp(launcher: dict) -> int:
    """The eight-GPU experiment uses TP=8 unless parallelism is mutated."""
    if "TARGET_TENSOR_PARALLEL_SIZE" in launcher:
        return int(launcher["TARGET_TENSOR_PARALLEL_SIZE"])
    if any(key in launcher for key in (
        "TARGET_PIPELINE_PARALLEL_SIZE", "TARGET_EXPERT_PARALLEL_SIZE",
        "TARGET_CONTEXT_PARALLEL_SIZE",
    )):
        return 1
    return 8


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
    if model in GPU_LIMITATIONS:
        unsupported.append(GPU_LIMITATIONS[model])
    if framework == "megatron-core" and family not in MEGATRON_FAMILIES:
        unsupported.append("Megatron native GPT path not qualified for family " + str(family))
    if variant != "ancestor":
        scope = str(mutation.get("scope", ""))
        name = str(mutation.get("variant_name", variant))
        if changes - (CONFIG_KEYS | OPTIMIZER_KEYS | PRECISION_KEYS):
            unsupported.append("unmapped config fields: " + ", ".join(sorted(changes - (CONFIG_KEYS | OPTIMIZER_KEYS | PRECISION_KEYS))))
        if scope == "launcher":
            if variant not in SPECIAL_VARIANTS:
                unsupported.append("unmapped launcher mutation: " + variant)
            elif variant in ("parallel_tp2", "parallel_tp4", "parallel_pipeline_parallel_2", "parallel_expert_parallel_2", "parallel_context_parallel_2") and framework != "megatron-core":
                unsupported.append("true model parallelism requires Megatron-Core")
        elif scope in ("runtime_args", "env", "runtime_control"):
            if variant not in (RUNTIME_SUPPORTED | {"precision_bf16_on", "precision_fp16_on"}):
                unsupported.append("unsupported CUDA runtime mutation: " + variant)
        elif scope in ("config", "optimizer_env"):
            if not changes and not _mapping(_mapping(mutation.get("runtime_overrides")).get("optimizer_env")):
                unsupported.append("configuration mutation has no translated GPU effect: " + variant)
        elif not changes:
            unsupported.append("mutation scope has no translated GPU effect: " + scope)
        if variant == "runtime_flash_attn_on":
            unsupported.append("flash-attention execution path not validated across these four bindings")
        # Megatron uses its own TransformerConfig full-layer uniform
        # activation checkpointing and selective activation rematerialization.
        # Both have explicit native runtime implementations in stage.py.
        if variant == "runtime_use_fused_rotary_pos_emb_on" and (
            framework == "megatron-core"
            or family not in ("qwen2", "qwen3", "llama", "mixtral", "grok1", "deepseek_v3")
        ):
            unsupported.append(
                 "Triton fused standard RoPE only qualified for native "
                "Llama/Qwen/Mixtral/Grok, not ALiBi/learned-absolute/GLM/MLA/Megatron"
            )
        if variant in ("mlp_swiglu_fusion_on", "mlp_swiglu_fusion_off"):
            if variant == "mlp_swiglu_fusion_off":
                unsupported.append("NO_OP: fused SwiGLU disabled already in baseline CUDA graph")
            elif framework == "megatron-core":
                unsupported.append("Megatron fused SwiGLU has no qualified local Triton kernel/spec")
            elif family not in ("baichuan2", "glm", "llama", "qwen2", "qwen3", "deepseek_v3"):
                unsupported.append("native SwiGLU fuse not mapped for this GLU/expert implementation")
        if variant == "runtime_use_fused_rmsnorm_on" and (
            framework == "megatron-core" or family == "gpt2"
        ):
            unsupported.append(
                "no native ATen RMSNorm toggle: Megatron has its own norm spec / GPT2 is LayerNorm"
            )
        if "num_moe_experts" in changes and family not in ("mixtral", "deepseek_v3", "grok1"):
            unsupported.append("MoE changes are not mapped for this architecture")
        if variant == "parallel_context_parallel_2":
            if framework != "megatron-core":
                unsupported.append("context parallelism requires Megatron-Core")
            elif family not in MEGATRON_FAMILIES:
                unsupported.append("native Megatron GPT path not qualified for this family")
        if variant == "parallel_expert_parallel_2" and not _optional_int(c.get("num_moe_experts") or features.get("num_experts")):
            unsupported.append("expert parallelism requires a native MoE model")
        if "qk_layernorm" in changes and family == "gpt2" and framework != "megatron-core":
            unsupported.append("Q/K per-head RMSNorm is not mapped for fused GPT2 projections")
        if "normalization" in changes and family == "gpt2":
            unsupported.append("Pangu already uses LayerNorm: no numerical/structural change")
        # Original DeepSeek has MLA disabled; its GQA groups now reach a
        # real native non-MLA Q/K/V head projection instead of an HF no-op.
        if family == "gpt2" and "num_query_groups" in changes and framework != "megatron-core":
            unsupported.append(
                "HF GPT2 attention has no GQA/KV-group projection: mutation is a native no-op"
            )
        if family == "baichuan2" and "num_query_groups" in changes and int(c.get("num_query_groups", c.get("num_attention_heads", 1))) > int(c.get("num_attention_heads", 1)):
            unsupported.append("KV groups exceed heads")
        if "first_k_dense_replace" in changes and family != "deepseek_v3":
            unsupported.append("first_k_dense_replace is not implemented for this model")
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
            unsupported.append("router-softmax change needs native Grok/DeepSeek routed experts")
        native_mixtral_router = family == "mixtral" and framework != "megatron-core"
        if "moe_router_load_balancing_type" in changes and (
            family not in ("grok1", "deepseek_v3") and not native_mixtral_router
        ):
            unsupported.append("router load balancing change is not mapped")
        if "moe_aux_loss_coeff" in changes and (
            family not in ("grok1", "mixtral", "deepseek_v3")
        ):
            unsupported.append("router aux coefficient change is not mapped")
        if "moe_layer_freq" in changes and framework != "megatron-core" and family != "deepseek_v3":
            unsupported.append("periodic MoE layer frequency needs a native model path")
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
    tp = _experimental_tp(topo)
    pp = int(topo.get("TARGET_PIPELINE_PARALLEL_SIZE", 1))
    ep = int(topo.get("TARGET_EXPERT_PARALLEL_SIZE", 1))
    cp = int(topo.get("TARGET_CONTEXT_PARALLEL_SIZE", 1))
    dp = 2 if variant == "parallel_data_parallel_2" else 1
    world_size = tp * pp * cp * ep * dp
    if tp > 1 and framework != "megatron-core":
        unsupported.append(
            "Ascend parity requires actual TP=%d; %s has no implemented "
            "tensor-sharded training path (DDP is not TP)" % (tp, framework)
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
                "topk_group": min(int(c.get("moe_router_topk_group") or c.get("moe_router_num_groups") or 1), int(c.get("moe_router_num_groups") or 1))},
        "mla": {"enabled": bool(features.get("multi_latent_attention", False)),
                "kv_lora_rank": int(c.get("kv_lora_rank") or 128), "q_lora_rank": int(c.get("q_lora_rank") or 128),
                "qk_rope_head_dim": int(c.get("qk_rope_head_dim") or 64), "qk_nope_head_dim": int(c.get("qk_nope_head_dim") or 64),
                "v_head_dim": int(c.get("v_head_dim") or 64)},
        "special": {
            "position_embedding_type": str(x.get("position_embedding_type", "alibi" if family == "baichuan2" else "rope")),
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
        "training": {"micro_batch_size": int(x.get("micro_batch_size", 1)), "learning_rate": float(x.get("lr", 1e-4)),
                     "weight_decay": float(x.get("weight_decay", 0.1)),
                     "adam_beta1": float(x.get("adam_beta1", 0.9)),
                     "adam_beta2": float(x.get("adam_beta2", 0.999)),
                     "adam_eps": float(x.get("adam_eps", 1e-8)),
                     "precision": precision},
        "parallel": {"tp": tp, "pp": pp, "ep": ep, "cp": cp, "dp": dp, "world_size": world_size},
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
        result["mutation"]["effective_fields"] = effective
        if not effective:
            result["unsupported"].append(
                "NO_OP: the CUDA native profile is identical to ancestor"
            )
    elif variant == "ancestor":
        result["mutation"]["effective_fields"] = []
    return result
