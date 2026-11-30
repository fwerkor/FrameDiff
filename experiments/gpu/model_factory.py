"""Native architecture bindings for the four CUDA training stacks.

PyTorch, DeepSpeed and Accelerate deliberately use the exact same HF model
module for within-architecture comparisons; Megatron uses its native GPTModel.
No pretrained checkpoints or remote model code are downloaded.
"""
from __future__ import annotations



def _configure_projection_bias(model, p):
    """Materialize FrameDiff's QKV and linear-bias switches in native modules.

    Several Transformers versions hardcode bias=True/False and ignore the
    corresponding model configuration property. Modify the actual Linear
    modules before the optimizer is created; otherwise these RQ3 mutations
    would misleadingly run the exact same computational graph.
    """
    import torch
    import torch.nn as nn

    family = p["family"]
    qkv_bias = bool(p["special"]["add_qkv_bias"])
    linear_bias = bool(p["model"]["add_bias_linear"])
    backbone = getattr(model, "model", None)
    if backbone is None:
        backbone = getattr(model, "transformer", None)
    if backbone is None:
        raise RuntimeError("model has no accessible transformer backbone")
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(backbone, "h", None)
    if layers is None:
        raise RuntimeError("model has no accessible decoder blocks")
    qkv_names = {"q_proj", "k_proj", "v_proj", "q_a_proj", "kv_a_proj_with_mqa", "W_pack", "query", "key", "value"}

    for layer in layers:
        for prefix, module in list(layer.named_modules()):
            if not prefix:
                continue
            leaf = prefix.rsplit(".", 1)[-1]
            if not isinstance(module, nn.Linear):
                continue
            # DeepSeek low-rank intermediate projections and gate modules are
            # not QKV input projections; keep their own architecture semantics.
            requested_bias = qkv_bias if leaf in qkv_names else linear_bias
            actual_bias = module.bias is not None
            if requested_bias == actual_bias:
                continue
            parent_path, sep, attr = prefix.rpartition(".")
            parent = layer.get_submodule(parent_path) if sep else layer
            new = nn.Linear(module.in_features, module.out_features, bias=requested_bias)
            with torch.no_grad():
                new.weight.copy_(module.weight)
                if requested_bias:
                    nn.init.zeros_(new.bias)
            setattr(parent, attr, new)
        if family == "gpt2":
            # Transformers' GPT-2 Conv1D has a compulsory bias term.
            # A bias-less adapter is required to implement the off mutation.
            for name, sub in list(layer.named_modules()):
                if not name or sub.__class__.__name__ != "Conv1D":
                    continue
                leaf = name.rsplit(".", 1)[-1]
                requested = qkv_bias if leaf == "c_attn" else linear_bias
                if requested:
                    continue
                parent_path, sep, attr = name.rpartition(".")
                parent = layer.get_submodule(parent_path) if sep else layer
                class BiaslessConv1D(nn.Module):
                    def __init__(self, original):
                        super().__init__()
                        self.weight = nn.Parameter(original.weight.detach().clone())
                    def forward(self, x):
                        return torch.matmul(x, self.weight)
                setattr(parent, attr, BiaslessConv1D(sub))
    return model


def _configure_normalization(model, p):
    """Apply RMSNorm -> LayerNorm changes to the *actual* transformer blocks.

    Transformers config constructors do not generally expose a normalization
    family selector; changing the YAML alone therefore has no CUDA effect.
    Preserve the source norm's scale and implement genuine affine LayerNorm.
    """
    import torch
    import torch.nn as nn

    kind = p["model"]["normalization"].lower()
    if kind != "layernorm" or p["family"] == "gpt2":
        return model
    eps = p["model"]["layernorm_epsilon"]
    backbone = getattr(model, "model", None)
    if backbone is None:
        raise RuntimeError("native transformer backbone missing")
    changed = 0
    for name, module in list(backbone.named_modules()):
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        # These are the TransformerConfig normalization points. Q/K
        # normalization, if enabled, is separately controlled by qk_layernorm.
        if leaf not in ("input_layernorm", "post_attention_layernorm", "norm"):
            continue
        if isinstance(module, nn.LayerNorm):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 1:
            raise RuntimeError("unrecognized norm module: " + name)
        replacement = nn.LayerNorm(weight.numel(), eps=eps,
                                   elementwise_affine=True, device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(weight)
            replacement.bias.zero_()
        parent_name, _, attr = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        setattr(parent, attr, replacement)
        changed += 1
    if changed != 2 * p["model"]["num_layers"] + 1:
        raise RuntimeError(
            "normalization mutation did not reach every transformer layer: "
            f"{changed} vs {2 * p['model']['num_layers'] + 1}"
        )
    return model


def _configure_qk_layernorm(model, p):
    """Enable Q/K per-head RMS normalization immediately after projections.

    For ordinary HF attention each Q/K projection output is reshaped to
    [batch,seq,heads,head_dim]; normalizing its last axis before RoPE
    matches native Q/K RMSNorm semantics. Qwen3 already has native Q/K
    modules; use them instead of stacking duplicate normalization.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    enabled = bool(p["special"]["qk_layernorm"])
    backbone = getattr(model, "model", None)
    if backbone is None:
        raise RuntimeError("transformer backbone missing")
    count = 0

    class PerHeadRMSLinear(nn.Module):
        def __init__(self, original, head_count, eps):
            super().__init__()
            self.proj = original
            self.head_count = head_count
            self.eps = eps
            if original.out_features % head_count:
                raise ValueError("head normalization output not divisible by head count")
            self.head_dim = original.out_features // head_count

        def forward(self, hidden):
            values = self.proj(hidden)
            shaped = values.reshape(*values.shape[:-1], self.head_count, self.head_dim)
            norms = shaped.float().pow(2).mean(-1, keepdim=True)
            normalized = shaped * torch.rsqrt(norms + self.eps).to(shaped.dtype)
            return normalized.reshape_as(values)

    for layer in backbone.layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise RuntimeError("expected HF Q/K attention module")
        native_q = getattr(attention, "q_norm", None)
        native_k = getattr(attention, "k_norm", None)
        if native_q is not None and native_k is not None:
            # Qwen3's native Q/K RMSNorm modules are faithful. Baseline
            # must not acquire an extra implementation-specific change.
            if not enabled:
                attention.q_norm = nn.Identity()
                attention.k_norm = nn.Identity()
            count += 1
            continue
        if not enabled:
            count += 1
            continue
        for proj_name, heads in (
            ("q_proj", p["model"]["num_attention_heads"]),
            ("k_proj", p["model"]["num_query_groups"]),
        ):
            projection = getattr(attention, proj_name, None)
            if not isinstance(projection, nn.Linear):
                raise RuntimeError(
                    "Q/K normalization requires a native Linear " + proj_name
                    + " in " + p["model_name"]
                )
            setattr(attention, proj_name,
                    PerHeadRMSLinear(projection, heads, p["model"]["layernorm_epsilon"]))
        count += 1
    if count != p["model"]["num_layers"]:
        raise RuntimeError("Q/K normalization did not cover all native attention layers")
    return model


def _configure_gated_mlp(model, p):
    """Implement the actual GLU topology rather than just mutating a config.

    In the ungated case the gate projection is REMOVED, changing the
    parameter graph, compute and memory as in Megatron gated_linear_unit=False.
    The resulting FFN is activation(up(x)) -> down(x). This is distinct from
    merely multiplying a gate by the constant 1 inside an otherwise
    unchanged model.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if p["model"]["gated_linear_unit"]:
        return model

    class UngatedMLP(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.up_proj = original.up_proj
            self.down_proj = original.down_proj
            self.act_fn = (getattr(original, "act_fn", None)
                           or getattr(original, "activation_fn", None)
                           or nn.SiLU())
        def forward(self, hidden):
            return self.down_proj(self.act_fn(self.up_proj(hidden)))

    class UngatedGLM(nn.Module):
        def __init__(self, original):
            super().__init__()
            packed = original.gate_up_proj
            ffn = packed.out_features // 2
            if packed.out_features != ffn * 2:
                raise RuntimeError("GLM fused projection lacks 2 equally sized halves")
            # The source GLU uses gate(x) * up(x). The ungated FFN keeps
            # the up half, not a different randomly initialized projection.
            self.up_proj = nn.Linear(
                packed.in_features, ffn, bias=packed.bias is not None,
                device=packed.weight.device, dtype=packed.weight.dtype
            )
            with torch.no_grad():
                self.up_proj.weight.copy_(packed.weight[ffn:])
                if packed.bias is not None:
                    self.up_proj.bias.copy_(packed.bias[ffn:])
            self.down_proj = original.down_proj
            self.act_fn = original.activation_fn
        def forward(self, hidden):
            return self.down_proj(self.act_fn(self.up_proj(hidden)))

    class UngatedPackedExperts(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.num_experts = original.num_experts
            self.hidden_dim = original.hidden_dim
            self.intermediate_dim = original.intermediate_dim
            self.act_fn = original.act_fn
            # DeepSeek's expert gate/up weights are one packed tensor.
            # Preserve the upper/output half and discard gate entirely.
            self.up_proj = nn.Parameter(
                original.gate_up_proj[:, self.intermediate_dim:].detach().clone()
            )
            self.down_proj = original.down_proj
        def forward(self, hidden_states, top_k_index, top_k_weights):
            output = torch.zeros_like(hidden_states)
            with torch.no_grad():
                mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
                hit = (mask.sum(dim=(-1, -2)) > 0).nonzero()
            for expert_idx in hit:
                eid = int(expert_idx[0])
                slot, token = torch.where(mask[eid])
                x = hidden_states[token]
                h = self.act_fn(F.linear(x, self.up_proj[eid]))
                h = F.linear(h, self.down_proj[eid])
                h = h * top_k_weights[token, slot, None]
                output.index_add_(0, token, h.to(output.dtype))
            return output

    backbone = getattr(model, "model", None)
    if backbone is None:
        raise RuntimeError("gated linear unit toggle requires a transformer backbone")
    count = 0
    for layer in backbone.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise RuntimeError("ungated MLP toggle cannot locate layer MLP")
        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            layer.mlp = UngatedMLP(mlp)
            count += 1
        elif hasattr(mlp, "gate_up_proj"):
            layer.mlp = UngatedGLM(mlp)
            count += 1
        elif p["family"] == "deepseek_v3":
            if not hasattr(mlp, "experts"):
                raise RuntimeError("unexpected DeepSeek-V3 MoE expert layout")
            if isinstance(mlp.experts, nn.ModuleList):
                mlp.experts = nn.ModuleList(
                    UngatedMLP(expert) for expert in mlp.experts
                )
            else:
                mlp.experts = UngatedPackedExperts(mlp.experts)
            if getattr(mlp, "shared_experts", None) is not None:
                mlp.shared_experts = UngatedMLP(mlp.shared_experts)
            count += 1
        else:
            raise RuntimeError("no faithful ungated FFN mapping for " + p["model_name"])
    if count != p["model"]["num_layers"]:
        raise RuntimeError("ungated FFN toggle did not cover all layers")
    return model


def _configure_gated_gpt2(model, p):
    """Pangu's source requests GLU=True relative to its default GELU FFN."""
    import torch.nn as nn
    if not p["model"]["gated_linear_unit"]:
        return model

    class GatedGPT2MLP(nn.Module):
        def __init__(self, original, hidden, ffn):
            super().__init__()
            self.gate_proj = original.c_fc
            self.value_proj = nn.Linear(hidden, ffn, bias=False)
            self.down_proj = original.c_proj
            self.act = original.act
            self.dropout = original.dropout
        def forward(self, hidden):
            return self.dropout(self.down_proj(
                self.act(self.gate_proj(hidden)) * self.value_proj(hidden)
            ))

    backbone = model.transformer
    for layer in backbone.h:
        mlp = layer.mlp
        layer.mlp = GatedGPT2MLP(
            mlp, p["model"]["hidden_size"], p["model"]["ffn_hidden_size"]
        )
    return model


def _configure_activation_recompute(model, p):
    """Checkpoint the actual nonlinearity in each FFN, not the whole layer.

    This maps original recompute_activation_function=True to PyTorch's
    selective activation rematerialization. The wrapper recomputes the same
    activation during backward without changing its forward function.
    It is deliberately distinct from full-layer checkpointing.
    """
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint

    if not p["special"]["recompute_activation_function"]:
        return model

    class CheckpointActivation(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.activation = original
        def forward(self, x):
            if not self.training:
                return self.activation(x)
            return checkpoint(self.activation, x, use_reentrant=False)

    count = 0
    # MLP act_fn/activation_fn/act cover SwiGLU, GELU MLPs and routed experts.
    for name, module in list(model.named_modules()):
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("act_fn", "activation_fn", "act"):
            continue
        if not isinstance(module, nn.Module):
            continue
        parent_path, sep, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if sep else model
        setattr(parent, attr, CheckpointActivation(module))
        count += 1
    if count < p["model"]["num_layers"]:
        raise RuntimeError(
            "selective recomputation missed activation modules: "
            + str(count) + " vs " + str(p["model"]["num_layers"])
        )
    return model


def _configure_native_rmsnorm(model, p):
    """Switch from HF's unfused RMS expression to native aten::rms_norm.

    Torch RMSNorm dispatches a dedicated ATen operator on CUDA, as opposed
    to the Transformers implementations built from separate reduction,
    rsqrt, multiplication and cast operators. Replacing actual modules
    exercises a fused native normalization path, with original affine
    weights and eps preserved. It is intentionally NOT advertised for
    Megatron-Core, which has a separate backend/spec.
    """
    import torch
    import torch.nn as nn

    if not p["special"]["use_native_rmsnorm"]:
        return model
    replaced = 0
    for name, module in list(model.named_modules()):
        if not name:
            continue
        cls = type(module).__name__
        if not cls.endswith("RMSNorm") or cls == "RMSNorm":
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 1:
            raise RuntimeError("cannot fuse unknown RMSNorm module: " + name)
        norm = nn.RMSNorm(
            int(weight.numel()),
            eps=float(p["model"]["layernorm_epsilon"]),
            device=weight.device, dtype=weight.dtype,
        )
        with torch.no_grad():
            norm.weight.copy_(weight)
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, norm)
        replaced += 1
    if replaced == 0:
        raise RuntimeError(
            "use_native_rmsnorm requested but actual model has no RMSNorm modules"
        )
    return model


def _configure_fused_swiglu(model, p):
    """Replace actual FFN SwiGLU activation+product with CUDA Triton fusion.

    The source variant's gate/up/down GEMMs remain identical; unlike a config
    flag, the original two elementwise kernels become one fused CUDA launch.
    GLM has a packed gate_up projection and needs a separate adapter.
    """
    import torch.nn as nn
    from .fused_swiglu import swiglu
    if not p["special"]["use_fused_swiglu"]:
        return model

    class FusedMLP(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.gate_proj = original.gate_proj
            self.up_proj = original.up_proj
            self.down_proj = original.down_proj
        def forward(self, hidden):
            return self.down_proj(swiglu(
                self.gate_proj(hidden), self.up_proj(hidden)
            ))

    class PackedFusedMLP(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.gate_up_proj = original.gate_up_proj
            self.down_proj = original.down_proj
        def forward(self, hidden):
            gate, up = self.gate_up_proj(hidden).chunk(2, dim=-1)
            return self.down_proj(swiglu(gate, up))

    count = 0
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise RuntimeError("fused SwiGLU mutation requires native MLP")
        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            layer.mlp = FusedMLP(mlp)
        elif hasattr(mlp, "gate_up_proj"):
            layer.mlp = PackedFusedMLP(mlp)
        else:
            raise RuntimeError("fused SwiGLU has no native adapter for " + p["model_name"])
        count += 1
    if count != p["model"]["num_layers"]:
        raise RuntimeError("fused SwiGLU failed to reach all decoder blocks")
    return model


def _configure_fused_rotary(model, p):
    """Patch each actual HF attention forward to call a fused CUDA RoPE op.

    Transformers imports apply_rotary_pos_emb as a module-level function,
    rather than receiving it as a config-controlled layer. Use a scoped
    replacement during the native attention forward to keep state_dict
    keys identical to ancestor and restore the implementation on errors.
    FrameDiff executes each model in its own GPU worker process; the lock
    prevents overlapping mutated attention dispatch within that worker.
    """
    if not p["special"]["use_fused_rotary"]:
        return model
    if p["family"] == "grok1":
        # Custom Grok has a native split-half RoPE whose trig tables match
        # fused_rope_tensor. Toggle its actual CUDA attention kernel.
        for layer in model.model.layers:
            layer.self_attn.use_fused_rotary = True
        return model
    from .fused_rope import apply_fused_rope

    # One lock per code-bearing module, shared across all adapted modules.
    # HF kernels are referenced by a module global, so simply setting
    # model.config.use_fused_rotary would be a silent no-op.
    from . import fused_rope
    lock = fused_rope._GLOBAL_PATCH_LOCK
    count = 0
    for layer in model.model.layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise RuntimeError("fused RoPE requires an actual native attention module")
        bound = attention.forward
        implementation = bound.__func__
        # Transformers 4.x adds deprecate_kwarg wrappers, whose *outer*
        # function globals don't contain apply_rotary_pos_emb even though
        # the delegated native attention forward does. Follow __wrapped__
        # without changing original native callable identity.
        while "apply_rotary_pos_emb" not in implementation.__globals__:
            next_fn = getattr(implementation, "__wrapped__", None)
            if next_fn is None:
                raise RuntimeError(
                    "native " + type(attention).__name__
                    + " does not dispatch standard RoPE"
                )
            implementation = next_fn
        namespace = implementation.__globals__
        def _with_fused_rotary(*args, _original=bound, _namespace=namespace, **kwargs):
            with lock:
                prior = _namespace["apply_rotary_pos_emb"]
                _namespace["apply_rotary_pos_emb"] = apply_fused_rope
                try:
                    return _original(*args, **kwargs)
                finally:
                    _namespace["apply_rotary_pos_emb"] = prior
        attention.forward = _with_fused_rotary
        count += 1
    if count != p["model"]["num_layers"]:
        raise RuntimeError("fused RoPE did not reach every transformer block")
    return model


def _configure_mixtral_shared_experts(model, p):
    """Add the original n_shared_experts MoE structural mutation to Mixtral.

    Shared experts are dense SwiGLU applied to every token in addition to
    sparse routed experts. The native router and its losses are preserved.
    This mutation creates new parameters; no exact full ancestor-state
    alignment can be claimed, but existing routed weights keep their names.
    """
    if p["family"] != "mixtral" or not p["moe"]["n_shared_experts"]:
        return model
    import torch.nn as nn
    import torch.nn.functional as F

    count = int(p["moe"]["n_shared_experts"])
    intermediate = int(p["moe"]["moe_intermediate_size"]) * count
    hidden = int(p["model"]["hidden_size"])

    class SharedSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
            self.up_proj = nn.Linear(hidden, intermediate, bias=False)
            self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    n = 0
    for layer in model.model.layers:
        # Transformers 4.x names this native module block_sparse_moe;
        # Transformers 5.x moved it to mlp. Both retain its routed experts.
        moemlp = getattr(layer, "mlp", None)
        if moemlp is None:
            moemlp = getattr(layer, "block_sparse_moe", None)
        if moemlp is None:
            raise RuntimeError("Mixtral has no native routed expert block")
        # Don't reparent the original MoE, or else its state_dict paths
        # would change and baseline-vs-mutant alignment would worsen.
        moemlp.shared_experts = SharedSwiGLU()
        original = moemlp.forward
        shared = moemlp.shared_experts
        def _with_shared(*args, _original=original, _shared=shared, **kwargs):
            result = _original(*args, **kwargs)
            addition = _shared(args[0])
            if isinstance(result, tuple):
                return (result[0] + addition, *result[1:])
            return result + addition
        moemlp.forward = _with_shared
        n += 1
    if n != p["model"]["num_layers"]:
        raise RuntimeError("failed to add shared experts to every Mixtral layer")
    return model


def _finish(model, p):
    # Distinct custom Baichuan/Grok architecture bindings already control
    # QKV and general biases, normalization and Q/K RMSNorm at construction.
    if p["family"] in ("baichuan2", "grok1"):
        # Custom architectures provide native attention and normalization;
        # activation-only recompute still uses the shared rematerializer.
        if p["family"] == "baichuan2":
            model = _configure_gated_mlp(model, p)
        model = _configure_activation_recompute(model, p)
        model = _configure_native_rmsnorm(model, p)
        model = _configure_fused_swiglu(model, p)
        return _configure_fused_rotary(model, p)
    model = _configure_projection_bias(model, p)
    model = _configure_normalization(model, p)
    if p["family"] not in ("deepseek_v3", "gpt2"):
        model = _configure_qk_layernorm(model, p)
    if p["family"] == "gpt2":
        model = _configure_gated_gpt2(model, p)
    else:
        model = _configure_gated_mlp(model, p)
    model = _configure_activation_recompute(model, p)
    model = _configure_native_rmsnorm(model, p)
    model = _configure_fused_swiglu(model, p)
    model = _configure_mixtral_shared_experts(model, p)
    return _configure_fused_rotary(model, p)

def build_hf_model(p: dict):
    family = p["family"]
    m, moe, mla = p["model"], p["moe"], p["mla"]
    common = {
        "vocab_size": m["vocab_size"],
        "hidden_size": m["hidden_size"],
        "intermediate_size": m["ffn_hidden_size"],
        "num_hidden_layers": m["num_layers"],
        "num_attention_heads": m["num_attention_heads"],
        "num_key_value_heads": m["num_query_groups"],
        "max_position_embeddings": m["max_position_embeddings"],
        "attention_dropout": m["attention_dropout"],
        "use_cache": False,
        "tie_word_embeddings": False,
    }
    if family in ("baichuan2", "grok1"):
        from .architectures import NativeCausalLM
        return _finish(NativeCausalLM(p), p)
    rotary = p["special"]["rotary_base"]
    # Preserve each original architecture's RoPE theta. In particular the
    # source CodeLlama and Yi use 1e6 / 5e6, not generic Llama's 1e4.
    optional_rope = {"rope_theta": rotary} if rotary is not None else {}
    if family == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        return _finish(Qwen2ForCausalLM(Qwen2Config(**common, **optional_rope, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        return _finish(Qwen3ForCausalLM(Qwen3Config(**common, **optional_rope, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        return _finish(LlamaForCausalLM(LlamaConfig(**common, **optional_rope, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "glm":
        from transformers import GlmConfig, GlmForCausalLM
        return _finish(GlmForCausalLM(GlmConfig(**common, head_dim=m["hidden_size"] // m["num_attention_heads"], pad_token_id=0, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        return _finish(GPT2LMHeadModel(GPT2Config(vocab_size=m["vocab_size"], n_embd=m["hidden_size"], n_layer=m["num_layers"], n_head=m["num_attention_heads"], n_positions=m["max_position_embeddings"], n_inner=m["ffn_hidden_size"], layer_norm_epsilon=m["layernorm_epsilon"], resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0)), p)
    if family == "mixtral":
        from transformers import MixtralConfig, MixtralForCausalLM
        return _finish(MixtralForCausalLM(MixtralConfig(
            **{**common, **optional_rope, "intermediate_size": moe["moe_intermediate_size"]},
            num_local_experts=max(1, moe["num_experts"]),
            num_experts_per_tok=moe["topk"],
            rms_norm_eps=m["layernorm_epsilon"],
            # The original prepared Mixtral ancestor requests aux_loss=0.02,
            # not HF's default loss-without-router-supervision.
            output_router_logits=(
                p["special"]["moe_router_load_balancing_type"] == "aux_loss"
            ),
            router_aux_loss_coef=p["special"]["moe_aux_loss_coeff"],
        )), p)
    if family == "deepseek_v3":
        from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
        return _finish(DeepseekV3ForCausalLM(DeepseekV3Config(
            vocab_size=m["vocab_size"], hidden_size=m["hidden_size"],
            intermediate_size=m["ffn_hidden_size"],
            moe_intermediate_size=moe["moe_intermediate_size"],
            num_hidden_layers=m["num_layers"], num_attention_heads=m["num_attention_heads"],
            # HF's MLA kv_b_proj materializes one KV head per Q head already;
            # setting an additional GQA factor would repeat KV heads twice.
            num_key_value_heads=m["num_attention_heads"],
            n_shared_experts=moe["n_shared_experts"],
            n_routed_experts=moe["num_experts"], num_experts_per_tok=moe["topk"],
            first_k_dense_replace=moe["first_k_dense_replace"],
            n_group=moe["n_group"], topk_group=moe["topk_group"],
            kv_lora_rank=mla["kv_lora_rank"], q_lora_rank=mla["q_lora_rank"],
            qk_rope_head_dim=mla["qk_rope_head_dim"],
            qk_nope_head_dim=mla["qk_nope_head_dim"],
            v_head_dim=mla["v_head_dim"],
            max_position_embeddings=m["max_position_embeddings"],
            attention_dropout=m["attention_dropout"], attention_bias=p["special"]["add_qkv_bias"], rms_norm_eps=m["layernorm_epsilon"], use_cache=False,
        )), p)
    raise NotImplementedError("Architecture not implemented by native transformers: " + str(family))
