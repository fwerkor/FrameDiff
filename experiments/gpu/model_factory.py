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


def _finish(model, p):
    # Distinct custom Baichuan/Grok architecture bindings already control
    # QKV and general biases when constructing their own modules.
    if p["family"] in ("baichuan2", "grok1"):
        return model
    return _configure_projection_bias(model, p)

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
        return NativeCausalLM(p)
    if family == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        return _finish(Qwen2ForCausalLM(Qwen2Config(**common, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        return _finish(Qwen3ForCausalLM(Qwen3Config(**common, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        return _finish(LlamaForCausalLM(LlamaConfig(**common, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "glm":
        from transformers import GlmConfig, GlmForCausalLM
        return _finish(GlmForCausalLM(GlmConfig(**common, head_dim=m["hidden_size"] // m["num_attention_heads"], pad_token_id=0, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"])), p)
    if family == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        return _finish(GPT2LMHeadModel(GPT2Config(vocab_size=m["vocab_size"], n_embd=m["hidden_size"], n_layer=m["num_layers"], n_head=m["num_attention_heads"], n_positions=m["max_position_embeddings"], n_inner=m["ffn_hidden_size"], layer_norm_epsilon=m["layernorm_epsilon"], resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0)), p)
    if family == "mixtral":
        from transformers import MixtralConfig, MixtralForCausalLM
        return _finish(MixtralForCausalLM(MixtralConfig(**{**common, "intermediate_size": moe["moe_intermediate_size"]}, num_local_experts=max(1, moe["num_experts"]), num_experts_per_tok=moe["topk"], rms_norm_eps=m["layernorm_epsilon"], output_router_logits=False)), p)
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
