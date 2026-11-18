"""Native architecture bindings for the four CUDA training stacks.

PyTorch, DeepSpeed and Accelerate deliberately use the exact same HF model
module for within-architecture comparisons; Megatron uses its native GPTModel.
No pretrained checkpoints or remote model code are downloaded.
"""
from __future__ import annotations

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
        return Qwen2ForCausalLM(Qwen2Config(**common, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"]))
    if family == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        return Qwen3ForCausalLM(Qwen3Config(**common, rms_norm_eps=m["layernorm_epsilon"]))
    if family == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        return LlamaForCausalLM(LlamaConfig(**common, rms_norm_eps=m["layernorm_epsilon"], attention_bias=p["special"]["add_qkv_bias"]))
    if family == "glm":
        from transformers import GlmConfig, GlmForCausalLM
        return GlmForCausalLM(GlmConfig(**common, head_dim=m["hidden_size"] // m["num_attention_heads"], pad_token_id=0))
    if family == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        return GPT2LMHeadModel(GPT2Config(vocab_size=m["vocab_size"], n_embd=m["hidden_size"], n_layer=m["num_layers"], n_head=m["num_attention_heads"], n_positions=m["max_position_embeddings"], n_inner=m["ffn_hidden_size"], resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0))
    if family == "mixtral":
        from transformers import MixtralConfig, MixtralForCausalLM
        return MixtralForCausalLM(MixtralConfig(**common, num_local_experts=max(1, moe["num_experts"]), num_experts_per_tok=moe["topk"], output_router_logits=False))
    if family == "deepseek_v3":
        from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
        return DeepseekV3ForCausalLM(DeepseekV3Config(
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
            attention_dropout=m["attention_dropout"], use_cache=False,
        ))
    raise NotImplementedError("Architecture not implemented by native transformers: " + str(family))
