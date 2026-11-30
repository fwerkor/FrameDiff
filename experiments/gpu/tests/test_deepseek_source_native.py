"""Faithful non-MLA GQA+MoE mapping of original prepared DeepSeek source."""
from __future__ import annotations
import pytest

torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.profile import FRAMEWORKS, profile
from experiments.gpu.model_factory import build_hf_model


def deepseek(variant="ancestor"):
    return profile("deepseekv3",variant,"pytorch-native",scale="smoke")


def test_original_deepseek_source_does_not_enable_mla():
    p=deepseek()
    assert p["mla"]["enabled"] is False
    with torch.device("meta"):
        net=build_hf_model(p)
    assert net.config.model_type == "deepseek_gpt_moe_nonmla"
    assert net.model.layers[0].mlp.__class__.__name__=="_DeepSeekSourceMoE"
    assert net.model.layers[0].self_attn.groups < net.model.layers[0].self_attn.heads
    assert all(
        "lora" not in name.lower() for name,_ in net.named_parameters()
    )


@pytest.mark.parametrize("mutant", (
    "config_num_query_groups_1",
    "config_qk_layernorm_on",
    "moe_router_pre_softmax_off",
    "moe_aux_loss_coeff_0",
    "moe_aux_loss_coeff_1e_2",
    "moe_router_load_balancing_none",
    "config_moe_layer_freq_2",
    "config_n_shared_experts_2",
    "mlp_gated_linear_unit_toggle",
    "mlp_swiglu_fusion_on",
    "runtime_use_fused_rotary_pos_emb_on",
))
def test_original_deepseek_config_mutations_reach_real_graph(mutant):
    p=deepseek(mutant)
    expected_constraints = {"no implemented tensor-sharded"}
    if mutant == "config_num_query_groups_1":
        # The native attention projection can be unit-tested, but TP8
        # execution is deliberately rejected: one KV group is not shardable.
        expected_constraints.add("native model dimensions do not divide")
    assert not [
        reason for reason in p["unsupported"]
        if not any(allowed in reason for allowed in expected_constraints)
    ], (mutant, p["unsupported"])
    with torch.device("meta"):
        net=build_hf_model(p)
    assert net.config.model_type == "deepseek_gpt_moe_nonmla"
    if mutant=="config_num_query_groups_1":
        assert net.model.layers[0].self_attn.key.out_features == (
            net.model.layers[0].self_attn.dim
        )
    elif mutant=="config_qk_layernorm_on":
        assert type(net.model.layers[0].self_attn.q_norm).__name__ != "Identity"
    elif mutant=="config_moe_layer_freq_2":
        assert not hasattr(net.model.layers[0].mlp,"experts")
        assert hasattr(net.model.layers[1].mlp,"experts")
    elif mutant=="config_n_shared_experts_2":
        assert net.model.layers[0].mlp.shared_experts is not None
    elif mutant=="mlp_gated_linear_unit_toggle":
        assert net.model.layers[0].mlp.experts[0].__class__.__name__ == "UngatedMLP"
    elif mutant=="mlp_swiglu_fusion_on":
        assert net.model.layers[0].mlp.experts[0].__class__.__name__ == "FusedMLP"
    elif mutant=="runtime_use_fused_rotary_pos_emb_on":
        assert net.model.layers[0].self_attn.use_fused_rotary


@pytest.mark.parametrize("mutant",(
    "ancestor","moe_router_pre_softmax_off","config_moe_layer_freq_2",
    "config_n_shared_experts_2","mlp_gated_linear_unit_toggle",
))
def test_native_deepseek_source_cpu_finite_gradients(mutant):
    p=deepseek(mutant)
    torch.manual_seed(43)
    model=build_hf_model(p)
    x=torch.randint(2,90,(1,8))
    out=model(input_ids=x,labels=x)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(g.grad is not None and torch.isfinite(g.grad).all()
               for g in model.parameters())


def test_deepseek_source_auxiliary_router_loss_is_exercised():
    a=deepseek()
    b=deepseek("moe_aux_loss_coeff_1e_2")
    torch.manual_seed(43);ref=build_hf_model(a)
    torch.manual_seed(43);new=build_hf_model(b)
    x=torch.randint(2,90,(1,8))
    old=ref(input_ids=x,labels=x)
    mutated=new(input_ids=x,labels=x)
    torch.testing.assert_close(old.logits,mutated.logits,atol=1e-6,rtol=1e-6)
    aux=sum(layer.mlp.last_aux_loss
            for layer in ref.model.layers)
    assert aux is not None and aux.requires_grad
    ratio=(b["special"]["moe_aux_loss_coeff"] /
           a["special"]["moe_aux_loss_coeff"])-1
    torch.testing.assert_close(mutated.loss-old.loss,aux*ratio,
                               atol=3e-5,rtol=3e-5)


@pytest.mark.parametrize("mutant",(
    "mla_kv_lora_rank_scaled_0_5",
    "mla_q_lora_rank_scaled_0_5",
    "mla_qk_head_dim_scaled_0_75",
    "mla_v_head_dim_scaled_0_75",
))
def test_inactive_mla_mutations_rejected_in_all_frameworks(mutant):
    for f in FRAMEWORKS:
        p=profile("deepseekv3",mutant,f,scale="smoke")
        assert p["unsupported"]
        assert any("multi_latent_attention=False" in x for x in p["unsupported"])
