"""Structural shared-experts mutation on original Grok/Mixtral native MoE."""
from __future__ import annotations
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import profile,FRAMEWORKS


@pytest.mark.parametrize("model", ("grok1","mixtral"))
def test_native_shared_moe_adds_real_trainable_dense_experts(model):
    base=profile(model,"ancestor","pytorch-native",scale="smoke")
    delta=profile(model,"config_n_shared_experts_2","pytorch-native",scale="smoke")
    assert not [reason for reason in delta["unsupported"] if "no implemented tensor-sharded" not in reason],delta["unsupported"]
    assert base["moe"]["n_shared_experts"] == 0
    assert delta["moe"]["n_shared_experts"] == 2
    with torch.device("meta"):
        original=build_hf_model(base)
        mutated=build_hf_model(delta)
    weights0={n:tuple(p.shape) for n,p in original.named_parameters()}
    weights1={n:tuple(p.shape) for n,p in mutated.named_parameters()}
    extra=set(weights1)-set(weights0)
    assert extra and all("shared_experts" in name for name in extra),extra
    assert all(n in weights1 and weights0[n]==weights1[n] for n in weights0)
    assert sum(p.numel() for p in mutated.parameters()) > sum(
        p.numel() for p in original.parameters()
    )


@pytest.mark.parametrize("model", ("grok1","mixtral"))
def test_shared_moe_trainable_parameters_receive_real_cpu_gradients(model):
    p=profile(model,"config_n_shared_experts_2","pytorch-native",scale="smoke")
    torch.manual_seed(43)
    net=build_hf_model(p)
    token=torch.randint(2,90,(1,8))
    loss=net(input_ids=token,labels=token).loss
    assert torch.isfinite(loss)
    loss.backward()
    grads=[param.grad for name,param in net.named_parameters()
           if "shared_experts" in name and param.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_megatron_mixtral_shared_experts_is_real_native_moe_config():
    p=profile("mixtral","config_n_shared_experts_2","megatron-core",scale="smoke")
    assert not [reason for reason in p["unsupported"] if "no implemented tensor-sharded" not in reason]
    assert p["moe"]["n_shared_experts"] == 2
    assert p["moe"]["moe_intermediate_size"] > 0
