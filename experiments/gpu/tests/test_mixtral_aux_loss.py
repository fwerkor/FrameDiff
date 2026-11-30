"""Original Mixtral router aux-loss mutations affect the real training loss."""
from __future__ import annotations
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.profile import FRAMEWORKS,profile


@pytest.mark.parametrize("v,expected", [
    ("ancestor",0.02), ("moe_aux_loss_coeff_0",0.0),
    ("moe_aux_loss_coeff_1e_2",0.01),
])
def test_mixtral_native_router_aux_loss_coefficient_is_actual_model_setting(v,expected):
    p=profile("mixtral",v,"pytorch-native",scale="smoke")
    assert not [reason for reason in p["unsupported"] if "no implemented tensor-sharded" not in reason],p["unsupported"]
    with torch.device("meta"):
        net=build_hf_model(p)
    assert net.config.output_router_logits is True
    assert net.router_aux_loss_coef == pytest.approx(expected)


def test_mixtral_native_zero_aux_and_no_balancing_do_not_add_router_loss():
    base=profile("mixtral","ancestor","pytorch-native",scale="smoke")
    zero=profile("mixtral","moe_aux_loss_coeff_0","pytorch-native",scale="smoke")
    none=profile("mixtral","moe_router_load_balancing_none","pytorch-native",scale="smoke")
    assert not [reason for reason in zero["unsupported"] if "no implemented tensor-sharded" not in reason]
    assert not [reason for reason in none["unsupported"] if "no implemented tensor-sharded" not in reason]
    torch.manual_seed(43);a=build_hf_model(base)
    torch.manual_seed(43);b=build_hf_model(zero)
    torch.manual_seed(43);c=build_hf_model(none)
    assert not c.config.output_router_logits
    x=torch.randint(2,90,(1,8))
    aa=a(input_ids=x,labels=x)
    bb=b(input_ids=x,labels=x)
    cc=c(input_ids=x,labels=x)
    assert aa.aux_loss is not None and torch.isfinite(aa.aux_loss)
    assert bb.aux_loss is not None and torch.isfinite(bb.aux_loss)
    assert cc.aux_loss is None
    assert float(aa.aux_loss)>0
    torch.testing.assert_close(bb.loss,cc.loss,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(aa.loss-bb.loss,0.02*aa.aux_loss,atol=1e-5,rtol=1e-5)
    aa.loss.backward()
    assert any(p.grad is not None for p in a.parameters())


def test_native_moe_router_loss_guards_original_baseline_for_four_stacks():
    for f in FRAMEWORKS:
        p=profile("mixtral","ancestor",f,scale="smoke")
        assert p["special"]["moe_aux_loss_coeff"]==pytest.approx(0.02)
        assert p["special"]["moe_router_load_balancing_type"]=="aux_loss"
