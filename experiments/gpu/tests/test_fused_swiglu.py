"""Real fused CUDA SwiGLU RQ3 kernel and original FFN structural invariants."""
from __future__ import annotations
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.profile import profile,models,variants,FRAMEWORKS
from experiments.gpu.model_factory import build_hf_model
from experiments.gpu.fused_swiglu import swiglu


@pytest.mark.parametrize("model", ["baichuan2", "chatglm3", "codellama",
                                      "glm4", "qwen2", "qwen3", "yi"])
def test_fused_swiglu_changes_actual_native_model_execution(model):
    p=profile(model,"mlp_swiglu_fusion_on","pytorch-native",scale="smoke")
    assert not [reason for reason in p["unsupported"] if "no implemented tensor-sharded" not in reason],p["unsupported"]
    with torch.device("meta"):
        net=build_hf_model(p)
    assert sum(type(module).__name__ in ("FusedMLP","PackedFusedMLP")
               for module in net.modules()) == p["model"]["num_layers"]


@pytest.mark.parametrize("shape", [(2, 3, 13), (1, 32), (17,)])
def test_swiglu_custom_autograd_cpu_value_and_gradients(shape):
    torch.manual_seed(1)
    a=torch.randn(shape,dtype=torch.float64,requires_grad=True)
    b=torch.randn(shape,dtype=torch.float64,requires_grad=True)
    x=a.detach().clone().requires_grad_()
    y=b.detach().clone().requires_grad_()
    ref=(torch.nn.functional.silu(a)*b)
    actual=swiglu(x,y)
    assert torch.allclose(ref,actual,atol=1e-12,rtol=1e-12)
    ref.square().sum().backward()
    actual.square().sum().backward()
    assert torch.allclose(a.grad,x.grad,atol=1e-12,rtol=1e-12)
    assert torch.allclose(b.grad,y.grad,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize("model", ("qwen2","glm4","baichuan2"))
def test_fused_native_cpu_forward_backward_matches_unfused(model):
    parent=profile(model,"ancestor","pytorch-native",scale="smoke")
    fused=profile(model,"mlp_swiglu_fusion_on","pytorch-native",scale="smoke")
    torch.manual_seed(43)
    a=build_hf_model(parent)
    torch.manual_seed(43)
    b=build_hf_model(fused)
    x=torch.randint(2,80,(1,8))
    out_a=a(input_ids=x,labels=x)
    out_b=b(input_ids=x,labels=x)
    assert torch.allclose(out_a.logits,out_b.logits,atol=1e-6,rtol=1e-6)
    out_a.loss.backward()
    out_b.loss.backward()
    aa={k:v.grad for k,v in a.named_parameters() if v.grad is not None}
    bb={k:v.grad for k,v in b.named_parameters() if v.grad is not None}
    assert set(aa)==set(bb), (set(aa)-set(bb),set(bb)-set(aa))
    for k in aa:
        assert torch.allclose(aa[k],bb[k],atol=1e-5,rtol=1e-5),k


def test_off_is_noop_in_prepared_source_not_claimed_valid():
    for framework in FRAMEWORKS:
        p=profile("qwen2","mlp_swiglu_fusion_off",framework,scale="smoke")
        assert any("NO_OP" in reason for reason in p["unsupported"])


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA/Triton required")
def test_actual_gpu_triton_swiglu_fused_kernel_forward_and_gradients():
    torch.manual_seed(43)
    first=torch.randn((8,511),device="cuda",dtype=torch.float32,requires_grad=True)
    second=torch.randn_like(first,requires_grad=True)
    x=first.detach().clone().requires_grad_()
    y=second.detach().clone().requires_grad_()
    expected=torch.nn.functional.silu(first)*second
    found=swiglu(x,y)
    torch.testing.assert_close(found,expected,rtol=3e-6,atol=3e-6)
    expected.square().sum().backward()
    found.square().sum().backward()
    torch.testing.assert_close(x.grad,first.grad,rtol=3e-5,atol=3e-5)
    torch.testing.assert_close(y.grad,second.grad,rtol=3e-5,atol=3e-5)
