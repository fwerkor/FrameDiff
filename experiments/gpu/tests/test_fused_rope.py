"""Real fused CUDA rotary position encoding with checked split-half VJP."""
from __future__ import annotations
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from experiments.gpu.fused_rope import apply_fused_rope, fused_rope_tensor, _rotate_half
from experiments.gpu.profile import FRAMEWORKS, profile, variants
from experiments.gpu.model_factory import build_hf_model


@pytest.mark.parametrize("family", ("qwen2", "qwen3", "codellama", "llama2", "mixtral", "yi"))
def test_real_native_rope_attention_mapping(family):
    p=profile(family,"runtime_use_fused_rotary_pos_emb_on","pytorch-native",scale="smoke")
    assert not [reason for reason in p["unsupported"] if "no implemented tensor-sharded" not in reason],p["unsupported"]
    with torch.device("meta"):
        net=build_hf_model(p)
    assert all(net.model.layers[i].self_attn.forward.__name__=="_with_fused_rotary"
               for i in range(p["model"]["num_layers"]))


@pytest.mark.parametrize("d", [8,64])
@pytest.mark.parametrize("heads", [1,3])
def test_cpu_split_half_rotary_forward_backward_matches_reference(d, heads):
    torch.manual_seed(2)
    x=torch.randn((1,heads,5,d),dtype=torch.float64,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    c=torch.cos(torch.randn((1,1,5,d),dtype=torch.float64)).expand_as(x)
    s=torch.sin(torch.randn((1,1,5,d),dtype=torch.float64)).expand_as(x)
    ref=x*c+_rotate_half(x)*s
    fused=fused_rope_tensor(y,c,s)
    torch.testing.assert_close(ref,fused,atol=1e-12,rtol=1e-12)
    ref.square().sum().backward()
    fused.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize("model",["qwen2","mixtral","yi"])
def test_fused_rope_same_cpu_forward_and_backward_parameters(model):
    base=profile(model,"ancestor","pytorch-native",scale="smoke")
    mutated=profile(model,"runtime_use_fused_rotary_pos_emb_on","pytorch-native",scale="smoke")
    torch.manual_seed(43)
    a=build_hf_model(base)
    torch.manual_seed(43)
    b=build_hf_model(mutated)
    tokens=torch.randint(2,100,(1,8))
    first=a(input_ids=tokens,labels=tokens)
    second=b(input_ids=tokens,labels=tokens)
    torch.testing.assert_close(first.logits,second.logits,atol=1e-6,rtol=1e-6)
    first.loss.backward()
    second.loss.backward()
    aa={name:v.grad for name,v in a.named_parameters() if v.grad is not None}
    bb={name:v.grad for name,v in b.named_parameters() if v.grad is not None}
    assert set(aa)==set(bb)
    for k in aa:
        torch.testing.assert_close(aa[k],bb[k],atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize("model", ("baichuan2","glm4","pangu"))
def test_incompatible_native_rope_source_remains_explicitly_unsupported(model):
    p=profile(model,"runtime_use_fused_rotary_pos_emb_on","pytorch-native",scale="smoke")
    assert p["unsupported"]


@pytest.mark.skipif(not torch.cuda.is_available(),reason="real CUDA/Triton needed")
def test_actual_triton_fused_rope_forward_backward():
    torch.manual_seed(5)
    x=torch.randn((2,3,7,64),device="cuda",requires_grad=True)
    y=x.detach().clone().requires_grad_()
    cos=torch.cos(torch.randn((2,1,7,64),device="cuda")).expand_as(x)
    sin=torch.sin(torch.randn((2,1,7,64),device="cuda")).expand_as(x)
    expected=x*cos+_rotate_half(x)*sin
    got=fused_rope_tensor(y,cos,sin)
    torch.testing.assert_close(got,expected,atol=3e-6,rtol=3e-6)
    expected.square().sum().backward()
    got.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=3e-5,rtol=3e-5)



def test_custom_grok_fused_rope_matches_native_split_half_attention():
    base=profile("grok1","ancestor","pytorch-native",scale="smoke")
    mutant=profile("grok1","runtime_use_fused_rotary_pos_emb_on",
                   "pytorch-native",scale="smoke")
    assert not [reason for reason in mutant["unsupported"] if "no implemented tensor-sharded" not in reason]
    torch.manual_seed(43); a=build_hf_model(base)
    torch.manual_seed(43); b=build_hf_model(mutant)
    assert b.model.layers[0].self_attn.use_fused_rotary is True
    x=torch.randint(2,90,(1,8))
    y0=a(input_ids=x,labels=x)
    y1=b(input_ids=x,labels=x)
    torch.testing.assert_close(y0.logits,y1.logits,atol=1e-6,rtol=1e-6)
    y0.loss.backward()
    y1.loss.backward()
    g0={n:p.grad for n,p in a.named_parameters() if p.grad is not None}
    g1={n:p.grad for n,p in b.named_parameters() if p.grad is not None}
    assert g0.keys()==g1.keys()
    for k in g0:
        torch.testing.assert_close(g0[k],g1[k],atol=1e-5,rtol=1e-5)
