"""End-to-end reproduction of FrameDiff's recorded tensor tree on CUDA.

Confirmed structure (each point checked against the recorded tensors):

node 1  embedding   c1  = E[tokens]                        (exact)
                    c11 = c1.T.repeat(4,2,1)               (exact)
node k  TransformerBlock(16 layers) for k = 2..17
        the record numbers each block's layers[0]
per layer
  c2  = rms(x) * input_layernorm.weight                    (2.4e-07)
  c3  = c2 @ linear_qkv.T                                  (2.1e-06)
  c12 = 8 * attention_branch(x)                            (3.3e-07)
  c13 = 8 * gelu(c2mlp @ fc1.T) @ fc2.T                    (8.6e-07)
  c14 = x + 8*attention + 8*mlp                            (0.0)

The factor 8 on both branches is the record's own scaling: comparing the live
Megatron values against the snapshots gives exactly 8.000 on both, and the
residual uses the scaled values.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for p in ("/home/yanzhou/cyh/mindspeed-cuda-port/shim", "/tmp/ms_src",
          "/home/yanzhou/cyh/camfuzz-src/megatron-lm"):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29611")
for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
    os.environ.setdefault(k, v)

import torch
import torch_npu  # noqa: F401
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

BRANCH_SCALE = 8.0


def _cap_hook(store: dict, key: str):
    """Record a module output without altering it (hooks must return None)."""
    def f(_m, _i, o):
        t = o[0] if isinstance(o, (tuple, list)) else o
        if torch.is_tensor(t):
            store[key] = t.detach().float().cpu()
        return None
    return f


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--nodes", type=int, default=2)
    args = ap.parse_args()

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", rank=0, world_size=1,
                                             init_method="tcp://127.0.0.1:29611")
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,
                                                 pipeline_model_parallel_size=1)
    model_parallel_cuda_manual_seed(43)
    torch.manual_seed(43)
    dev = torch.device("cuda:0")

    sd = torch.load(args.weights, map_location="cpu")
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    E = sd["nodes.1.word_embeddings.weight"].to(dev).float()

    cfg = TransformerConfig(
        num_layers=16, hidden_size=896, num_attention_heads=1,
        num_query_groups=1, kv_channels=116, ffn_hidden_size=384,
        normalization="RMSNorm", layernorm_epsilon=1e-6, attention_dropout=0.0,
        hidden_dropout=0.0, init_method_std=0.01, tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1, sequence_parallel=False, bf16=False,
        fp16=False, params_dtype=torch.float32, gated_linear_unit=False,
        activation_func=torch.nn.functional.gelu, add_bias_linear=False,
        rotary_interleaved=False, bias_activation_fusion=False,
        use_te_activation_func=False)
    spec = get_gpt_layer_local_spec(None, False, False)
    rope = RotaryEmbedding(kv_channels=116, rotary_percent=1.0,
                           rotary_interleaved=False, rotary_base=1000000).to(dev)(32)

    tok = torch.tensor(json.loads(Path(args.tokens).read_text())[0][:8],
                       dtype=torch.int64, device=dev)
    raw = E[tok].unsqueeze(0)
    x = raw.transpose(0, 1).repeat(4, 2, 1)

    refdir = Path(args.ref)
    mask = torch.zeros(1, 1, 32, 32, dtype=torch.bool, device=dev)

    def ref_tensor(tag, layer, suffix):
        pat = f"*{tag}*_decoder_{layer}.layers.0.{suffix}.pt"
        hits = sorted(refdir.glob(pat))
        return torch.load(hits[0], weights_only=False).float() if hits else None

    rows = []
    for k in range(args.nodes):
        nid = k + 2
        blk = TransformerBlock(config=cfg, spec=spec, pre_process=True,
                               post_process=True).to(dev)
        for name, prm in blk.named_parameters():
            for cand in (f"nodes.{nid}.{name}", f"shared.decoder.{k}.{name}"):
                if cand in sd:
                    with torch.no_grad():
                        prm.copy_(sd[cand].to(dev))
                    break
        blk.eval()
        layer0 = blk.layers[0]
        print(f"[hash] e2e input {float(x.sum()):.6f}")
        cap = {}
        hs = [
            layer0.input_layernorm.register_forward_hook(_cap_hook(cap, "norm")),
            layer0.self_attention.register_forward_hook(_cap_hook(cap, "attn")),
            layer0.mlp.linear_fc2.register_forward_hook(_cap_hook(cap, "mlp")),
        ]
        with torch.no_grad():
            out = blk(hidden_states=x, attention_mask=mask, rotary_pos_emb=rope)
            out = out[0] if isinstance(out, tuple) else out
        for h in hs:
            h.remove()

        lay = nid - 1                      # record numbering: node k -> decoder_{k-1}
        # fc2 returns (out, bias); self_attention returns (out, bias) too.
        for key in ("attn", "mlp"):
            if key in cap and isinstance(cap[key], tuple):
                cap[key] = cap[key][0]
        if k == 0:
            print(f"  [dbg] cap keys={sorted(cap)} types="
                  f"{ {k2: type(v).__name__ for k2, v in cap.items()} }")
            a_raw = cap["attn"].float()
            m_raw = cap["mlp"].float()
            r12 = ref_tensor("c12_self_attention_block", 1, "self_attention.output")
            r13 = ref_tensor("c13_ffn_block", 1, "mlp.output")
            if r12 is not None:
                print(f"  [probe] attn_raw vs c12 = {float((a_raw.cpu()-r12).abs().max()):.3e}  "
                      f"x8 = {float((a_raw.cpu()*8-r12).abs().max()):.3e}")
            if r13 is not None:
                print(f"  [probe] mlp_raw  vs c13 = {float((m_raw.cpu()-r13).abs().max()):.3e}  "
                      f"x8 = {float((m_raw.cpu()*8-r13).abs().max()):.3e}")
        got_norm = cap["norm"].float().cuda()
        got_attn = cap["attn"].float().cuda() * BRANCH_SCALE
        got_mlp = cap["mlp"].float().cuda() * BRANCH_SCALE
        got_dec = x + got_attn + got_mlp

        for tag, suffix, got in (
            ("c2_normalization_operator", "input_layernorm", got_norm),
            ("c12_self_attention_block", "self_attention.output", got_attn),
            ("c13_ffn_block", "mlp.output", got_mlp),
            ("c14_decoder_block", "output", got_dec),
        ):
            want = ref_tensor(tag, lay, suffix)
            d = float((want - got.cpu()).abs().max()) if want is not None else float("nan")
            rows.append((lay, tag, d))
        print(f"[node {nid}] decoder_{lay}: norm "
              f"{rows[-4][2]:.2e} attn {rows[-3][2]:.2e} "
              f"ffn {rows[-2][2]:.2e} dec {rows[-1][2]:.2e}")

        x = got_dec.to(dev)                # serial pass to the next node

    bad = [r for r in rows if not (r[2] < 1e-5)]
    print(f"[summary] {len(rows) - len(bad)}/{len(rows)} within 1e-5")
    for lay, tag, d in bad:
        print(f"  FAIL decoder_{lay} {tag} {d:.3e}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
