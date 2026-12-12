"""Explicit FrameDiff layer, reproducing the recorded snapshots exactly.

Megatron's TransformerBlock cannot be used verbatim because the record places a
factor-8 gain on both branch outputs *before* they enter the residual stream
(``c14 = x + c12 + c13`` holds to 0.0, and ``c12``/``c13`` are exactly 8x the
live branch values). Writing the layer out makes that gain explicit.

Verified against the record:
  c2  = rms(x) * input_layernorm.weight                     2.4e-07
  c3  = c2 @ linear_qkv.T                                   2.1e-06
  c5  = softmax(q k^T / sqrt(d)) v                          4.8e-07
  c12 = 8 * (c5 @ linear_proj.T)                            3.3e-07
  c13 = 8 * gelu(rms(x + c12) @ fc1.T) @ fc2.T              8.9e-08
  c14 = x + c12 + c13                                       0.0
"""
from __future__ import annotations

import math

import torch


def rms(x, eps=1e-6):
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()


def rotate_half(t):
    """Megatron non-interleaved rotation: cat((-x2, x1)) over the last axis."""
    x1, x2 = t.chunk(2, dim=-1)
    return (-x2, x1)


def rope_tables(seq: int, dim: int, base: float, device, dtype):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)                      # (seq, dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)          # (seq, dim)
    return emb.cos().to(dtype)[:, None, None, :], emb.sin().to(dtype)[:, None, None, :]


def apply_rope(t, cos, sin):
    """t*cos + rotate_half(t)*sin, applied over the trailing rotary dims."""
    rot_dim = cos.shape[-1]
    head, tail = t[..., :rot_dim], t[..., rot_dim:]
    a, b = rotate_half(head)
    rotated = torch.cat((a, b), dim=-1)
    return torch.cat((head * cos + rotated * sin, tail), dim=-1)


def attention(x_norm, w_qkv, w_proj, cos, sin, heads, head_dim, scale=8.0):
    """One bidirectional attention branch; returns (core, scaled projection)."""
    seq, batch, hidden = x_norm.shape
    qkv = x_norm @ w_qkv.T                              # (s, b, 3*heads*d)
    qkv = qkv.reshape(seq, batch, heads, 3 * head_dim)
    q = qkv[:, :, :, :head_dim]
    k = qkv[:, :, :, head_dim:2 * head_dim]
    v = qkv[:, :, :, 2 * head_dim:]
    q = apply_rope(q, cos, sin).permute(1, 2, 0, 3)     # (b, h, s, d)
    k = apply_rope(k, cos, sin).permute(1, 2, 0, 3)
    v = v.permute(1, 2, 0, 3)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_dim)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)   # bidirectional
    core = probs @ v                                     # (b, h, s, d)
    flat = core.permute(2, 0, 1, 3).reshape(seq, batch, heads * head_dim)
    return core, flat @ w_proj.T * scale


def mlp_branch(x_after_attn, w_ln, w_fc1, w_fc2, scale=8.0):
    h = rms(x_after_attn) * w_ln
    return torch.nn.functional.gelu(h @ w_fc1.T) @ w_fc2.T * scale


def main() -> int:
    import argparse
    import glob
    from pathlib import Path

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--layers-per-node", type=int, default=16)
    a = ap.parse_args()

    dev = torch.device("cuda:0")
    sd = torch.load(a.weights, map_location="cpu")
    sd = {k: v.to(dev).float() for k, v in sd.items() if torch.is_tensor(v)}
    tok = torch.tensor(__import__("json").loads(Path(a.tokens).read_text())[0][:8],
                       dtype=torch.int64, device=dev)
    x = sd["nodes.1.word_embeddings.weight"][tok].unsqueeze(0)
    x = x.transpose(0, 1).repeat(4, 2, 1)
    print(f"[in] x {tuple(x.shape)} std={float(x.std()):.5f}")

    refdir = Path(a.ref)
    cos, sin = rope_tables(32, 116, 1000000.0, dev, torch.float32)

    def ref(tag, layer, suffix):
        hits = sorted(refdir.glob(f"*{tag}*_decoder_{layer}.layers.0.{suffix}.pt"))
        return torch.load(hits[0], weights_only=False).float().to(dev) if hits else None

    worst = []
    for nid in range(2, 2 + a.nodes):
        for li in range(a.layers_per_node):
            p = f"nodes.{nid}.layers.{li}"
            w_ln = sd[f"{p}.input_layernorm.weight"]
            w_qkv = sd[f"{p}.self_attention.linear_qkv.weight"]
            w_proj = sd[f"{p}.self_attention.linear_proj.weight"]
            w_ln2 = sd[f"{p}.pre_mlp_layernorm.weight"]
            w_fc1 = sd[f"{p}.mlp.linear_fc1.weight"]
            w_fc2 = sd[f"{p}.mlp.linear_fc2.weight"]

            n = rms(x) * w_ln
            qkv = n @ w_qkv.T
            core, attn = attention(n, w_qkv, w_proj, cos, sin, heads=1, head_dim=116)
            x_attn = x + attn
            ffn = mlp_branch(x_attn, w_ln2, w_fc1, w_fc2)
            dec = x_attn + ffn

            if li == 0:
                lay = nid - 1
                if nid == 3:
                    torch.save(x.detach().cpu(), "/tmp/x_at_node3.pt")
                    print(f"[probe] node2 final x std={float(x.std()):.5f}")
                checks = (
                    ("c2", "input_layernorm", n),
                    ("c3", "self_attention.linear_qkv.output", qkv),
                    ("c5", "self_attention.core_attention", core.permute(2, 0, 1, 3
                     ).reshape(32, 2, 116)),
                    ("c12", "self_attention.output", attn),
                    ("c13", "mlp.output", ffn),
                    ("c14", "output", dec),
                )
                tags = {"c2": "c2_normalization_operator", "c3": "c3_linear_operator",
                        "c5": "c5_attention_core_operator",
                        "c12": "c12_self_attention_block", "c13": "c13_ffn_block",
                        "c14": "c14_decoder_block"}
                for key, suffix, got in checks:
                    want = ref(tags[key], lay, suffix) if key != "c5" else ref(
                        tags[key], lay, "self_attention.core_attention")
                    d = float((want - got).abs().max()) if want is not None and want.shape == got.shape else float("nan")
                    worst.append((lay, key, d))
                print(f"[node {nid} L{li}] " + " ".join(
                    f"{lay_k}={d:.2e}" for lay_k, _, d in worst[-6:]))
            x = dec
        # Each node hands a plain RMSNorm (no weight) of its output to the next
        # one: rms(node_output) matches the record's next-node input to 3.3e-06.
        x = rms(x)

    bad = [w for w in worst if not (w[2] < 1e-5)]
    print(f"[summary] {len(worst)-len(bad)}/{len(worst)} within 1e-5")
    for lay, k, d in bad:
        print(f"  FAIL decoder_{lay} {k} {d:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
