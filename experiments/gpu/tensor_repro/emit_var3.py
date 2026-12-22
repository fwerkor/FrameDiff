"""Generic generator for geometry-mutated FrameDiff variants.

Rules (verified on qwen2 parallel_* and config_num_query_groups_*):

  * The variant's model config is the *YAML* (vocab 151936, ffn 3072, heads 8,
    groups 8/4/1, kv 116), NOT the checkpoint shape.
  * TP splits: qkv = (H/TP + G/TP + G/TP)*kv, ffn = 3072/TP, vocab = 151936/TP.
  * The transformer weights are re-initialised on the NPU (seed 114514,
    model_parallel_cuda_manual_seed, use_cpu_initialization=False) — the
    ancestor's shared_weight only supplies shapes that are unchanged
    (norms, layernorm weights, the 384-wide ffn in the nqg variants, ...).
  * attention: qkv is *group-interleaved*  [q(g), k(g), v(g)] * G/TP,
    RoPE applied; c7 = softmax(qk/√kv), c5 = probs@v, c12 = Σ_ranks core@Wp.
  * c13 = Σ_ranks gelu(rms(x)g2 @ fc1_rᵀ) @ fc2_rᵀ   (no ×8 for parallel_*;
    the nqg variants use the 384-wide ancestor ffn × 8).
  * The c4/c7 proxy records (only in some variants) are computed from the
    *block* layout (all q | all k | all v) WITHOUT RoPE.
  * c14 = c11 + c12 + c13 ; logits = hidden @ out_layer.T (vocab/TP gathered)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rms(t, eps=1e-6):
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)


def rope_tables(seq, dim, base):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    f = torch.outer(torch.arange(seq, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos()[:, None, None, :], e.sin()[:, None, None, :]


def apply_rope(x, cos, sin, hd):
    h = x[..., :hd]
    a, b = h.chunk(2, -1)
    return h * cos + torch.cat((-b, a), -1) * sin


class Emitter:
    def __init__(self, out, refdir=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ref = {}
        if refdir:
            for f in sorted(Path(refdir).glob("*.pt")):
                self.ref[f.name.split("_", 1)[1]] = f
        self.names = []
        self.worst = []

    def emit(self, name, t):
        fname = name if name.endswith(".pt") else name + ".pt"
        self.names.append(fname)
        torch.save(t.detach().float().cpu().contiguous(), self.out / fname)
        key = fname.split("_", 1)[1]
        if key in self.ref:
            try:
                r = torch.load(self.ref[key], weights_only=False).float()
            except Exception:
                import msa_load
                r = msa_load.load(str(self.ref[key]))
            if tuple(r.shape) == tuple(t.shape):
                self.worst.append((float((t.float() - r).abs().max()), fname))
            else:
                self.worst.append((9e9, fname + f" SHAPE {tuple(t.shape)} vs {tuple(r.shape)}"))

    def report(self):
        bad = [w for w in self.worst if w[0] >= 1e-5]
        print(f"[verify] {len(self.worst) - len(bad)}/{len(self.worst)} within 1e-5")
        for d, nm in sorted(bad, reverse=True)[:8]:
            print(f"   {d:.3e} {nm}")


def build(anc, npu_files, tokens_json, refdir, out, heads, groups, kv, tp,
          nodes, layers, base, eps, vocab, ffn, perturb=0.0,
          use_anc_ffn=False, proxy=False, names_json=None):
    """Build one variant pack.

    npu_files: list of per-rank NPU-init dumps (rank 0..tp-1) of the *YAML*
    config (vocab 151936, ffn 3072, ...).
    use_anc_ffn: nqg variants use the ancestor 384-wide ffn with ×8.
    proxy: emit the c4/c7 proxy records (block layout, no RoPE).
    """
    sd = torch.load(anc, map_location="cpu")
    npu = [torch.load(p, map_location="cpu") for p in npu_files]
    tok = json.loads(Path(tokens_json).read_text())
    tok_ids = tok[0][:8] if isinstance(tok[0], list) else tok[:8]

    em = Emitter(out, refdir)
    if refdir and Path(refdir).exists():
        refnames = sorted(p.name for p in Path(refdir).glob("*.pt"))
    elif names_json:
        refnames = json.loads(Path(names_json).read_text())
    else:
        refnames = []

    # ---- embedding (ancestor) -------------------------------------------
    E = sd["nodes.1.word_embeddings.weight"].float()
    ids = torch.tensor([max(int(t), 0) for t in tok_ids])
    raw = E[ids].unsqueeze(0)
    for i, t in enumerate(tok_ids):
        if int(t) < 0:
            raw[0, i] = 0
    proc = raw.transpose(0, 1).repeat(4, 2, 1)
    em.emit(refnames[0], raw)
    em.emit(refnames[1], proc)

    cos, sin = rope_tables(32, kv, base)
    x = proc + perturb
    idx = 3

    for node in range(2, 2 + nodes):
        for layer in range(layers):
            p = f"nodes.{node}.layers.{layer}"
            g1 = sd.get(f"{p}.input_layernorm.weight")
            if g1 is None:
                g1 = npu[0][f"{p}.input_layernorm.weight"]
            g1 = g1.float()
            n_in = rms(x, eps) * g1

            # per-rank attention
            cores = []
            qkv0 = probs0 = core0 = None
            sc0 = None
            for r in range(tp):
                wq = npu[r][f"{p}.self_attention.linear_qkv.weight"].float()
                qkv = n_in @ wq.T
                gpr = groups // tp
                hpr = heads // tp
                # group-interleaved: [q(g), k(g), v(g)] * gpr
                qkv5 = qkv.reshape(32, 2, gpr, 3, kv)
                q = qkv5[..., 0, :].reshape(32, 2, hpr, kv)
                k = qkv5[..., 1, :].reshape(32, 2, gpr, kv)
                v = qkv5[..., 2, :].reshape(32, 2, gpr, kv)
                qh = apply_rope(q, cos, sin, kv).permute(1, 2, 0, 3)
                kh = apply_rope(k, cos, sin, kv).permute(1, 2, 0, 3)
                vh = v.permute(1, 2, 0, 3)
                if hpr != gpr:
                    rep = hpr // gpr
                    kh = kh.repeat_interleave(rep, dim=1)
                    vh = vh.repeat_interleave(rep, dim=1)
                sc = qh @ kh.transpose(-1, -2) / math.sqrt(kv)
                pr = torch.softmax(sc.float(), -1)
                core = (pr @ vh).permute(2, 0, 1, 3).reshape(32, 2, hpr * kv)
                cores.append(core)
                if r == 0:
                    qkv0, probs0, core0, sc0 = qkv, pr, core, sc
            # c12: sum over ranks of core_r @ Wp_r
            attn = 0
            for r in range(tp):
                wp = npu[r][f"{p}.self_attention.linear_proj.weight"].float()
                attn = attn + cores[r] @ wp.T
            x_attn = x + attn

            # ffn
            g2 = sd.get(f"{p}.pre_mlp_layernorm.weight")
            if g2 is None:
                g2 = npu[0][f"{p}.pre_mlp_layernorm.weight"]
            g2 = g2.float()
            h = rms(x_attn, eps) * g2
            if use_anc_ffn:
                A1 = sd[f"{p}.mlp.linear_fc1.weight"].float()
                A2 = sd[f"{p}.mlp.linear_fc2.weight"].float()
                ffn = 8.0 * (torch.nn.functional.gelu(h @ A1.T) @ A2.T)
            else:
                ffn = 0
                for r in range(tp):
                    A1 = npu[r][f"{p}.mlp.linear_fc1.weight"].float()
                    A2 = npu[r][f"{p}.mlp.linear_fc2.weight"].float()
                    ffn = ffn + torch.nn.functional.gelu(h @ A1.T) @ A2.T
            dec = x_attn + ffn

            if layer == 0:
                if proxy:
                    # c4 proxy: block layout, no rope
                    q2 = qkv0[..., :heads * kv].reshape(32, 2, heads, kv)
                    k2 = qkv0[..., heads * kv:(heads + groups) * kv].reshape(32, 2, groups, kv)
                    p4 = q2.permute(1, 2, 0, 3) @ k2.permute(1, 2, 0, 3).transpose(-1, -2) / math.sqrt(kv)
                    if heads != groups:
                        p4 = p4.repeat_interleave(heads // groups, dim=1)
                    p7 = torch.softmax(p4, -1)
                    slots = [(idx, n_in), (idx + 1, n_in), (idx + 2, qkv0), (idx + 3, qkv0),
                             (idx + 4, p4), (idx + 5, p7), (idx + 6, probs0),
                             (idx + 7, probs0), (idx + 8, core0), (idx + 9, attn),
                             (idx + 10, ffn), (idx + 11, ffn), (idx + 12, dec), (idx + 13, dec)]
                    step = 14
                elif node == 2:
                    slots = [(idx, n_in), (idx + 1, n_in), (idx + 2, qkv0), (idx + 3, qkv0),
                             (idx + 4, probs0), (idx + 5, probs0), (idx + 6, core0),
                             (idx + 7, attn), (idx + 8, ffn), (idx + 9, ffn),
                             (idx + 10, dec), (idx + 11, dec)]
                    step = 12
                else:
                    slots = [(idx, n_in), (idx + 1, qkv0), (idx + 2, probs0),
                             (idx + 3, probs0), (idx + 4, core0), (idx + 5, attn),
                             (idx + 6, ffn), (idx + 7, dec)]
                    step = 8
                for i, t in slots:
                    em.emit(refnames[i - 1], t)
                idx += step
            x = dec
        x = rms(x, eps)

    hidden = x
    logits = hidden @ sd["output_layer.weight"].float().T
    # vocab is gathered across TP: 18992 * (8/TP) = 151936 (tp1) ... 37984 (tp4)
    nrep = (vocab // 18992) if vocab > 18992 else 1
    if nrep > 1:
        logits = logits.repeat(1, 1, nrep) if logits.shape[-1] * nrep == vocab else logits
    tail = refnames[-3:]
    em.emit(tail[0], hidden)
    em.emit(tail[1], logits)
    em.emit(tail[2], logits.transpose(0, 1))
    em.report()
    print(f"[out] {len(em.names)} records -> {out}")
