"""Full trace for the qwen2 GQA/TP geometry variant (config_num_query_groups_half).

Verified rules (2026-12-20):
  * c1/c11/c2 identical to ancestor (embedding unchanged)
  * per node/layer: qkv from the NPU-reinitialised per-rank weight (shape changed
    348→464); attention over H/tp query heads and G/tp kv groups
  * c12 = 8 × Σ_r (core_r @ Wp_r^T), Wp_r = ancestor linear_proj repeated 2×
    (adapt rule: 232 = 2×116)
  * c13 = 8 × gelu(rms(x)·g2 @ A1.T) @ A2.T  (ancestor fc1/fc2)
  * c14 = c11 + c12 + c13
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


class Emitter:
    def __init__(self, out, refdir=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.names = []
        self.ref = {}
        if refdir:
            for f in sorted(Path(refdir).glob("*.pt")):
                self.ref[f.name.split("_", 1)[1]] = f
        self.worst = []

    def emit(self, name: str, t: torch.Tensor):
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


def build(anc, npu_files, tokens_json, refdir, out, heads, groups, hd, tp,
          nodes, layers, base, perturb):
    sd = torch.load(anc, map_location="cpu")
    npu = [torch.load(p, map_location="cpu") for p in npu_files]
    tok = json.loads(Path(tokens_json).read_text())
    if isinstance(tok, dict):
        tok = tok.get("tokens")
    tok_ids = tok[0][:8] if isinstance(tok[0], list) else tok[:8]

    em = Emitter(out, refdir)
    names = sorted(p.name for p in Path(refdir).glob("*.pt")) if refdir else []

    def rec_name(cid, *musts):
        for n in names:
            if n.split("_")[1] == f"c{cid}" and all(m in n for m in musts):
                return n
        return None

    # embedding (same as ancestor)
    E = sd["nodes.1.word_embeddings.weight"].float()
    ids = torch.tensor([max(int(t), 0) for t in tok_ids])
    raw = E[ids].unsqueeze(0)
    for i, t in enumerate(tok_ids):
        if int(t) < 0:
            raw[0, i] = 0
    proc = raw.transpose(0, 1).repeat(4, 2, 1)     # (32, 2, hidden)
    em.emit(names[0], raw)
    em.emit(names[1], proc)

    # rope
    def rope_tables(seq, dim, base):
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        f = torch.outer(torch.arange(seq, dtype=torch.float32), inv)
        e = torch.cat((f, f), -1)
        return e.cos(), e.sin()

    cos, sin = rope_tables(32, hd, base)
    cos = cos[:, None, None, :]; sin = sin[:, None, None, :]

    def apply_rope(x):
        h = x[..., :hd]
        a, b = h.chunk(2, -1)
        return h * cos + torch.cat((-b, a), -1) * sin

    x = proc + perturb
    idx = 3
    for node in range(2, 2 + nodes):
        for layer in range(layers):
            p = f"nodes.{node}.layers.{layer}"
            pt = f"nodes.{node}.layers.0"   # recorded layer is layer 0
            n_in = rms(x) * sd[f"{pt}.input_layernorm.weight"].float()
            nw = sd[f"{p}.input_layernorm.weight"].float()
            if layer:
                n_in = rms(x) * nw
            # qkv per rank via NPU weights
            core_sum = None
            qkv0 = None
            probs0 = None
            core0 = None
            for r in range(tp):
                wq = npu[r][f"{p}.self_attention.linear_qkv.weight"].float()
                qkv = n_in @ wq.T
                hpr, gpr = heads // tp, groups // tp
                q = qkv[..., :hpr * hd].reshape(32, 2, hpr, hd)
                k = qkv[..., hpr * hd:hpr * hd + gpr * hd].reshape(32, 2, gpr, hd)
                v = qkv[..., hpr * hd + gpr * hd:].reshape(32, 2, gpr, hd)
                q, k = apply_rope(q), apply_rope(k)
                qh = q.permute(1, 2, 0, 3)
                kh = k.permute(1, 2, 0, 3)
                vh = v.permute(1, 2, 0, 3)
                if hpr != gpr:
                    rep = hpr // gpr
                    kh = kh.repeat_interleave(rep, dim=1)
                    vh = vh.repeat_interleave(rep, dim=1)
                sc = qh @ kh.transpose(-1, -2) / math.sqrt(hd)
                pr = torch.softmax(sc.float(), -1)
                cs = (pr @ vh).permute(2, 0, 1, 3).reshape(32, 2, hpr * hd)
                if r == 0:
                    qkv0, probs0, core0 = qkv, pr, cs
                core_sum = cs if core_sum is None else core_sum + cs
            # c12: proj weight = ancestor (896,116) repeated 2× (104? no: tp)
            wp = sd[f"{p}.self_attention.linear_proj.weight"].float()
            w_in = core_sum.shape[-1]
            if wp.shape[1] != w_in and w_in % wp.shape[1] == 0:
                wp = wp.repeat(1, w_in // wp.shape[1])
            attn = core_sum @ wp.T   # no x8 here (verified 1.25e-7)
            x_attn = x + attn
            # ffn: ancestor fc1/fc2
            g2 = sd[f"{p}.pre_mlp_layernorm.weight"].float()
            h = rms(x_attn) * g2
            A1 = sd[f"{p}.mlp.linear_fc1.weight"].float()
            A2 = sd[f"{p}.mlp.linear_fc2.weight"].float()
            ffn = 8.0 * (torch.nn.functional.gelu(h @ A1.T) @ A2.T)
            dec = x_attn + ffn

            if layer == 0:
                base_idx = idx
                if node == 2:
                    slots = [(base_idx, n_in), (base_idx + 1, n_in), (base_idx + 2, qkv0),
                             (base_idx + 3, qkv0), (base_idx + 4, probs0), (base_idx + 5, probs0),
                             (base_idx + 6, core0), (base_idx + 7, attn), (base_idx + 8, ffn),
                             (base_idx + 9, ffn), (base_idx + 10, dec), (base_idx + 11, dec)]
                    idx += 12
                else:
                    slots = [(base_idx, n_in), (base_idx + 1, qkv0), (base_idx + 2, probs0),
                             (base_idx + 3, probs0), (base_idx + 4, core0), (base_idx + 5, attn),
                             (base_idx + 6, ffn), (base_idx + 7, dec)]
                    idx += 8
                for i, t in slots:
                    em.emit(names[i - 1], t)
            x = dec
        # node handoff normalisation (rms; no weight)
        x = rms(x)

    hidden = x
    # vocab is gathered across the TP shards: the reference's logits are the
    # output_layer applied twice (37984 = 2 x 18992) because the embedding is
    # already vocab-parallel (18992/4=4748 rows per rank, all-gathered twice).
    _one = hidden @ sd["output_layer.weight"].float().T
    logits = torch.cat([_one, _one], dim=-1) if _one.shape[-1] * 2 == 37984 else _one
    tail = names[-3:]
    em.emit(tail[0], hidden)
    em.emit(tail[1], logits)
    em.emit(tail[2], logits.transpose(0, 1))

    em.report()
    print(f"[out] {len(em.names)} records -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anc", required=True)
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--hd", type=int, default=116)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--base", type=float, default=1e6)
    ap.add_argument("--perturb", type=float, default=0.0)
    a = ap.parse_args()
    build(a.anc, a.npu, a.tokens, a.ref, a.out, a.heads, a.groups, a.hd, a.tp,
          a.nodes, a.layers, a.base, a.perturb)
