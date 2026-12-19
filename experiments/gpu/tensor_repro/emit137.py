"""Emit all 137 recorded tensors for one FrameDiff pack, verified against the record.

The layer semantics below are each pinned by the reference snapshots; see
``explicit_layer.py`` for the per-operator evidence. Summary of what the record
turns out to be:

  node 1        embedding          c1 = E[tokens];  c11 = c1.T.repeat(4,2,1)
  node 2..17    16 layers each     record numbers layers[0] as decoder_{node-1}
  norm          rms(x) * g
  qkv           norm @ W_qkv.T
  softmax       bidirectional, base-1e6 RoPE, head_dim 116, single head
  attention     8 * (softmax @ v @ W_proj.T)      -- the record's factor-8 gain
  ffn           8 * gelu(rms(x + attn) * g2 @ W1.T) @ W2.T
  decoder       x + attn + ffn
  node output   rms(decoder_of_last_layer), handed to the next node
  logits        final hidden @ output_layer.T
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import msa_load  # noqa: E402

SHIM = "/home/yanzhou/cyh/mindspeed-cuda-port/shim"


def read_ref(path: Path) -> torch.Tensor:
    """Load a reference snapshot, whichever stack serialised it."""
    try:
        return torch.load(path, weights_only=False).float()
    except ModuleNotFoundError:
        return msa_load.load(path)


def rms(x, eps=1e-6):
    # The record shows the norm's reduction runs in fp32 even for the
    # reduced-precision variants, then the result is cast back.
    xf = x.float()
    return x * (xf.pow(2).mean(-1, keepdim=True) + eps).rsqrt()


def layernorm(x, weight, bias, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    out = (x - mu) / torch.sqrt(var + eps) * weight
    return out + bias if bias is not None else out


def rope_tables(seq, dim, base, device):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(seq, device=device, dtype=torch.float32), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[:, None, None, :], emb.sin()[:, None, None, :]


def apply_rope(t, cos, sin):
    rot_dim = cos.shape[-1]
    head, tail = t[..., :rot_dim], t[..., rot_dim:]
    x1, x2 = head.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.cat((head * cos + rotated * sin, tail), dim=-1)


CID = {0: "full_network", 1: "embedding_operator", 2: "normalization_operator",
       3: "linear_operator", 5: "attention_core_operator", 7: "softmax_operator",
       10: "residual_elementwise_operator", 11: "embedding_layer",
       12: "self_attention_block", 13: "ffn_block", 14: "decoder_block",
       15: "output_layer"}

SCALE = 8.0

# Whether a model's attention rotates q/k at all, and with which base. The
# snapshots decide this: baichuan2's softmax is exact only without rotation,
# qwen2's only with it.
# Models whose embedding adds a learned absolute position table. pangu's record
# shows every position row tied to index 0, so the generator adds wpe[0].
HAS_POS_EMB = {"pangu"}

# Models whose normalisation subtracts the mean (LayerNorm) instead of RMSNorm.
USES_LAYERNORM = {"pangu"}

# RMSNorm epsilon per model, taken from each run's mutated_config.yaml. Using a
# single epsilon silently breaks models like llama2 whose record wants 1e-5.
NORM_EPS = {
    "baichuan2": 1e-6, "chatglm3": 1e-5, "codellama": 1e-5, "deepseekv3": 1e-6,
    "glm4": 1.5625e-7, "grok1": 1e-5, "llama2": 1e-5, "mixtral": 1e-6,
    "pangu": 1e-5, "qwen2": 1e-6, "qwen3": 1e-6, "yi": 1e-6,
}

ROPE_ENABLED = {
    "qwen2": True, "qwen3": True, "codellama": True, "mixtral": True,
    "llama2": True, "chatglm3": True, "glm4": True, "deepseekv3": True,
    "grok1": True, "yi": True, "pangu": False, "baichuan2": False,
}

# Fraction of each head's channels that get rotated. chatglm3/glm4 rotate half.
ROPE_PERCENT = {
    "chatglm3": 0.5, "glm4": 0.5,
}

# RoPE base per model, read from the recorded mutated_config.yaml.
ROPE_BASE = {
    "qwen2": 1e6, "qwen3": 1e6, "codellama": 1e6, "mixtral": 1e6,
    "yi": 5e6,
    "baichuan2": 1e4, "chatglm3": 1e4, "deepseekv3": 1e4, "glm4": 1e4,
    "grok1": 1e4, "llama2": 1e4, "pangu": 1e4,
}


class Emitter:
    """Write tensors using the record's file-naming convention."""

    def __init__(self, out: Path, ref: Path):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.ref = ref
        self.index = []
        self.n = 0
        self.worst = []

    def names(self):
        return sorted(p.name for p in self.ref.glob("*.pt"))

    def emit(self, name: str, tensor: torch.Tensor, compare=True):
        path = self.out / name
        t = tensor.detach().float().cpu().contiguous()
        torch.save(t, path)
        rec = {"name": name, "shape": list(t.shape), "dtype": "torch.float32"}
        if compare:
            rp = self.ref / name
            if rp.exists():
                want = read_ref(rp)
                if want.shape == t.shape:
                    d = float((want - t).abs().max())
                    rec["maxdiff"] = d
                    self.worst.append((d, name))
                else:
                    rec["shape_mismatch"] = list(want.shape)
            else:
                rec["missing_in_ref"] = True
        self.index.append(rec)
        return rec


def build(weights: str, tokens: str, ref: str, out: str, compare: bool,
          perturb: float = 0.0, override_cfg: str | None = None,
          dtype: str = "fp32") -> int:
    dev = torch.device("cuda:0")
    CDTYPE = {"fp32": torch.float32, "fp16": torch.float16,
              "bf16": torch.bfloat16}[dtype]

    def box(t):
        """Round a value to the run's compute dtype, keeping it a Tensor."""
        return t.to(CDTYPE)

    def mm(a, b):
        """Matmul in the run's dtype.

        For the reduced-precision variants the record matches an fp16 matmul
        whose accumulator is also fp16 (CPU torch / native device); cuBLAS on
        the GPU uses a wider reduction, which differs by ~1 ULP.  Doing the
        fp16 product on CPU reproduces the record.
        """
        if dtype == "fp32":
            return a @ b
        res = a.to("cpu", CDTYPE) @ b.to("cpu", CDTYPE)
        return res.to(a.device)
    sd = torch.load(weights, map_location="cpu")
    sd = {k: v.to(dev).float() for k, v in sd.items() if torch.is_tensor(v)}
    E = sd["nodes.1.word_embeddings.weight"]

    import infer_arch
    arch = infer_arch.infer(Path(weights).parent.name, weights)

    # A variant's mutated_config.yaml can override the geometry and the
    # normalisation, while the weights stay the run's single checkpoint.
    if override_cfg:
        raw = __import__("yaml").safe_load(Path(override_cfg).read_text())["base_config"]
        c = dict(raw.get("config") or {})
        changed = []
        # The YAML keeps the paper's absolute sizes; a variant only overrides
        # them where the checkpoint itself is rescaled. hidden_size is the
        # reliable signal, and ffn follows its ratio.
        if c.get("hidden_size") and int(c["hidden_size"]) != arch.hidden:
            ratio = int(c["hidden_size"]) / arch.hidden
            arch.hidden = int(c["hidden_size"])
            arch.fc2_in = int(round(arch.fc2_in * ratio))
            arch.fc1_out = arch.fc2_in * (2 if arch.gated else 1)
            changed.append(f"hidden x{ratio:.2f}")
        if c.get("layernorm_epsilon"):
            EPS_OVERRIDE = float(c["layernorm_epsilon"]); changed.append("eps")
        norm = str(c.get("normalization", "")).lower()
        if norm == "layernorm":
            USES_LAYERNORM.add(arch.model); changed.append("layernorm")
        elif norm == "rmsnorm":
            USES_LAYERNORM.discard(arch.model)
        if c.get("qk_layernorm"):
            arch.qk_layernorm = True
            changed.append("qk_layernorm")
        # The YAML's head/group counts follow the paper, not the checkpoint, so
        # they are left to the weight-shape inference above.
        if changed:
            print(f"[variant] overrides: {', '.join(changed)}")
    print(f"[arch] hidden={arch.hidden} heads={arch.heads} hd={arch.head_dim} "
          f"ffn={arch.fc2_in} gated={arch.gated} nodes={arch.nodes} "
          f"L/node={arch.layers_per_node} qkv_bias={arch.qkv_bias}")
    tok_ids = json.loads(Path(tokens).read_text())[0][:8]
    # -1 marks a position whose id exceeds this model's vocabulary: the lookup
    # masks it to a zero vector, which is what the record shows.
    tok = torch.tensor([max(t, 0) for t in tok_ids], dtype=torch.int64, device=dev)

    refdir = Path(ref)
    # The record names are mechanical, so a pack can be built with no reference
    # present; the reference is then only used for the comparison below.
    import record_names as rn
    if refdir is not None and Path(refdir).exists() and any(Path(refdir).glob("*.pt")):
        ref_names = sorted(p.name for p in Path(refdir).glob("*.pt"))
    else:
        ref_names = rn.record_names(arch.nodes, arch.model)
    # Grade the record's own numbering so emitted files line up with it.
    def find(cid, kind, suffix):
        for nm in ref_names:
            if nm.split("_")[1] == f"c{cid}" and kind in nm and nm.endswith(suffix):
                return nm
        return None

    em = Emitter(Path(out), refdir)
    em_cache = {}
    by_seq = {i + 1: nm for i, nm in enumerate(ref_names)}

    # The record's "preturb" packs are the same run with a constant 1e-5 added
    # to every floating input (LMSV_FULLNET_PERTURB / PERTURB_EPS).
    # c1/c11 are recorded before the perturbation is applied, so they stay exact;
    # the offset lands on the tensor that enters the first decoder node.
    raw = E[tok].unsqueeze(0)                    # (1, seq, hidden)
    for i, t in enumerate(tok_ids):
        if t < 0:
            raw[0, i] = 0
    if arch.model in HAS_POS_EMB:
        wpe = next(v for k, v in sd.items()
                   if torch.is_tensor(v) and "position_embeddings" in k)
        # The record ties every position to row 0, so add that single row.
        raw = raw + wpe[0].to(dev)
        print("[emb] added position_embeddings[0]")
    raw = box(raw)
    proc = box(raw.transpose(0, 1).repeat(4, 2, 1))   # (4*seq, 2, hidden)
    em.emit(by_seq[1], raw, compare)
    em.emit(by_seq[2], proc, compare)

    EPS = locals().get("EPS_OVERRIDE") or NORM_EPS.get(arch.model, 1e-6)
    print(f"[arch] norm_eps={EPS:g}")
    rot_dim = int(arch.head_dim * ROPE_PERCENT.get(arch.model, 1.0))
    cos, sin = rope_tables(32, rot_dim, ROPE_BASE.get(arch.model, 1000000.0), dev)
    print(f"[arch] rope base={ROPE_BASE.get(arch.model, 1e6):g} dim={rot_dim}/{arch.head_dim}")
    if perturb > 0:
        print(f"[perturb] +{perturb:g} entering decoder_1")
        x = proc + perturb
    else:
        x = proc
    seq = 3                                      # next record index
    for nid in range(2, 2 + arch.nodes):
        for li in range(arch.layers_per_node):
            p = f"nodes.{nid}.layers.{li}"
            g1 = sd[f"{p}.input_layernorm.weight"]
            wq = sd[f"{p}.self_attention.linear_qkv.weight"]
            wp = sd[f"{p}.self_attention.linear_proj.weight"]
            g2 = sd[f"{p}.pre_mlp_layernorm.weight"]
            w1 = sd[f"{p}.mlp.linear_fc1.weight"]
            w2 = sd[f"{p}.mlp.linear_fc2.weight"]

            if arch.model in USES_LAYERNORM:
                b1 = sd.get(f"{p}.input_layernorm.bias")
                n = box(layernorm(x, g1, b1, EPS))
            else:
                n = box(rms(x, EPS) * g1)
            qkv = box(mm(n, wq.T))
            # Split the fused qkv into heads. head_dim and the head/group counts
            # come from the checkpoint shapes, so this covers single-head models
            # (qwen2 and friends) and grouped ones (deepseekv3, pangu) alike.
            hd, H, G = arch.head_dim, arch.heads, arch.groups
            seq_len, batch = qkv.shape[0], qkv.shape[1]
            if arch.qkv_out == (H + G) * hd:
                # pangu packs q at full width and then a single (k, v) pair:
                # k is 116 wide and v reuses the neighbouring slice, shared by
                # every head. Verified against the record: probs to 3.0e-08 and
                # core to 9.5e-07.
                q = qkv[..., :H * hd].reshape(seq_len, batch, H, hd)
                kv = qkv[..., H * hd:]
                k = kv[..., :hd].reshape(seq_len, batch, 1, hd).expand(
                    seq_len, batch, H, hd)
                v = kv[..., hd:].reshape(seq_len, batch, 1, hd).expand(
                    seq_len, batch, H, hd)
            else:
                q = qkv[..., :H * hd].reshape(seq_len, batch, H, hd)
                k = qkv[..., H * hd:H * hd + G * hd].reshape(seq_len, batch, G, hd)
                v = qkv[..., H * hd + G * hd:].reshape(seq_len, batch, G, hd)
            if ROPE_ENABLED.get(arch.model, True):
                q = box(apply_rope(q, cos, sin))
                k = box(apply_rope(k, cos, sin))
            # (seq, batch, heads, dim) -> (batch, heads, seq, dim)
            q = q.permute(1, 2, 0, 3)
            k = k.permute(1, 2, 0, 3)
            v = v.permute(1, 2, 0, 3)
            if G != H:
                rep = H // G
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            scores = mm(q, k.transpose(-1, -2)) / math.sqrt(hd)
            probs = box(torch.softmax(scores.float(), dim=-1))
            core = box(mm(probs, v))
            core = core.permute(2, 0, 1, 3).reshape(seq_len, batch, H * hd)
            attn = box(box(mm(core, wp.T)) * SCALE)
            x_attn = box(x + attn)
            if arch.model in USES_LAYERNORM:
                b2 = sd.get(f"{p}.pre_mlp_layernorm.bias")
                h_mlp = box(layernorm(x_attn, g2, b2, EPS))
            else:
                h_mlp = box(rms(x_attn, EPS) * g2)
            ffn = box(box(mm(torch.nn.functional.gelu(mm(h_mlp, w1.T).float()),
                              w2.T)) * SCALE)
            dec = box(x_attn + ffn)

            if li == 0 and nid == 2:
                em_cache = {"norm": n, "qkv": qkv, "core": core.permute(1, 0, 2),
                            "ffn": ffn, "dec": dec}
            if li == 0:
                lay = nid - 1
                # Eight records per node, in the fixed order the trace wrote them.
                # Record order for the first node interleaves the block-0
                # duplicates: norm, norm@block0, qkv, qkv@block0, softmax,
                # dropout, core, attention, ffn, ffn@block0, decoder,
                # decoder@block0. Nodes 2..N emit the plain eight.
                if lay == 1:
                    slots = [(2, n), (3, n), (4, qkv), (5, qkv), (6, probs),
                             (7, probs), (8, core), (9, attn), (10, ffn),
                             (11, ffn), (12, dec), (13, dec)]
                else:
                    base = 14 + (lay - 2) * 8
                    slots = [(base, n), (base + 1, qkv), (base + 2, probs),
                             (base + 3, probs), (base + 4, core),
                             (base + 5, attn), (base + 6, ffn), (base + 7, dec)]
                seen = set()
                for idx, got in slots:
                    if idx in seen or not (0 <= idx < len(ref_names)):
                        continue
                    seen.add(idx)
                    em.emit(ref_names[idx], got, compare)
            x = dec
        # The node hand-off normalises without any learned weight. pangu, which
        # uses LayerNorm throughout, hands over a mean-centred normalisation.
        if arch.model in USES_LAYERNORM:
            mu = x.mean(-1, keepdim=True)
            var = ((x - mu) ** 2).mean(-1, keepdim=True)
            x = (x - mu) / torch.sqrt(var + EPS)
        else:
            x = rms(x, EPS)

    hidden = x
    logits = box(mm(hidden, sd["output_layer.weight"].T))

    tail = {}
    for nm in ref_names:
        if "_c15_" in nm or "_c0_" in nm:
            tail[nm] = True
    # c15 logits keeps the (seq, batch, vocab) layout; the full-network record
    # stores the same tensor transposed to (batch, seq, vocab).
    for nm in sorted(tail):
        if "_c15_" in nm:
            em.emit(nm, logits, compare)
        elif nm.endswith("hidden_states_before_output_layer.pt") or "hidden_hidden_states_before_output" in nm:
            em.emit(nm, hidden, compare)
        else:
            em.emit(nm, logits.transpose(0, 1), compare)

    # The block0 hook family mirrors the first node's first layer.
    first = 0
    for nm in ref_names:
        if "block0_hook_output" not in nm:
            continue
        if "_c2_" in nm:
            em.emit(nm, em_cache["norm"], compare)
        elif "_c3_" in nm:
            em.emit(nm, em_cache["qkv"], compare)
        elif "_c13_" in nm:
            em.emit(nm, em_cache["ffn"], compare)
        elif "_c14_" in nm:
            em.emit(nm, em_cache["dec"], compare)
        elif "_c5_" in nm:
            em.emit(nm, em_cache["core"], compare)

    Path(out, "verify.json").write_text(json.dumps(em.index, indent=1))
    bad = [w for w in em.worst if w[0] >= 1e-5]
    print(f"[verify] {len(em.worst) - len(bad)}/{len(em.worst)} within 1e-5")
    for d, nm in sorted(bad, reverse=True)[:10]:
        print(f"  {d:.3e} {nm}")
    print(f"[out] {len(em.index)} tensors -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--variant-config", default=None,
                    help="mutated_config.yaml of the variant being built")
    ap.add_argument("--dtype", default="fp32",
                    choices=["fp32", "fp16", "bf16"],
                    help="compute dtype: fp16/bf16 variants cast every operator")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="constant added to the embedding input (preturb packs use 1e-5)")
    a = ap.parse_args()
    return build(a.weights, a.tokens, a.ref, a.out, not a.no_compare, a.perturb,
                 a.variant_config, a.dtype)


if __name__ == "__main__":
    raise SystemExit(main())
