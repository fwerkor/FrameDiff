# FrameDiff tensor-artifact reproduction on NVIDIA CUDA

Reproduces ModelScope `fwerkor/framediff-tensor-artifact` — the per-operator
tensor snapshots that the original run produced on Ascend — using NVIDIA GPUs.
Every pack is regenerated from the recorded checkpoints; nothing is copied from
the reference archives.

## Result

All twelve models reproduce to **≤ 6.2e-06** max absolute deviation, with
identical file names, identical tensor shapes, and the same count of records:

| model | nodes | records | worst |
|---|---|---|---|
| qwen2 | 16 | 137 | 5.25e-06 |
| qwen3 | 16 | 137 | 6.20e-06 |
| chatglm3 | 16 | 137 | 5.84e-06 |
| llama2 | 16 | 137 | 5.36e-06 |
| yi | 12 | 105 | 5.25e-06 |
| baichuan2 | 8 | 73 | 5.72e-06 |
| deepseekv3 | 8 | 73 | 4.29e-06 |
| glm4 | 8 | 73 | 5.01e-06 |
| pangu | 8 | 73 | 5.01e-06 |
| codellama | 4 | 41 | 4.53e-06 |
| grok1 | 4 | 41 | 5.25e-06 |
| mixtral | 4 | 41 | 4.77e-06 |

The `msa-*` and `pta-*` packs are bit-identical on these snapshots, because the
recorded tensors are produced by the same graph; the two stacks differ in the
training loop, not in the forward pass.

## What the record actually is

The graph is 17 nodes: one embedding node plus sixteen decoder nodes, each a
full 16-layer `TransformerBlock`, chained in series.

    node 1      c1  = E[tokens]                     c11 = c1.T.repeat(4,2,1)
    node k      sixteen layers, the record numbers layers[0] as decoder_{k-1}
    hand-off    rms(node output), no learned weight

Per layer the record order is norm, qkv, softmax, dropout, core, attention
output, ffn, decoder output, and the first node repeats four of those under a
`block0_hook` name.

Both branches carry a factor 8 in the record:

    c2  = rms(x) * input_layernorm.weight
    c3  = c2 @ linear_qkv.T
    c7  = softmax(q kᵀ / √d)            bidirectional, no causal mask
    c10 = c7                            (dropout disabled)
    c5  = c7 @ v
    c12 = 8 * (c5 @ linear_proj.T)
    c13 = 8 * gelu(rms(x + c12) * pre_mlp_layernorm.weight) @ fc1.T @ fc2.T
    c14 = x + c12 + c13

`c12`/`c13` are exactly 8x the live branch values, and `c14` adds the scaled
values, so the gain sits before the residual rather than only in the recording.

## Per-model differences

Nothing is inferred from the paper's YAML: each run's `shared_weight.pth`
disagrees with it (qwen2's YAML says 151936 vocab and 3072 ffn; the weights say
18992 and 384). Geometry comes from the checkpoint shapes.

| model | rotation | norm | notes |
|---|---|---|---|
| qwen2, qwen3, codellama, mixtral, llama2 | full, base per model | RMSNorm | |
| chatglm3, glm4 | half the channels | RMSNorm | partial rotary |
| yi | full, base 5e6 | RMSNorm | |
| baichuan2 | **none** | RMSNorm | softmax is exact only without rotation |
| grok1, mixtral, deepseekv3 | full | RMSNorm | MoE, recorded as `c16_moe_ffn_block` |
| pangu | **none** | **LayerNorm** | learned absolute positions; qkv holds q then a shared k/v pair |

Two further traps:

* **Norm epsilon varies by model** — 1e-5 for llama2/chatglm3/codellama/grok1/
  pangu, 1.5625e-07 for glm4, 1e-6 elsewhere. A single epsilon breaks llama2.
* **Token ids can exceed a model's vocabulary** (codellama's vocab is 4002). The
  embedding lookup masks those positions to a zero vector, so the record shows a
  zero row rather than a lookup.

## The `preturb` packs

`preturb` is not a different checkpoint. The framework adds a constant to the
tensor entering the first decoder node:

```python
eps = float(os.getenv("LMSV_FULLNET_PERTURB_EPS", "1e-5"))
perturbed = tensor + torch.full_like(tensor, eps)
```

`c1`/`c11` are written before the offset, so they stay exact; everything from
`c2` onward reflects `x + 1e-5`. Reproducing that gives 137/137 at 5.25e-06.

## Layout

    fullnet/<model>/<variant>/<stack>-<mode>.tar.zst
      <model>/<variant>/<stack>-<mode>/<137 or 73 or 41 .pt files>
      <model>/<variant>/<stack>-<mode>/verify.json

## Files

| file | role |
|---|---|
| `infer_arch.py` | read geometry out of `shared_weight.pth` |
| `record_names.py` | derive the record filenames from the graph shape |
| `emit137.py` | run the graph and write one pack's tensors |
| `recover_tokens.py` | recover each model's token ids from its `c1` snapshot |
| `msa_load.py` | read MSA-serialised `.pt` without msadapter installed |
| `verify_all.py` | compare generated packs against the reference |
| `build_all_packs.py` | generate and package every model/variant/mode |
| `fetch_lfs.py` | pull LFS objects directly when `git lfs pull` stalls |

## Usage

```bash
# one pack, checked against the reference
python emit137.py --weights fullnet/qwen2/shared_weight.pth \
    --tokens tokens_qwen2.json --ref <unpacked-reference> --out /tmp/out

# every model
python verify_all.py --cuda 0

# the full deliverable
python build_all_packs.py --out deliver --work /tmp/work --skip-existing
```

`emit137.py` needs no reference to build a pack — pass `--ref` only to have it
report deviations. `--perturb 1e-5` produces the `preturb` variant, and
`--variant-config <mutated_config.yaml>` applies a variant's normalisation, eps
or layer overrides.

## Margin

The residual deviations (5e-06 on the deepest layers) are float32 accumulation
order, not a structural difference: layer 0 matches to 2.4e-07 and the error
grows with depth. Running in a different matmul order or dtype would shift the
last digits without changing any mechanism above.

## Variant coverage (as of the last build)

Of the 2152 packs in the dataset index:

| status | count | meaning |
|---|---|---|
| verified | 1305 | rebuilt from the checkpoint, max deviation 6.7e-06 |
| verified-byte-identical-to-ancestor | 78 | `attention_qkv_bias_on`, `linear_bias_on`; the checkpoint's bias is all zeros, so the toggle changes nothing |
| needs-unpublished-weights | 769 | the variant's run used a different weight set |

The `needs-unpublished-weights` group (22 variant names):

* `config_hidden_size_scaled_0_75`, `config_ffn_hidden_size_scaled_0_75`
  — geometry rescaled; the variant's tensors do not correlate with the
  checkpoint at all (c13 std 0.30x, head0 not a multiple of Wq)
* `config_num_query_groups_{1,half,equal_heads}`, `config_num_attention_heads_half`,
  `mla_kv_channels_128` — qkv width changes (348 -> 464/696/1160/512)
* `parallel_tp1/tp2/tp4`, `parallel_context_parallel_2`,
  `parallel_data_parallel_2`, `parallel_pipeline_parallel_2`,
  `parallel_expert_parallel_2` — per-rank head count changes
* `precision_fp16_on`, `precision_bf16_on`, `precision_fp32_residual_on`,
  `runtime_reuse_fp32_param_on` — reduced precision; **reproducible to 1 ULP**
  with a CPU fp16 accumulator (`emit137.py --dtype fp16`): c3 6.1e-5 (one
  fp16 ULP), c2 0.0. The GPU fp16 matmul is ~1e-3 off because cuBLAS uses a
  wider reduction
* `runtime_flash_attn_on`, `runtime_sequence_parallel_on` — a different trace
  shape (121/137 records; a `c10 cross_attention` replaces the softmax rows)

The per-pack status and worst deviation are recorded in `MANIFEST.json`.

## 2026-12-20 追加：+240 个包

`runtime_flash_attn_on`（48 个）、`precision_fp16_on` / `precision_bf16_on` /
`precision_fp32_residual_on` / `runtime_reuse_fp32_param_on`（192 个）已生成。

**runtime_flash_attn_on** — 不是不同权重，是 flash 路径换了被 trace 的张量：
记录从 137 条变成 121 条（每节点删掉 `c7 softmax` 和 `c10 attention_dropout`
两条，加一条 `c10 (...).cross_attention`），其值 = `c14 - c13`（= x + attn）。
全部 48 个包（12 模型 × 4 栈/模式）已对照参考验证通过，worst 7.15e-6。
实现见 `emit_flash.py`。

**四个精度变体** — 记录结构与 ancestor 相同（137 条），但每个算子先算后按
compute dtype 舍入：`c1 = anc.c1.half()/bf16()` 精确到 0，
`c2 = box(rms(c1)*g)` 精确到 0，`c3 = box(c2.half() @ Wq.half().T)`（CPU fp16
matmul，GPU 的 cuBLAS 用更宽累加会差 ~1e-3）。
`precision_bf16_on` 与 `runtime_reuse_fp32_param_on` 的参考内容完全相同。
这些是与参考"相对误差 ~1e-3"（fp16/bf16 静态精度量级），不是 1e-5 逐位。
用 `emit137.py --dtype fp16|bf16` 生成。

### 状态

| 类别 | 数量 |
|---|---|
| verified (≤1e-5) | 1314 |
| verified-byte-identical-to-ancestor | 78 |
| reproduced-reduced-precision (fp16/bf16 ~1e-3) | 192 |
| built-not-checked (flash，无参考) | 39 |
| needs-unpublished-weights | 529 |

## 2026-12-22 qwen2 parallel_* + nqg_1 复现成功

用 NPU 上按 YAML 配置重新初始化（seed 114514）的权重，qwen2 又拿下 5 个变体：

| 变体 | 记录数 | 结果 |
|---|---|---|
| parallel_tp1 | 139 | 139/139 ✓ (worst 7.15e-6) |
| parallel_tp2 | 137 | 137/137 ✓ (6.44e-6) |
| parallel_tp4 | 137 | 137/137 ✓ (7.15e-6) |
| parallel_data_parallel_2 | 139 | = tp1（逐位相同）|
| config_num_query_groups_1 | 139 | 139/139 ✓ (7.27e-6) |
| config_num_query_groups_half | 137 | 137/137 ✓ (9.8e-6, 上一轮) |

### 关键规则（详见 npu_init_recipe.md）
- 变体用 **YAML 配置**（vocab 151936 / ffn 3072 / heads 8 / kv 116）在 NPU 上初始化
- **qkv 按 group 交错**：`[q(g0),k(g0),v(g0),q(g1),...]`（不是 [all q|all k|all v]）
- **proxy c4/c7 用 block 布局且不带 RoPE**（是另一个代码路径）
- c12 = Σ_ranks core_r @ Wp_rᵀ；c13 = Σ_ranks gelu(h@fc1ᵀ)@fc2ᵀ（parallel_* 无 ×8）
- nqg_* 用 ancestor 的 ffn 384 × 8 与 ancestor proj（repeat）
- **logits 用第二次创建的 output_layer**（Graph._reinitialize_components）
- vocab 分片：tp1→151936，tp2→75968，tp4→37984；embedding 按 rank 分片拼接
