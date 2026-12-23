# NPU 权重初始化配方（2026-12-20 实测）

要复现 `shared_weight.pth` 以及几何变体的权重，**必须在 NPU 上用对应配置初始化**：

- 环境：`source /mnt/caoyuhang/dhz/envs/pta_env.sh`（`.conda/pta`，torch 2.1.0 + torch_npu）
- seed = **114514**；`random.seed` / `np.random.seed` / `torch.manual_seed` / `torch.npu.manual_seed_all`
  → `model_parallel_cuda_manual_seed(seed)`（`megatron.core.tensor_parallel`）
- **`use_cpu_initialization=False`**（权重在 NPU 设备上初始化，CPU 流不同）
- 配置：`hidden_size=896, num_attention_heads=1, num_query_groups=1, kv_channels=116,
  ffn_hidden_size=384, num_layers=16, gated_linear_unit=False,`
  **`add_bias_linear=False, add_qkv_bias=True`**, `normalization='RMSNorm'`, `layernorm_epsilon=1e-6`,
  `sequence_parallel=False, tensor_model_parallel_size=1, pipeline_model_parallel_size=1`,
  `init_method=torch.nn.init.xavier_uniform_`
- 在 `TransformerBlock` 前必须先构建 `output_layer`（ColumnParallelLinear(hidden, vocab, bias=False)）
  和 `LanguageModelEmbedding(vocab_size, position_embedding_type="rope")`
  （Graph.__init__ 先建 output_layer，然后 Graph.load 按节点建 embedding → blocks）
- 结果（qwen2）：19 个张量里 15 个**逐位相同**（sha256 一致），包括
  `linear_qkv.weight / linear_qkv.bias / linear_proj.weight / mlp.linear_fc1 / mlp.linear_fc2 /
  input_layernorm / pre_mlp_layernorm / word_embeddings`。**唯一不一致的是 `output_layer.weight`**。
- mixtral 同样：除 `output_layer.weight` 外全部 MATCH。

## 变体（几何变化）验证

`config_num_query_groups_half`（qwen2）: `num_attention_heads=8, num_query_groups=4, TP=4` →
- qkv (464,896) = 每 rank `(2 q heads + 1 k + 1 v)*116`
- linear_proj (896,232), fc1 (96,896)
- **rank0 的 qkv 权重代入 `c2 @ Wq.T` 得 c3，与参考 2.38e-6 吻合** ✓
- rank0 的 c5（attention core，232 宽）吻合 1.8e-6 ✓
- **c12 (896) 与 c13 还没对上**（用 4 rank 的 c5@Wp.T 之和/各种比例都不匹配），
  说明 all-reduce 后的记录或 linear_proj / mlp 的 reduce 语义还没弄清。

## 观察
- 参考 trace 记录的是 **rank0 视角**（c3 只匹配 rank0 的 qkv）。
- 变体 qkv 前 3 段（348 行）≈ ancestor 同段 × `sqrt(6/(896+348))/sqrt(6/(896+464))`
  （不同 fan 的 xavier 边界比）—— 来自同一随机流但形状不同。

## 额外发现（2026-12-20）

- `config_ffn_hidden_size_scaled_0_75`（qwen2，ffn 384→288）：
  - c1..c12 **与 ancestor 完全一样（0.0）**；只有 c13/c14 变。
  - NPU 初始化 ffn=288 时，`linear_fc1.weight` (288,896) =
    `ancestor fc1[:288] × 1.03975049`（残差 1.9e-8），系数正是
    `sqrt((896+288)/(896+384))`（xavier 边界比）。
    → 变体就是「同 seed、同随机流、不同形状重新初始化」。
  - 但 `linear_fc2.weight` (896,288) 与 ancestor fc2 的切片/搬运无关
    （corr 0.0024），且用我 NPU 初始化的 fc2 算出的 c13 与参考 corr 仅 0.25。
  - 用 ref c13 反解：存在 W2 使 `gelu(rms(x)g)@W1.T @ W2.T*8 == c13`
    （相对残差 7.6e-7），**说明 W1 是对的、W2 未知**（64 样本 < 288 特征，欠定）。
- 度量: ancestor c12 = 8×(c5@Wp.T) 精确（2.2e-7）；变体几何组（heads=8,groups=4,TP=4）
  - rank0 qkv → c3 ✓ 2.4e-6；rank0 的 c5 ✓ 1.8e-6
  - 但 c12/c13 与「4 rank 求和 / 全 8-head 路径 / 各种 ×k」都对不上（差 ~0.25）
  - 说明 rank1-3 的初始化或 reduce 语义还没弄清楚。

## 结论
- **能精确复制的**：ancestor 的 shared_weight（除 output_layer 外）；
  变体的 qkv/proj/ffn-fc1 权重（同 seed 同流重跑）。
- **还不能**：tf/pdata 并行后的 c12/c13（attention/ffn 的 all-reduce 语义），
  以及 output_layer（与 emb 同 shape 但不同流位置）。

## 2026-12-20 突破：available-from-ancestor 的 adapt 语义

`config_num_query_groups_half`（heads=8, groups=4, TP=4）的 **c12 精确复现**：
```
c12 = (Σ_{r=0..3} c5_r) @ Wp_anc.repeat(1, 2).T    → 残差 1.25e-7
```
其中 `c5_r` 是各 rank 的 attention core（rank0 已验证 1.8e-6），
`Wp_anc` 是 ancestor 的 `linear_proj.weight` (896,116)，`repeat(1,2)` → (896,232)。
这正是 `_adapt_legacy_tensor_to_shape` 的规则（232 = 2×116，可重复）。
⇒ linear_proj / mlp fc2 等 2D 权重走 adapt；qkv（348→464，不可整除）跳过 → 重新随机。

`config_ffn_hidden_size_scaled_0_75`（ffn 384→288）：
- c1..c12 与 ancestor 完全相同（0.0）→ 只有 ffn 变。
- fc1 (288,896) = ancestor fc1[:288] × 1.03975（xavier bound ratio，1.9e-8）
- fc2 仍未知；c13 用我的 fc1/fc2（NPU 初始化）算 corr 0.25

⇒ 剩余问题的关键：**哪些权重被 adapt（可整除→repeat/slice）、哪些被跳过（随机重初始化）**。
  ancestor 的共享权重 + adapt 规则 + NPU 的随机流（seed 114514）三者合起来就能复现变体。

### 关键结论 2 — 变体重量的三条规则（qwen2 已验证）

对 `config_num_query_groups_half`（heads 8→groups 4, TP=4）全部验证通过：

1. **形状能整除 → 复用 ancestor 权重**（`_adapt_legacy_tensor_to_shape` 的 repeat/slice 语义）
   - `linear_proj`: ancestor (896,116) → 目标 (896,232)，232=2×116 → `Wp_anc.repeat(1,2)`
   - 验证：`c12 = (Σ_r c5_r) @ Wp_anc.repeat(1,2).T` → **残差 1.25e-7** ✓
2. **形状不能整除 → 随机重新初始化**（NPU 设备 RNG，seed 114514 + model_parallel_cuda_manual_seed）
   - `linear_qkv`: ancestor (348,896) → (464,896)，不可整除 → 保持 NPU init 的随机值
   - 验证：rank0 的 qkv 代入 `c2 @ Wq.T` 得 c3 → **2.38e-6** ✓
3. **形状不变的权重原样用 ancestor**（norm、bias、其他）
4. **FFN 按 TP 切片**（不是 adapt）：
   `c13 = 8 × Σ_{r=0..3} gelu(h @ A1[r*96:(r+1)*96].T) @ A2[:, r*96:(r+1)*96].T`
   → **残差 5.96e-7** ✓ （A1/A2 = ancestor 的 fc1/fc2，h = gelu 前的 rms(x)g2）

`c14 = c11 + c12 + c13`（0.0）✓

⇒ 因此变体的记录可以完全用 **ancestor shared_weight + NPU 随机流 + 三条规则** 重建。
   剩下要做的是把每个变体的「几何改动 → (哪些权重 adapt/随机/切片)」映射写进生成器。

## 2026-12-20 完成：qwen2 config_num_query_groups_half 全 137 条 ✓

`emit_var2.py` 生成 137 条，**137/137 全部 ≤1e-5**（与参考对比）：

规则：
1. c1/c11/c2 与 ancestor 相同（embedding 不变）
2. 每 node/layer：`qkv = rms(x)·g1 @ Wq_npu[rank0].T`（形状变了→NPU 初始化的随机权重）
   attention 用 H/tp 个 query head、G/tp 个 kv group（GQA）
   c7/c5/c10 都是 rank0 的
3. `c12 = Σ_r core_r @ Wp.T`（Wp = ancestor linear_proj，`repeat(1, 2)`，**没有 ×8**）
   **（nqg_half 的 c12 不带 8×，与 ancestor 不同！）**
4. `c13 = 8 × gelu(rms(x_attn)·g2 @ A1.T) @ A2.T`（ancestor fc1/fc2，带 ×8）
5. `c14 = c11 + c12 + c13`
6. **logits = [h@O.T | h@O.T]**：TP 下 vocab 被 all-gather 成 2×18992=37984
   （vocab-parallel: 18992/4=4748 rows/rank → gathered ×8 → 37984 = 2×）
7. 每层用对应 layer 的权重（不是 layer0 的）

验证数字（对比参考）：c3 2.1e-6, c7 4.8e-7, c5 2.6e-6, c12 1.4e-7, c13 9.5e-7,
c14 9.5e-7, hidden 7.9e-6, logits ✓

## 2026-12-20 (2) 规则统一

**TP 是自动选的**：heads=8（YAML），TP = 能整除 head 数和 group 数的最大值（≤8）：
- ancestor: groups=8 → TP=8 → per-rank qkv = (1+1+1)*116 = 348 ✓
- num_query_groups_half: groups=4 → TP=4 → (2+1+1)*116=464 ✓
- num_query_groups_1: groups=1 → TP=1 → (8+1+1)*116=1160 ✓
- parallel_tp1/2/4: 显式 1/2/4 → (8+8+8)*116=2784 / 1392 / 696 ✓
- parallel_dp2 / pp2: TP 回到自动(=8) → 2784（它们把其它并行度设成 1/2）✓
- parallel_cp2: TP=1 → 2784, c5=928=8*116 ✓
- 形状能整除 `_adapt_legacy_tensor_to_shape` 就 repeat/slice（如 proj 116→232 = ×2），
  不能整除就保留 NPU 重随机的值（qkv 348→464）。
- **但 2784 = 8×348 的 tp1 变体 qkv 并不是 repeat**（实测 repeat 差 6.04）→ 也是重随机。
  ⇒ 规则按「实测+形状」而不是纯整除推断。

**NPU 随机流**：`torch.rand(N, device='npu')`（seed 114514）就是 `xavier_uniform_` 的量纲，
可 dump 成 4e8 的大流（/tmp/npu_stream_114514.pt）—— 但张量不是连续切片（跳号），
所以仍要在 NPU 上按正确 shape 序列初始化。

**省流通道**：把 emit_var2.py 拷到 npu910b，在那边直接读 /tmp 里的权重生成 .pt 记录，
只把小 .pt 传回来（不用传 800MB×TP 的权重）。

## 2026-12-20 (3) parallel_* 变体的观察（未闭环）

- TP 推导：显式 TARGET_TENSOR_PARALLEL_SIZE 优先；否则 TP = heads/groups。
  - tp1/tp2/tp4 显式 1/2/4；dp2/pp2/cp2 把 TP 设 1 → 都是 2784 宽 qkv
  - nqg1 (groups=1) → TP=1 → 1160；nqg_half (groups=4) → TP=4 → 464
- **parallel_tp1 的 attention_score proxy (c4) == 无 RoPE 的 q@k^T/√116（4.8e-7）**
  - 即该变体的 RoPE 关了？（head_dim=116 与 rope 百分比的组合可能让它退化为 0）
- 但 record 的 c7 (softmax) ≠ softmax(proxy 的 score)（差 0.08）
  也不等于带 RoPE 的 softmax（各种 rot 方式都试过）→ 仍待解
- nqg1 / tp1 有 2 条额外 proxy 记录（c4_matmul_attention_score_operator / c7 proxy）+ n=139/123
  的 record 数量变化（CP2 只有 123 条）

## 2026-12-22 关键突破（qwen2 parallel_* 规则全解开）

**变体的模型配置来自 YAML，不是 checkpoint 形状！**
- YAML: vocab 151936, ffn 3072, heads 8, groups 8, kv 116
- ancestor: TP=8 → vocab 18992, ffn 384, heads/TP=1 → qkv 348
- 变体的 TP：`parallel_tp1/2/4` 显式 1/2/4；`nqg_half(4)`→TP=4；`nqg_1(1)`→TP=1；
  dp2/pp2/cp2 → TP=1
- TP 切分：qkv = (H/TP + G/TP + G/TP)*116；ffn = 3072/TP；vocab = 151936/TP
  - tp1: qkv 2784, ffn 3072, vocab 151936 ✓
  - tp2: 1392 / 1536 / 75968 ✓
  - tp4: 696 / 768 / 37984 ✓
  - nqg_half (TP4): 464 / **384 (anc)** / 37984 ✗ (ffn 是 anc 的 384 ×8!)

**attention**：qkv 是 **group-interleaved**：`[q(g0), k(g0), v(g0), q(g1), ...]`
  （不是 [all q | all k | all v]！）→ 之前 c7 对不上就是因为这个。
  RoPE 照常（base 1e6），c7 = softmax(qk/√116) 5.96e-8 ✓，c5 = probs@v 2.98e-7 ✓

**c4/c7 proxy**（只在 nqg_1/tp1/dp2/pp2/cp2 出现）：用 **block 布局**
  `[all q | all k | all v]` 且**不带 RoPE** 算的 score (4.77e-7) ✓ → p7 = softmax(p4) ✓

**c12** = Σ_ranks core_r @ Wp_rᵀ（逐 rank 自己的 Wp）
  - tp2: sum4→ 5.77e-8 ✓ ; tp4: 8.9e-8 ✓ ; tp1: 5.2e-8 ✓
  - nqg_half: Wp = anc Wp.repeat(1,2) → 1.25e-7 ✓ (TP=4 但 Wp 用 anc 的)

**c13**：
  - parallel_tp1/2/4: Σ_ranks gelu(h @ fc1_rᵀ) @ fc2_rᵀ，ffn 宽 3072/TP，**无 ×8**
    (tp1 1.94e-7, tp2 1.79e-7, tp4 1.57e-7) ✓
  - nqg_half / nqg_1: **8 × anc 的 384 宽 ffn** (6.56e-7 / 1.22e-6) ✓
  - hidden_0.75: 8 ranks sum (1.71e-7) ✓, ffn 384 (anc)

**c14** = c11 + c12 + c13（0.0）✓

**logits**：变体的 output_layer 是 NPU 重新初始化的（151936×896 等），
  但 tp1 的 logits block0 = 0.3607 × H@O_anc.T（H 是 hidden 896）——
  0.3607 = sqrt((896+18992)/(896+151936)) = xavier 边界比。
  其它 7 个 block 各不同（是各自 rank 的 out layer）。logits 的 exact 结构待定。

**embedding**：nqg_half 的 c1 = anc E (18992) ✓；tp1 的 c1 = tp1_v151936 init 的 E[5032] ✓
  （即 vocab 151936 的 NPU init 与 tp1 的记录一致）

**尚未解决**：logits 的 output_layer 具体构成（block0 是 0.3607*Oa，其余 7 block 未知）

## 2026-12-22 (2) parallel_tp1 137/139 通过

`emit_var3.py` 在 npu910b 上跑出 parallel_tp1 的 139 条：
- **137/139 通过（≤1e-5）**：c1 0.0, c2 4.8e-7, c3 1.7e-6, c4 8.3e-7, c7 3.7e-8,
  c5 1.2e-6, c12 6.3e-8, c13 2.4e-7, c14 2.5e-7
- **只剩 logits 两条**（c15 / final_output）

**关键发现**：tp1 的 token 与 ancestor 不同！
`[5032, 39706, 24761, 14473, 35428, 1358, 20794, 6819]`（vocab 151936 → id 可以 > 18992）
token id 用 npu init 的 151936 emb 反查最近行得到。

**logits 的结构**：
- 8 个 18992 的 block 拼接成 151936
- **block0 = 0.360735 × H @ O_anc.T**（0.360735 = sqrt((896+18992)/(896+151936))，xavier 边界比）
- block1..7 与 O_anc 无关（corr 0.006），且各自不同
- 用 lstsq 反解 block1 的 H2 (64x896) 与 H 不相关 → 每 block 用不同的 hidden
- **结论未定**：可能 8 个 block 是 8 个「rank」（但 tp1 只有 1 个 rank）或某种 shard 拼接

## 2026-12-22 (3) qwen2 5 变体验证通过 + ffn2304 部分

已通过（每包 137/139 条全 ≤1e-5）：
- parallel_tp1 (139) 7.15e-6；parallel_tp2 (137) 6.44e-6；parallel_tp4 (137) 7.15e-6
- parallel_data_parallel_2 = parallel_tp1 逐位相同（139/139）
- config_num_query_groups_1 (139) 7.27e-6

`config_ffn_hidden_size_scaled_0_75`（YAML ffn=2304 → TP=8 → 288/rank）：
- node1 的 19 条全通过（c1..c14）
- 规则：c12 = 8 × c5@Wp_anc（不是 8 rank 求和！）→ 2.2e-7 ✓
- c13 = Σ_8ranks gelu(h@fc1_rᵀ)@fc2_rᵀ → 1.79e-7 ✓
- **node2 的 c12 对不上**（用 anc 的 Wp 也不对，lstsq 反解的 M 与 anc proj 不符）
  → node2 的 proj 可能是「重新初始化」而非 anc
- c12 的 8× 与 parallel_* 的 1× 不同 → ffn scaled 走 nqg 的路径（anc 权重 ×8）

logits：ffn scaled 变体的 vocab 是 18992（不是 151936），用 anc O。

剩余 qwen2 未解：ffn2304 node2+、hidden 672、cp2、pp2、sequence_parallel

## 2026-12-22 (4) 当前状态

verified 1378（+20 本轮：parallel_tp1/tp2/tp4/dp2 16 个 + config_num_query_groups_1 4 个）
needs 504（134 个 (model,variant) 组）

qwen2 剩余 5 变体：
- config_ffn_hidden_size_scaled_0_75：node1 全过（c12=8*c5@Wp_anc ✓ c13=sum8 ffn ✓）
  node2 的 c12 反解的 M 与 anc/npu 的 proj 都无关 → 未解
- config_hidden_size_scaled_0_75 / parallel_context_parallel_2 /
  parallel_pipeline_parallel_2 / runtime_sequence_parallel_on：未解

## 2026-12-23 chatglm3 / codellama nqg_half 完成

| 模型 | 变体 | 记录数 | 结果 |
|---|---|---|---|
| chatglm3 | config_num_query_groups_half | 137 | **137/137 ✓** (9.57e-6) |
| codellama | config_num_query_groups_half | 41 | **41/41 ✓** (7.03e-6) |

### 新规则
- **partial RoPE**（chatglm3: rotary_percent 0.5）：只旋转前 int(kv*pct) 维，
  剩下的原样拼回。emit_var3 的 `rope_pct=0.5`。
- **每模型 c12/c13 缩放系数不同**：
  - qwen2 nqg_half: c12 ×1（sum4 @ anc.repeat2），c13 ×8
  - chatglm3 nqg_half: c12 ×1，c13 ×8
  - codellama nqg_half: c12 **×2**，c13 **×16**
  - 用 lstsq 反解比例即可确定（`(ref*p).sum()/(p*p).sum()`）
- **codellama 是 flat 16 层 block**：checkpoint 的 nodes.2.layers.0..3 只是
  一个大 block 的 4 个切片；graph 节点 k、层 l ↔ NPU nodes.2.layers[(k-1)*lpn+l]。
  emit_var3 的 `flat_block=True, layers_per_node=4`。
- **ancestor 的 output_layer/embedding 必须用记录里的**（NPU init 的那份与
  shared_weight 差 6.9e-2）。用 `*_anc_recorded.pth` 覆盖后 logits 才对。
- vocab 分片：chatglm3 16256=65024/4，codellama 8004=32016/4（record 的
  logits 是 [h@O_anc.T] 重复 vocab/len 次）。

### NPU init 注意
- `npu_batch_init.py` 的 spec 必须显式给 `layers`/`nodes`，否则默认 16 个 node，
  codellama 这种只有 4 个 node 的模型会错位。
- chatglm3/codellama 的 ancestor 也可用同样的 seed 114514 初始化（0.0 误差）。

## 2026-12-23 (2) chatglm3 parallel_tp1 完成

chatglm3 parallel_tp1: **139/139 ✓**（baseline 6.44e-6, preturb 6.20e-6）。
规则与 qwen2 tp1 相同（TP=1，vocab 65024 的 NPU emb + o2 logits，
c12 = Σ_ranks core@Wp，c13 = Σ_ranks gelu@fc1@fc2，rope_pct=0.5）。

注意：unist2 的 remote_transfer 在 48MB 以上会卡死，要 `split -b 12000000`
拆片传，或把 tar.gz 拆成 <12MB 的分片。用 `--chunk_size 4000000` 传 12MB
分片可以成功。

## 2026-12-23 (3) chatglm3 5 变体完成 + ffn_scaled 卡点

已通过（全部 4 包）：
- config_num_query_groups_half 137/137 (9.57e-6)
- parallel_tp1 139/139 (6.44e-6 baseline, 6.20e-6 preturb)
- parallel_tp2 137/137 (5.96e-6 / 6.20e-6)
- parallel_tp4 137/137 (7.15e-6 / 6.20e-6)
- parallel_data_parallel_2 = parallel_tp1（0.0 逐位相同）
- config_num_query_groups_1 139/139 (7.66e-6 / 7.15e-6)

新规则：
- tp2/tp4 的 logits 是 **vocab/TP 的分片**（32512=65024/2, 16256=65024/4），
  不是 repeat。emit_var3 加 `no_logits_repeat=True`。
- chatglm3 tp1/2/4 的 c1 用 NPU emb（vocab 65024），token 是全局 id
  [5032,39706,24761,14473,35428,1358,20794,6819]（tp1/2/4 相同）。
- nqg_1 的 c1 用 anc emb（8128），token 是 anc 的。

未解：
- chatglm3 config_ffn_hidden_size_scaled_0_75（ffn 2304→TP8→288/rank）：
  node1 的 15 条全过（c12=8*c5@Wp_anc, c13=8*anc-ffn 均对），
  node2 的 c12 对不上（lstsq 反解 M 与 anc/npu 的 proj 都无关）→ 与 qwen2 ffn2304 同样卡点。
- qwen2 ffn2304 node2 同样卡住。

## 2026-12-23 (4) 更多 equal_heads 变体 + baichuan2 卡点

config_num_query_groups_equal_heads 逐位等于 ancestor（0.0）：
- llama2 / qwen3 / yi / glm4 / baichuan2 / codellama / mixtral / grok1
  （共 8 个模型，已复制 ancestor 包并标记 verified-byte-identical-to-ancestor）
- 例外：pangu、deepseekv3 的 equal_heads 不等于 ancestor（6.6 / 6.5），
  因为它们的 groups 本来是 8 而 heads 16/8 → equal_heads 改变几何。

baichuan2 parallel_tp1 卡点：
- 参考 c13（ffn）与 anc ffn（gelu, 342-wide）算出的 p 相关性 ≈ 0
  （corr -0.005），且 8×p 也对不上。
- YAML 说 gated_linear_unit=True，但 ancestor shared_weight 的 fc1 是 342
  （=fc2_in，非 gated 形状）。tp1 的 fc1 是 5472=2*2736，是 gated 形状。
- 试过 chunk(2)/interleaved + silu/gelu 都不对 → baichuan2 的 gated 路径待解。

manifest: verified 1374 / verified-byte-identical 110 / needs 476 / precision 192
