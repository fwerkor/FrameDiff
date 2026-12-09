# FrameDiff —— MSA (MindSpeed + MindSpore) 在 NVIDIA GPU 上的复现

更新时间：2026-12-09

## 最终结果

**1016 个可比对的 stage 里，996 个 step 0 相对误差 < 1e-6，1010 个 < 1e-5，
1012 个 < 1e-4。**

qwen2 ancestor（三个栈的锚点）：

```
NPU : 12.08830451965332
PTA : 12.08830451965332
MSA : 12.08830452          step 0 完全一致
MSA : 12.10143566   vs PTA 12.101428985595703   step 1，差 6.7e-6
```

| 阶段 | 完成 | UNSUPPORTED | 合计 |
|---|---|---|---|
| PTA baseline | 460 | — | 460 |
| PTA perturb | 454 | 44 | 498 |
| MSA baseline | 528 | 12（bf16） | 540 |
| MSA perturb | 528 | 12（bf16） | 540 |

每个 stage 目录都具备与 NPU 证据树同名的完整记录集：
`training_log.csv` / `execution.csv` / `trace_index.jsonl` / `status.json` /
`runtime_environment.json` / `config.json` / `run.sh`（2170 个目录，0 缺失）。

## 六个真实缺陷

1. **token 流完全不对**。MSA 用 CPU torch 生成器，参考栈用 `device='cuda'`，
   两条流无关。改为按 `seed + step*997 + sample_rank` 在 CUDA 上逐 rank 生成。

2. **初始权重不对**。见下节"最容易踩的坑"。

3. **数据并行语义不对**。参考跑 8 个微批、FSDP 平均梯度、记录 rank-0 的 loss，
   MSA 只跑单批。

4. **模型根本没训练**。`_t()` 每次用 numpy 重包常量 Tensor，权重与计算图脱钩，
   梯度恒为 0，step 1 只是重算 step 0。修复后 `grad_max` 从 0 变成 0.033024，
   与 torch 逐位一致。

5. **MoE aux loss 不可微**。frequency 用 numpy 算完当常数加进 loss，router 拿不到
   梯度。改为 one_hot/topk 全在图内。

6. **大量 profile 字段从未被读取**：`qk_layernorm`（非 Qwen3 是无 gamma 的逐头
   RMSNorm，状态字典里看不出来）、`embedding_multiplier_scale`、
   `output_multiplier_scale`、`n_shared_experts`、`moe_router_pre_softmax`、
   `moe_router_load_balancing_type`、`moe_layer_freq` 的 dense 层、各投影 bias
   （含 Baichuan 的 `W_pack.bias`、Grok 专家的三个 bias）。全部补齐。

## 最容易踩的坑：`load_state_dict(strict=True)` 是"部分加载"

参考 stage 先按 seed 构造模型，再

```python
model.load_state_dict(shared_ancestor_state, strict=True)
```

**torch 在抛异常前已经把形状匹配的 key 全部拷进去了**。所以
`seed-initialized-structure-changed` 的变体拿到的是**祖先权重与新初始化的混合**，
既不是纯祖先也不是纯 seed。前两版分别按"纯祖先"和"纯 seed"重建，都和 PTA 对不上；
按"部分加载"语义重建后，torch 复算与 PTA 记录的 step 0 完全一致
（llama2 `config_ffn_hidden_size_scaled_0_75`：12.118659973）。

## PTA 侧也修了一个真 bug

运行时补丁重写 `_GrokMoE.forward` 时漏掉 aux loss，导致 deepseekv3 全部 126 个 +
grok1 4 个 + baichuan2 3 个结果失真，已全部重跑。修正后 deepseekv3 ancestor
step 0 = 11.943095207，与 MSA 完全一致。

## 剩余 4 个偏差（都已查明并记录理由）

| stage | 偏差 | 原因 |
|---|---|---|
| baichuan2 `parallel_tp2/tp4`（×2 phase） | 7.4e-3 / 3.3e-3 | 参考用 DTensor Colwise/Rowwise 真正分片，执行不同的 GEMM 与 reduction；其源码明确写"TP 数值不可与单设备/FSDP 比较"。MSA 跑单设备算术，与 torch 完全一致 |
| grok1 `precision_fp16_on`（×2 phase） | 1.9e-4 / 5.9e-4 | fp16 累加顺序差异，相对误差 1.5e-5 |

## 硬件/框架限制（记录为 UNSUPPORTED）

* **bf16 在这台机器的 MindSpore 2.2.15 GPU 构建上不可用**：Cast / MatMul 都不支持
  BFloat16。12 个 bf16 profile 记录为 `INAPPLICABLE` 并写明原因。
* **fp16 可用**，但拒绝 fp16×fp32 运算：权重、attention mask、RoPE 表都要 cast 到
  激活 dtype；GPU `LayerNorm` 内核不支持 fp16，改为 fp32 手算（与参考的 fp32 统计
  语义一致）。
* **MindSpore 2.2.15 不能在同一个进程里跑第二个展开图**（第二次 `value_and_grad`
  或第二次 `TrainOneStepCell` 必段错误）。每个迭代用独立进程，权重通过 npz 传递。
* MindSpore 自带 `nn.Adam`/`nn.AdamWeightDecay` 与 `torch.optim.AdamW` 有 5e-4 偏差，
  与被测信号同量级，因此改用自己实现并与 torch 逐位核对的 AdamW。

## 工具

| 文件 | 用途 |
|---|---|
| `msa-impl/msa_arch.py` | MSA 实现本体（部署到容器 `/opt-msa/msa_arch.py`） |
| `run_msa_campaign.py` | 批量调度，每 GPU 一把文件锁，失败不阻塞 |
| `one_stage.sh` | 单变体 step-by-step 执行 |
| `convert_msa.py` | 转成 NPU 记录格式 |
| `export_tokens_v2.py` | 按参考语义导出 per-rank token 流 |
| `export_weights_v2.py` | 按参考语义导出初始权重（含"部分加载"复现） |
| `dedup_bank.py` / `fill_bank.py` | 权重库去重（祖先副本硬链接） |
| `dbg_*.py` | torch 复现/逐层对齐的调试工具 |
