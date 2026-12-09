# MSA (MindSpeed + MindSpore) on CUDA — 状态

更新时间：2026-12-09

## 结论

MSA 栈已经在 NVIDIA A6000 上**真正训练**，并逐个值与 torch 参考实现核对过。
`qwen2 ancestor` 三个栈（NPU / PTA / MSA）在 step 0 完全一致：

```
NPU : 12.08830451965332
PTA : 12.08830451965332
MSA : 12.08830452        (差 < 1e-8)
```

step 1 的差在 1e-6 量级（reduction 顺序不同）。

## 已修复的六个真实缺陷

1. **token 流是错的**。MSA 用 CPU torch 生成器，参考栈用 `device='cuda'` 生成器，
   两条流完全无关。修复后每个 DP rank 一份（`step{step}_rank{r}`），
   rank 的种子是 `seed + step*997 + sample_rank`，逐位一致。

2. **初始权重是错的**。见下面"最容易踩的坑"。

3. **数据并行语义是错的**。参考跑 8 个微批、FSDP 平均梯度、记录 rank-0 的 loss；
   MSA 只跑单批。

4. **模型根本没有训练**。`_t()` 每次用 numpy 重新包常量 Tensor，权重与计算图脱钩，
   梯度恒为 0，第二个 step 只是把 step 0 重算一遍。修复后 `grad_max` 从 0 变成
   0.033024，与 torch 完全一致。

5. **MoE aux loss 不可微**。frequency 用 numpy 算再当常数加进 loss，router 拿不到
   梯度。改成 one_hot/topk 全在图内。

6. **多个 profile 字段从未被读取**：`qk_layernorm`（非 Qwen3 是无 gamma 的逐头
   RMSNorm，状态字典里看不出来，只能读 profile）、`embedding_multiplier_scale`、
   `output_multiplier_scale`、`n_shared_experts`、`moe_router_pre_softmax`、
   `moe_router_load_balancing_type`、`moe_layer_freq` 造成的 dense 层、各投影 bias
   （含 Baichuan 的 `W_pack.bias`）。全部补齐。

## 最容易踩的坑：`load_state_dict(strict=True)` 是"部分加载"

参考 stage 对每个变体都先按 seed 构造模型，然后

```python
model.load_state_dict(shared_ancestor_state, strict=True)
```

**torch 在抛异常之前已经把形状匹配的 key 全部拷进去了**。所以
`seed-initialized-structure-changed` 的变体拿到的既不是祖先权重、也不是干净的
seed 初始化，而是**两者混合**。第一版权重复用了祖先权重，第二版改成了纯 seed
重建，两次都和 PTA 对不上；按"部分加载"语义重建后，torch 复算的结果与 PTA 记录的
step 0 完全一致（llama2 `config_ffn_hidden_size_scaled_0_75`：12.118659973）。

## PTA 侧也发现并修复了一个真实 bug

运行时补丁 `/tmp/dtype_patch.py` 重写 `_GrokMoE.forward` 时漏掉了 aux loss，
导致 deepseekv3 全部 126 个 + grok1 4 个 + baichuan2 3 个结果失真。已全部重跑。
修正后 deepseekv3 ancestor step 0 = 11.943095207，与 MSA 完全一致。

## 硬件/框架限制（记录为 UNSUPPORTED 或特殊处理）

* **bf16 在这台机器的 MindSpore 2.2.15 GPU 构建上不可用**：Cast / MatMul 都不支持
  BFloat16。12 个 bf16 profile 记录为 `INAPPLICABLE` 并写明原因。
* **fp16 可用**，但该后端拒绝 fp16×fp32 运算：权重、attention mask、RoPE 表都要
  cast 到激活 dtype；GPU `LayerNorm` 内核不支持 fp16，因此 LayerNorm 改为 fp32 手算
  （与参考的 fp32 统计语义一致）。
* **MindSpore 2.2.15 不能在同一个进程里跑第二个展开图**（第二次 `value_and_grad`
  或第二次 `TrainOneStepCell` 必段错误）。所以每个迭代用**独立进程**跑，权重通过
  npz 传递。
* MindSpore 自带 `nn.Adam`/`nn.AdamWeightDecay` 与 `torch.optim.AdamW` 有 5e-4
  偏差，与被测信号同量级，因此改用自己实现并与 torch 逐位核对的 AdamW。

## 目录约定

```
rec/<model>/<variant>/<pta|msa>-<baseline|perturb>/
out/<model>/<variant>/<pta|msa>-<baseline|perturb>/
```

记录文件与 NPU 证据树同名：`training_log.csv` / `execution.csv` /
`trace_index.jsonl` / `status.json` / `runtime_environment.json` /
`config.json` / `run.sh`。

## 工具

* `run_msa_campaign.py` 批量调度（每 GPU 一把文件锁）。
* `one_stage.sh` 单变体 step-by-step 执行。
* `convert_msa.py` 转成 NPU 记录格式。
* `export_tokens_v2.py` / `export_weights_v2.py` 按参考语义导出 token 与初始权重
  （后者完整复现 `load_state_dict` 的部分加载行为）。
* `dedup_bank.py` / `fill_bank.py` 权重库去重（祖先副本用硬链接）。
* `msa-impl/msa_arch.py` MSA 实现本体（部署到容器 `/opt-msa/msa_arch.py`）。
