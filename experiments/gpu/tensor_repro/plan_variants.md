# 变体重建计划（2026-12-20）

## TP 推导
- 显式 launcher TARGET_TENSOR_PARALLEL_SIZE → TP 用这个
- 否则 TP = heads / groups（groups 可整除 heads 时）。
  - qwen2 ancestor: YAML heads=8 groups=8 → TP=8，rank0 qkv=(1+1+1)*116=348 ✓
  - num_query_groups_half(4) → TP=4 → 464 ✓
  - num_query_groups_1(1) → TP=1 → 1160 ✓
  - parallel_tp1/2/4 → 2784/1392/696 ✓
  - parallel_dp2/pp2 → TP=8（它们把别的并行度设成 1/2，TP 走默认）→ 2784？
    ⚠ 实测 parallel_dp2 c3=2784 → TP=1！ 即 dp2 把 TP 设 1
  - parallel_cp2: TP=1 → 2784
  - parallel_pp2: c3 2784 → TP=1
  - parallel_dp2: c3 2784 → TP=1
  ⇒ dp2/pp2/cp2 都是 TP=1 (they set TARGET_TENSOR_PARALLEL_SIZE=1)!
