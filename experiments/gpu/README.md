# FrameDiff: CUDA experimental workflow (four real software stacks)

The historical Ascend PTA/MSA path in `experiments/{operator,component,fullnet}/` is unchanged.
The CUDA campaign uses:

- `pytorch-native`: PyTorch/CUDA native training and DDP;
- `deepspeed`: DeepSpeed engine with ZeRO-1 and native `backward/step`;
- `megatron-core`: native Megatron-Core `GPTModel`, TP, and NCCL;
- `transformers-accelerate`: Hugging Face model plus native Accelerate `prepare/backward`.

Do not mix the GPU results with Ascend PTA/MSA in numerical claims.
Model and variant support is **fail-closed**: unsupported native architectures,
Ascend-only flags, and unavailable distributed paths produce `UNSUPPORTED` in
`status.json`, not a synthetic PASS. The *smoke* workload is a reduced model
to verify integration; use `--scale paper` for the model configuration scale
used in the ICSE artifact.

## Run

Start at repository root:

```bash
python -m experiments.gpu.run models
python -m experiments.gpu.run variants --models qwen2
python -m experiments.gpu.run run --models qwen2 --frameworks all --scale smoke --dry-run
python -m experiments.gpu.run run --models qwen2 --frameworks pytorch-native --scale smoke --steps 2 --trace-components
python -m experiments.gpu.run run --models all --frameworks all --all-variants --scale paper --resume
python -m experiments.gpu.run analyze
```

The `--max-variants` option is only for qualification. Use `--resume` to skip
completed stage outputs; different workload scales **must be assigned separate
output roots**, since a smoke-scale PASS does not qualify a paper-scale run:

```bash
python -m experiments.gpu.run run --models qwen2 --frameworks all --scale smoke \
  --output-root /workspace/framediff-smoke/output \
  --records-root /workspace/framediff-smoke/records
```

The native runtime requires CUDA, Python and the selected framework dependencies:
`torch`, `transformers`, `accelerate`, `deepspeed`, `megatron-core`, `PyYAML`.
Each framework can be qualified independently using `--frameworks` and `--python`.
For TP=2/4, launchable `megatron-core` stages use real NCCL process groups and
reserve as many local GPUs as the requested topology. Running a single process
with a pretend TP setting is prohibited.

## Output contract: identical directory levels to original artifact

```text
experiments/fullnet/
├── output/
│   ├── qwen2/
│   │   ├── shared_weight.pytorch-native.pth
│   │   └── ancestor/
│   │       ├── pytorch-native-baseline/sampled_output.pt
│   │       ├── pytorch-native-preturb/sampled_output.pt
│   │       ├── deepspeed-baseline/sampled_output.pt
│   │       ├── deepspeed-preturb/sampled_output.pt
│   │       ├── megatron-core-baseline/sampled_output.pt
│   │       └── transformers-accelerate-baseline/sampled_output.pt
└── records/
    ├── qwen2/ancestor/<framework>-<baseline|preturb>/
    │   ├── config.json
    │   ├── mutating.json
    │   ├── mutated_config.yaml
    │   ├── runtime.log
    │   ├── status.json
    │   ├── step.csv
    │   ├── result.csv
    │   └── trace_index.json
    └── analysis/
        ├── data/summary.json
        └── summary.md
```

Original `pta-baseline` / `msa-baseline` and their files are not modified.
CUDA operator-level RQ1/RQ2 uses the original 47-operator PyTorch registry and
saves into the same `res/operator_level/{rq1_diff,rq2_meta}/` levels, using
`pytorch-native` file suffixes:

```bash
python -m experiments.gpu.operators --iterations 10 --sigmas 1e-7,1e-6,1e-5,1e-4
```

The original `flash_attention` registry entry is skipped unless a real backend
is supplied. Other operators execute on CUDA and produce an operator
`rq2_meta/cuda-operator-metrics.csv` with numerical deltas. Do not mistake
these PyTorch CUDA low-level results for independent Megatron/DeepSpeed
operator implementations.

`--trace-components` captures real model modules for each selected native
framework, under the historical component `res/` structure:
`res/component_level/rq1_diff/<component>/<model>/<variant>/...` and
`res/component_level/rq2_meta/<component>/sigma_<eps>/<model>/<variant>/...`.
Per-stage `component_metrics_step_NNN.csv` stores the corresponding numerical
differences. It is off unless explicitly requested, because full-length
output-layer tensors can be extremely large.

## Numerical validity

The same framework and architecture use a fixed random seed and an
ancestor initialization checkpoint. A shape-changing mutation may not admit
strict checkpoint loading: its result reports
`seed-initialized-structure-changed` and MUST NOT be counted as a
weight-aligned comparison. Each phase emits actual logits-probe tensors
(or a Megatron loss probe) and training-step metrics; it is NOT equivalent
to the historical full intermediate-tensor dump. The HF path perturbs
input embedding activations by `+epsilon`; the Megatron path injects
the same epsilon at its embedding output hook. These sites are recorded
per stage, and full cross-framework alignment must not be inferred.

The initial native bindings cover Qwen2/Qwen3, Llama2/CodeLlama/Yi,
GLM family, Pangu GPT2-like, Mixtral and DeepSeek-V3 (subject to installed
transformers implementation). Megatron-Core is qualified only for its
Qwen2/Llama/Mixtral native GPT path. Baichuan2 and Grok1 lack suitable
native equivalents and are reported `UNSUPPORTED` rather than mislabeling
other architectures. This is a CUDA campaign **infrastructure adapter**, not a reproduction of
every Ascend-specific numerical claim. A static manifest audit of 546 original
prepared configurations currently marks 156 configurations each for native
PyTorch, DeepSpeed, and Accelerate, and 82 for Megatron-Core as potentially
runnable; the remainder are explicitly unsupported. These numbers are **not**
successful runtime counts. Baseline/perturb Qwen2 smoke execution passed for
all four framework paths on an RTX 3090; qualifying paper-scale runs still
requires additional architecture, parallelism, and numerics validation.
