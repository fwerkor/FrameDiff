# MSA (MindSpeed + MindSpore) on CUDA

The NPU campaign ran two backends: **PTA** (MindSpeed + PyTorch) and **MSA**
(MindSpeed + MindSpore). Reproducing them on NVIDIA hardware needs a MindSpore
GPU build, which no public channel distributes, so this directory carries both
the build recipe and a native-MindSpore reimplementation of the MSA stage.

## Why a reimplementation rather than msadapter

`msadapter` is the PyTorch-API bridge the Ascend stack uses. Every available
release needs MindSpore >= 2.7 and references C-level symbols that do not exist
in 2.2 (`_c_expression.run_backward`, `pyboost_detach`, `ops.auto_generate`,
`mindspore.runtime`). A 2.7.1 GPU wheel can be built, but its own
`run_check/_check_version.py` maps `libcudart` to `libcuda.so` and demands an
unversioned `libmindspore_gpu.so` that the wheel does not ship, so GPU
initialisation is rejected from C++ before any Python hook can intervene.

`msa/stage.py` therefore implements the same stage directly on MindSpore's
native graph API. `msa/compat.py` keeps the msadapter shims reachable in case a
2.7+ wheel becomes available.

## Building the MindSpore GPU backend

`nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04`, conda Python 3.9 (the CPack
script in r2.x only recognises 3.7-3.9), cmake 3.22 (3.16 lacks
`cmake_language`, 4.5 breaks the r2.x scripts), and:

```bash
CC=/usr/bin/gcc CXX=/usr/bin/g++
CUDA_PATH=/usr/local/cuda CUDA_HOME=/usr/local/cuda
CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64
LD_LIBRARY_PATH=/usr/local/cuda/lib64
bash build.sh -e gpu -V 11.6 -j32
```

For r2.7 the build additionally needs the `metadef` submodule and an
onnx 1.6.0 source tree placed before configure (the gitee mirror re-zips the
archive, so its digest will not match the pinned value).

## Architecture coverage

Twelve families, dispatched from the shape of the reference state dict. All
twelve reproduce the PyTorch reference loss to float-accumulation precision:

| family | models | notable requirement |
|---|---|---|
| llama | llama2, codellama, yi, qwen2, qwen3 | RoPE base differs per model: 1e4 / 1e6 / 5e6 |
| partial rotary | chatglm3, glm4 | rotate half the head, **interleaved** channel pairs |
| fused QKV | baichuan2 | packed width is `hidden + 2*groups*head_dim`; ALiBi instead of RoPE; output layer L2-normalises its weight |
| HF MoE | mixtral, deepseekv3 | Mixtral renormalises top-k and adds a global aux loss; DeepSeek does neither and instead sums a per-layer aux term |
| grok MoE | grok1 | post-attention and post-MoE output norms; exact `gelu` (not `gelu_new`); per-layer aux |
| GPT-2 | pangu | learned `wpe` positions, Conv1D `(in,out)` weights, `gelu_new`, **no RoPE** |

Verified agreement with the PyTorch reference on the ancestor configuration:

| model | abs diff |
|---|---|
| qwen2, yi, baichuan2, mixtral, glm4, pangu, grok1 | <= 1e-9 |
| llama2, codellama, chatglm3, deepseekv3, qwen3 | ~9.5e-7 |

## Running

```bash
python experiments/gpu/cuda_backends/msa/stage.py \
  --profile  <profile>.json \
  --state-dict <weights>.npz \
  --tokens   <tokens>.npz \
  --steps 2 \
  --output  <out>/<model>/<variant>/msa-baseline \
  --records <rec>/<model>/<variant>/msa-baseline
```

`--state-dict` must be exported from the same initialisation the PyTorch run
used (`torch.manual_seed(seed)` then `build_hf_model`), with three metadata keys
appended: `__rope_base__`, `__partial_rotary__`, `__router_aux_coef__`.
`--tokens` carries the per-step input ids produced by the reference generator,
so the two runs see identical inputs.

## PTA on CUDA

`shim/torch_npu/` implements the subset of the Ascend plugin MindSpeed uses
(fused attention/norm/SwiGLU mapped onto CUDA equivalents; formats with no CUDA
kernel raise instead of returning plausible-looking values).
`patch_device_strings.py` rewrites the 151 hard-coded `device="npu"` literals —
torch parses device strings in C++, so the call sites must change.
Megatron must be `core_v0.12.1` to match MindSpeed 0.12.1.

## Output format

`make_npu_format.py` and `batch_convert.py` rewrite a stage's output tree into
the historical NPU layout (`training_log.csv`, `execution.csv`,
`trace_index.jsonl`, `status.json`, `runtime_environment.json`, `config.json`,
`run.sh`) so the two evidence trees diff cleanly.
