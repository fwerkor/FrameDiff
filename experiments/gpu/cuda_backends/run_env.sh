#!/usr/bin/env bash
# Environment for running MindSpeed (PTA) on NVIDIA CUDA through torch_npu shim.
#
# Override the source locations to match your checkout:
#   MINDS_PEED_SRC=/path/to/MindSpeed
#   MEGATRON_SRC=/path/to/Megatron-LM   (must be core_v0.12.1)
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MS_PORT_ROOT="${MS_PORT_ROOT:-$HERE}"
export MINDS_PEED_SRC="${MINDS_PEED_SRC:-$HERE/../../../MindSpeed}"
export MEGATRON_SRC="${MEGATRON_SRC:-$HERE/../../../Megatron-LM}"

export PYTHONPATH="$MS_PORT_ROOT/shim:$MINDS_PEED_SRC:$MEGATRON_SRC${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DETERMINISTIC=1
export TORCH_NCCL_DETERMINISTIC=1
