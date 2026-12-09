#!/bin/bash
# Run one MSA stage step-by-step (fresh process per iteration).
# Usage: one_stage.sh <model> <variant> [baseline|perturb]
set -u
M=$1; V=$2; PH=${3:-baseline}; GPU=${GPU:-7}
B="$M-$V"
REC="/gpu-repro/rec/$M/$V/msa-$PH"
OUT="/gpu-repro/out/$M/$V/msa-$PH"
CAR="/tmp/c-$B-$PH.npz"

# Rewrite any finished-but-unconverted stage first.
python3 /home/yanzhou/cyh/gpu-repro/convert_msa.py --model "$M" --variant "$V" --phases "$PH" >/dev/null 2>&1

for i in 0 1; do
  INIT=""
  if [ "$i" = "1" ]; then INIT="--init-weights $CAR"; fi
  docker exec ms-build2 bash -lc "cd /root && export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu && CUDA_VISIBLE_DEVICES=$GPU /opt-conda/conda/bin/python /opt-msa/msa_arch.py --profile /gpu-repro/profiles-v2/$B.json --state-dict /bank/msa-weights-v2/$B.npz --tokens /gpu-repro/msa-tokens-v2/$B.npz --meta /bank/bank-meta/$B.json --phase $PH --steps 2 --step-index $i $INIT --save-weights $CAR --records $REC --output $OUT 2>&1 | grep -E 'FRAMEDIFF_STEP|Error' | head -2"
  docker cp "ms-build2:$CAR" "$CAR" >/dev/null 2>&1
done

# The carry file is only needed between the two iterations.
rm -f "$CAR"
docker exec ms-build2 rm -f "$CAR" 2>/dev/null || true
chown -R yanzhou:yanzhou /home/yanzhou/cyh/gpu-repro/rec /home/yanzhou/cyh/gpu-repro/out 2>/dev/null || true
