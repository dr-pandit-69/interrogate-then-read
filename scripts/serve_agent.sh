#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
MODEL=$1; PORT=$2; UTIL=$3; NAME=$4; shift 4
echo "$(date -u +%FT%TZ) host=$(hostname) job=$SLURM_JOB_ID step=$SLURM_STEP_ID CVD=$CUDA_VISIBLE_DEVICES model=$MODEL port=$PORT util=$UTIL"
nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader -i 0 2>/dev/null
exec $ITR/envs/serve/bin/vllm serve $MODEL --port $PORT --host 0.0.0.0 --served-model-name $NAME \
  --enable-prefix-caching --max-model-len 32768 --gpu-memory-utilization $UTIL \
  --language-model-only --enable-prompt-tokens-details --max-logprobs 20 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --disable-uvicorn-access-log --seed 0 "$@"
