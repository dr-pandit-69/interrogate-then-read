#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export HF_HUB_OFFLINE=1 DECIDER_SHARED_FORK_GB=2
PORT=$1; shift
echo "$(date -u +%FT%TZ) host=$(hostname) job=$SLURM_JOB_ID CVD=$CUDA_VISIBLE_DEVICES port=$PORT $*"
exec $ITR/envs/serve/bin/python $ITR/servers/reader_server.py --port $PORT "$@"
