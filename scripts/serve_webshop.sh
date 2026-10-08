#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 JAVA_TOOL_OPTIONS="-Xmx3g -XX:+UseSerialGC"
PORT=${1:-28300}; TAG=${2:-full}
echo "$(date -u +%FT%TZ) host=$(hostname) job=$SLURM_JOB_ID port=$PORT tag=$TAG"
exec $ITR/envs/webshop/bin/python $ITR/servers/webshop_server.py --port $PORT --tag $TAG
