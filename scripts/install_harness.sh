#!/bin/bash
set -x
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd $ITR
uv venv -q --python 3.12 envs/harness
uv pip install --python envs/harness/bin/python alfworld scienceworld openai aiohttp orjson rapidfuzz numpy pandas scipy statsmodels scikit-learn nvidia-ml-py pyyaml tqdm matplotlib requests httpx psutil
echo "EXIT=$?"
envs/harness/bin/python -c "import alfworld, scienceworld, textworld; print('alfworld ok', textworld.__version__)"
