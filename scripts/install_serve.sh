#!/bin/bash

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd $ITR
[ -x envs/serve/bin/python ] || uv venv -q --python 3.12 envs/serve
UV_HTTP_TIMEOUT=600 uv pip install --python envs/serve/bin/python --torch-backend cu129 \
  "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  accelerate datasets huggingface_hub peft fastapi uvicorn numpy pandas scipy scikit-learn nvidia-ml-py pyyaml tqdm orjson aiohttp openai safetensors sentencepiece
echo "EXIT=$?"
envs/serve/bin/python -c "import torch, vllm, transformers; print('torch', torch.__version__, torch.version.cuda); print('vllm', vllm.__version__); print('transformers', transformers.__version__)"
