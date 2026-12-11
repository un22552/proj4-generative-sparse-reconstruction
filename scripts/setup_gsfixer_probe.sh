#!/usr/bin/env bash
# Isolate diffusion packages while reusing existing CUDA/PyTorch wheels read-only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ ! -d vendor/gsfixer ]; then
  git clone --no-checkout https://github.com/GVCLab/GSFixer.git vendor/gsfixer
  git -C vendor/gsfixer checkout 19e0216934b60cb167a3ddb3c16ba1b95fe68ff4
fi
test "$(git -C vendor/gsfixer rev-parse HEAD)" = 19e0216934b60cb167a3ddb3c16ba1b95fe68ff4
if [ ! -d .envs/gsfixer ]; then
  .envs/abc/bin/python -m venv --system-site-packages .envs/gsfixer
fi
printf '%s\n' "$PWD/.envs/abc/lib/python3.10/site-packages" > .envs/gsfixer/lib/python3.10/site-packages/abc_base.pth
PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL='' .envs/gsfixer/bin/python -m pip install \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  'torch==2.5.1' 'diffusers==0.32.1' 'transformers==4.51.3' 'accelerate==1.0.1' \
  'huggingface-hub==0.36.0' 'einops==0.8.0' sentencepiece ftfy
