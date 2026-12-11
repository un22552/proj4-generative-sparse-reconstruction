#!/usr/bin/env bash
# Source before a worker; never overwrite another experiment's CUDA assignment.
: "${PROJ4_GPU:?Set PROJ4_GPU to an explicitly allocated physical device}"
export CUDA_VISIBLE_DEVICES="$PROJ4_GPU"
export CUDA_HOME="$PWD/.envs/cuda12"
export PATH="$CUDA_HOME/bin:$PATH" CPATH="$CUDA_HOME/include:${CPATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
for lib in "$PWD"/.envs/abc/lib/python*/site-packages/nvidia/*/lib; do
 export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
done
export HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
export PROJ4_MEGALOC_WEIGHTS="$PWD/.cache/weights/megaloc/model.safetensors"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR="$PWD/.cache/part12_extensions_${PROJ4_GPU}"
export CUPY_CACHE_DIR="$PWD/.cache/part12_cupy_${PROJ4_GPU}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=2 PYTHONUNBUFFERED=1
