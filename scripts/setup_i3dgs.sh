#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_i3dgs.sh"
if [ ! -f "$VIRTUAL_ENV/bin/python" ]; then
    "$PROJ4_ROOT/.envs/recon/bin/python" -m venv --system-site-packages "$VIRTUAL_ENV"
fi
python -m pip install 'numpy<2' 'opencv-python==4.11.0.86' hatchling hatch-vcs meshio lpips addict kornia joblib timm cupy-cuda12x omegaconf evo e3nn pillow_heif plyfile 'moviepy==1.0.3' trimesh
python -m pip install --no-deps --no-build-isolation "$PROJ4_ROOT/vendor/depth-anything-3"
python -m pip install --no-build-isolation 'git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38' 'graphdecoviewer @ git+https://github.com/graphdeco-inria/graphdecoviewer@e38ebe5b1aa663a0cb3e1f06a2383f9128ef56b4'
cd "$PROJ4_ROOT/vendor/i3dgs"
python "$PROJ4_ROOT/scripts/patch_i3dgs.py"
python -m pip install --no-deps --ignore-installed --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
python -c 'import torch, cupy, diff_gaussian_rasterization, simple_knn._C; print(torch.__version__); print(diff_gaussian_rasterization.__file__); print(simple_knn._C.__file__); print(cupy.arange(8).sum())'
