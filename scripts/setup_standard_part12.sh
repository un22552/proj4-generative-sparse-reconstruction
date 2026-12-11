#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJ4_GPU=0
source scripts/part12_server_env.sh
# These are source-only copies into the new standard backend; existing i3dgs is untouched.
if ! test -f vendor/gaussian-splatting/submodules/simple-knn/setup.py; then
 mkdir -p vendor/gaussian-splatting/submodules/simple-knn
 cp -a vendor/i3dgs/submodules/simple-knn/. vendor/gaussian-splatting/submodules/simple-knn/
fi
if ! test -f vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/third_party/glm/glm/glm.hpp; then
 mkdir -p vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/third_party/glm
 cp -a vendor/gsfixer/Reconstruction/submodules/diff-gaussian-rasterization/third_party/glm/. vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/third_party/glm/
fi
.envs/part12/bin/python scripts/patch_upstream.py
.envs/part12/bin/python -m pip install --no-deps --no-build-isolation vendor/gaussian-splatting/submodules/simple-knn vendor/gaussian-splatting/submodules/diff-gaussian-rasterization
.envs/part12/bin/python -c 'import json,importlib.util; from pathlib import Path; names=["simple_knn._C","diff_gaussian_rasterization._C"]; data={n:importlib.util.find_spec(n).origin for n in names}; Path("logs/part12_20261103/standard_gs_ready.json").write_text(json.dumps(data,indent=2)); print("STANDARD_GS_READY",data)'
