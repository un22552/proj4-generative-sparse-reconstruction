#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# A private venv overlays read-only Part 1 dependencies; incompatible CUDA
# extensions install here and never replace those in the recon environment.
export VIRTUAL_ENV="$HOME/.local/share/proj4/i3dgs"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$PROJ4_ROOT/.cache/torch_extensions_i3dgs"
export CUPY_CACHE_DIR="$PROJ4_ROOT/.cache/cupy_i3dgs"
for proj4_lib in "$CONDA_PREFIX"/lib/python3.12/site-packages/nvidia/*/lib; do
    if [ -d "$proj4_lib" ]; then
        export LD_LIBRARY_PATH="$proj4_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
unset proj4_lib
