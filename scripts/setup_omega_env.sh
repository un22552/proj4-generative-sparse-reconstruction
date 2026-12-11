#!/usr/bin/env bash
set -euo pipefail
# All mutations are confined to the new Omega environment.
if [[ ! -f .envs/omega/pyvenv.cfg ]]; then
 .envs/abc/bin/python -m venv .envs/omega
fi
PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL='' \
 .envs/omega/bin/python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
 'torch==2.6.0' 'torchvision==0.21.0' 'numpy==1.26.4' \
 pillow einops safetensors 'opencv-python==4.11.0.86' scipy
.envs/omega/bin/python - <<'PY'
import json, pathlib, sys, torch, torchvision
assert torch.__version__.split('+')[0]=='2.6.0'
root=pathlib.Path.cwd()
sys.path.insert(0,str(root/'vendor/vggt-omega'))
from vggt_omega.models import VGGTOmega
record={'status':'ready','torch':torch.__version__,'torchvision':torchvision.__version__,
        'cuda':torch.version.cuda,'environment':str(root/'.envs/omega'),'gpu_model_loaded':False}
(root/'.cache/omega_env_ready_20261104.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
PY
