"""Use pinned local model sources instead of runtime GitHub Hub API queries."""
from pathlib import Path
import hashlib
import shutil

root = Path(__file__).resolve().parents[1]
vendor = root/'vendor/i3dgs'
replacements = {
    'scene/dense_extractor.py': ("torch.hub.load('verlab/accelerated_features',", "torch.hub.load('submodules/xfeat', source='local', model="),
    'poses/feature_detector.py': ("torch.hub.load('verlab/accelerated_features',", "torch.hub.load('submodules/xfeat', source='local', model="),
    'scene/vpr_model.py': ('torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True)', 'torch.hub.load("../megaloc", "get_trained_model", source="local")'),
}
for name, (old, new) in replacements.items():
    path = vendor/name
    source = path.read_text()
    if old in source:
        path.write_text(source.replace(old, new))
    elif new not in source:
        raise RuntimeError(f'Unexpected upstream code: {name}')

# MegaLoc's Sinkhorn probabilities are float32 even when its features are half.
# Match operands for the weighted aggregation; preserve probabilities in float32.
path = root/'vendor/megaloc/megaloc_model.py'
source = path.read_text()
old = 'torch.einsum("bdn,bkn->bdk", f, p)'
new = 'torch.einsum("bdn,bkn->bdk", f.to(p.dtype), p)'
if old in source:
    path.write_text(source.replace(old, new))
elif new not in source:
    raise RuntimeError('Unexpected MegaLoc aggregation code')

cache = root/'.cache/torch/hub/checkpoints'
cache.mkdir(parents=True, exist_ok=True)
for name in ['xfeat.pt', 'xfeat-lighterglue.pt']:
    source = vendor/'submodules/xfeat/weights'/name
    target = cache/name
    if target.exists():
        if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
            raise RuntimeError(f'Existing cached weights differ: {target}')
    else:
        shutil.copy2(source, target)
print('Pinned local XFeat/MegaLoc loaders prepared')
