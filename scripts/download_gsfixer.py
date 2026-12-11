"""Download only inference components; never download duplicate base transformer."""
import json
import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cache/gsfixer_weights'
OUT.mkdir(parents=True, exist_ok=True)
revisions = json.loads((ROOT/'configs/gsfixer-probe.json').read_text())['weights']
specs = {
    'flow666/GSFixer': ['*.json', '*.safetensors'],
    'zai-org/CogVideoX-5b-I2V': ['model_index.json', 'scheduler/*', 'tokenizer/*', 'text_encoder/*', 'vae/*'],
    'facebook/VGGT-1B': ['model.pt'],
    'facebook/dinov2-with-registers-large': ['*.json', '*.safetensors'],
}
manifest = {}
for repo, patterns in specs.items():
    if len(sys.argv)>1 and repo != sys.argv[1]:
        continue
    if repo == 'facebook/VGGT-1B':
        revision = revisions[repo]
        dest=OUT/'VGGT-1B'
        print('Downloading',repo,revision,flush=True)
        hf_hub_download(repo,'model.pt',revision=revision,local_dir=dest)
        (dest/'download_manifest.json').write_text(json.dumps(dict(revision=revision,path=str(dest),patterns=patterns),indent=2))
        continue
    revision = revisions[repo]
    dest = OUT / repo.split('/')[-1]
    print('Downloading', repo, revision, flush=True)
    snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=patterns, max_workers=4)
    manifest[repo] = dict(revision=revision, path=str(dest), patterns=patterns)
    (dest/'download_manifest.json').write_text(json.dumps(manifest[repo], indent=2))
print('ALL DOWNLOADS COMPLETE', flush=True)
