"""Score DL3DV with the saved paired cameras, no pose fitting."""
from pathlib import Path
import sys,os,json
import torch,numpy as np,lpips
R=Path(os.environ['PROJ4_ROOT'])
off=R/'results/dl3dv_paper3_teacache_seed42/off'
audit=sys.argv[1]=='verify'
D=off if audit else Path(__file__).resolve().parent
sys.path.insert(0,str(R/'results/part3_matched6000_20261122'))
from common import read,write,sha,png_array
import train
from utils.loss_utils import ssim
S='dl3dv-2'
train.setup_gpu()
label='fixed6000'
model=train.create_model(S)
state=train.load_state(D/S,label)
train.restore(model.model,state)
assert train.model_hash(model.model)==read(D/S/(label+'.json'))['parameter_hashes']
meta=read(R/'results/n050_CEF_full_eval_20261116/protocol.json')['scenes'][S]
a=np.load(R/'recovery'/S/'eval_cameras.npz')
assert not np.any(a['distortion'])
indices=np.flatnonzero(a['is_test'])
assert len(indices)==290
ref={v['name']:v for v in read(off/'fixed6000_per_view.json')}
assert set(a['names'][indices])==set(ref)
net=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
rows=[]
policies={'train_only_sim3':'direct_c2w','fixed_after100':'fixed_after100_c2w'}
with torch.no_grad():
 for i in indices:
  n=str(a['names'][i]);f=Path(meta['rgb'])/n
  assert sha(f)==meta['rgb_hash'][n]
  y=torch.from_numpy(png_array(f)).cuda().permute(2,0,1).float()/255
  row={'name':n}
  for k,pose in policies.items():
   x=model.render(a[pose][i],a['K'][i],int(a['width']),int(a['height']))
   row[k]=dict(psnr=float(-10*torch.log10((x-y).square().mean().clamp_min(1e-12))),ssim=float(ssim(x,y)),lpips=float(net(x[None]*2-1,y[None]*2-1)))
   assert all(np.isfinite(v) for v in row[k].values())
  rows.append(row)
if audit:
 delta={k:{m:max(abs(r[k][m]-ref[r['name']][k][m]) for r in rows) for m in ('psnr','ssim','lpips')} for k in policies}
 print('max abs differences',delta,flush=True)
 assert all(v['psnr']<.002 and v['ssim']<2e-5 and v['lpips']<2e-5 for v in delta.values())
 write(R/'recovery/scoring_gate.json',dict(verified=290,errors=delta,sha=sha(Path(__file__))))
else:
 assert sha(Path(__file__))==read(R/'recovery/scoring_gate.json')['sha']
 write(D/'fixed6000_per_view.json',rows)
print('SCORING PASSED',len(rows))
