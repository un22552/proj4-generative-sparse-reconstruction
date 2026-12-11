"""Reconstruct DL3DV controls from archived CEF, training RGB and frozen cameras."""
from pathlib import Path
import sys,os,hashlib,json
import numpy as np
from PIL import Image
import torch
R=Path(os.environ['PROJ4_ROOT'])
sys.path.insert(0,str(R/'results/part3_matched6000_20261122'))
import train
from common import read,sha,archive,png_array
scene='dl3dv-2'
A=archive(scene)
p=read(A/'protocol.json')
T=R/'results/dl3dv_paper3_teacache_seed42/off'
ref=read(T/scene/'protocol.json')
ctrl=read(R/'recovery/tea_off_reference.json')
assert sha(A/'protocol.json')==ref['protocol_sha'] and sha(p['source_data'])==ref['train_cameras_sha']
train.setup_gpu()
model=train.create_model(scene)
assert train.model_hash(model.model)==read(T/scene/'fixed6000.json')['initial_hashes']
@torch.no_grad()
def make(seg):
 sid=seg['id'];d=A/'segments'/sid
 assert sha(d/'trajectory.npz')==ref['segments'][sid]['pose_sha']
 assert sha(A/'active'/(sid+'.npz'))==ref['segments'][sid]['mask_sha']
 traj=np.load(d/'trajectory.npz')
 (d/'native').mkdir(exist_ok=True)
 (d/'whole/control').mkdir(parents=True,exist_ok=True)
 matches=[];native_hash=[]
 for j,(pose,k) in enumerate(zip(traj['poses'],traj['K'])):
  x=model.render(pose,k,256,256)
  im=Image.fromarray((x.permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype('uint8'))
  im.save(d/'native'/f'{j:03d}.png')
  native_hash.append(sha(d/'native'/f'{j:03d}.png'))
  if j in [0,48]:
   n=seg['names'][int(j==48)]
   f=Path(p['source']['train_rgb'])/n
   assert sha(f)==ref['training_rgb'][n]
   im=Image.open(f).convert('RGB')
  a=np.array(im.resize((480,480),Image.Resampling.BICUBIC))
  out=d/'whole/control'/f'{j:03d}.png'
  Image.fromarray(np.pad(a,((0,0),(120,120),(0,0)),mode='reflect')).save(out)
  matches.append(sha(out)==ctrl[sid]['controls'][j])
 print(sid,sum(matches),len(matches),matches[0],matches[-1],flush=True)
 q=dict(caption=p['caption'],slots={n.split('/'+sid+'/',1)[1]:v for n,v in p['slots'].items() if n.startswith('segments/'+sid+'/')})
 (d/'protocol.json').write_text(json.dumps(q,indent=2))
 audit=dict(status='passed' if all(matches) and len(matches)==49 else 'failed',matches=matches,native_hash=native_hash,trajectory_sha=sha(d/'trajectory.npz'))
 (d/'input_audit.json').write_text(json.dumps(audit,indent=2))
 return audit['status']=='passed'
assert all([make(seg) for seg in p['segments']])
print('CONTROLS VERIFIED')
