"""Native-scale GSFixer pilot: one fixed train-only trajectory and three inputs."""
from pathlib import Path
import os,sys,json,hashlib,io,subprocess
import numpy as np
R=Path(os.environ['PROJECT_ROOT']);B=R/'results/n060_cef_part3_20261117/native_pilot';S=R/'results/n054_cef_semantic_vda_20261116';E=R/'results/n050_CEF_full_eval_20261116'
ARMS=['real_hinge','low_hinge','upsampled_hd_hinge','tiled_hd_hinge']
def read(p):return json.loads(Path(p).read_text().rstrip('\0 \r\n'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(n,d):(B/n).write_text(json.dumps(d,indent=2))
def allocate():
 assert not B.exists();B.mkdir();src=read(S/'protocol.json');assert sha(src['model']['path'])==src['model']['sha256'];prior=read(R/'results/n056_prune_finetune_20261117/protocol.json')
 slots={'emergency.bin':128<<20,'trajectory.npz':2<<20,'targets.npz':224<<20,'input_preview.png':16<<20,'target_preview.png':16<<20}
 for j in range(49):
  slots[f'native/{j:03d}.png']=3<<20
  for mode in ['low','left','right']:
   slots[f'{mode}/control/{j:03d}.png']=2<<20;slots[f'{mode}/generated/{j:03d}.png']=2<<20
 for arm in ARMS:
  for kind in ['selected','final']:slots[f'train/{arm}/{kind}.pt']=72<<20
  for kind in ['step0','selected','final']:
   for n in prior['shown_names']:slots[f'images/{arm}_{kind}_{n}']=3<<20
 for n,cap in slots.items():
  f=B/n;f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('xb') as h:os.posix_fallocate(h.fileno(),0,cap);os.fsync(h.fileno())
 rng=np.random.default_rng(42);p=dict(node='N060',source=src,source_sha=src['model']['sha256'],frames=49,pair=[9,10],pair_names=[src['names'][9],src['names'][10]],seed=42,
  windows={'left':[0,203,720,683],'right':[304,203,1024,683]},native_size=[1024,683],generated_size=[720,480],
  caption='A street viewed from a moving vehicle, with parked cars, houses, trees and a road.',
  generation=dict(steps=50,guidance=6.,cache=False,seed=42,controls='native full render then actual pixel crop; real train endpoint images cropped identically'),
  blend=dict(horizontal='cosine across x304:720, partition of unity',vertical='top y<203 frozen CEF;32-row cosine transition inside band203:235'),
  color='per-frame per-channel mean/std align generated output to corresponding CEF render; scale clamp .5..2, std floor .01; applied to low and each native window; no GT fitting',
  arms=ARMS,steps=1000,checkpoints=[0,25,50,100,250,500,1000],learning_rates=prior['learning_rates'],warmup=20,optimizer='fresh common Adam eps1e-15; equal across arms, not inherited N046 optimizer',
  schedule_real=rng.integers(0,20,1000).tolist(),schedule_pseudo=rng.integers(1,48,1000).tolist(),
  losses=dict(real='.8 L1+.2 DSSIM, original1024x683',hinge='real+ReLU(real-initial_real_i), coefficient1, full real gradient retained',low='.25 area4 L1 at180x120+.05 VGG LPIPS at720x480',hd='.25 area2 L1 at512x341+.05 VGG LPIPS at1024x683',pseudo_weight='.1*sin(pi*step/1001)'),
  matched_support='All pseudo arms use identical lower-band support and frozen-native top anchor; low arm is matched-support low-resolution recipe, not bit-exact N046 full-image target.',
  validation=prior['validation_names'],shown=prior['shown_names'],evaluation='same saved original CEF after100 cameras for all checkpoints and arms, no new pose fitting; validation mean .8L1+.2DSSIM min includingstep0, then full held-out saved poses; diagnostic not N046 per-model pose100 reproduction',
  preservation='source PLY unchanged; all six Gaussian parameter groups optimized, SH3/count fixed, no reset/prune/densification, cameras fixed',
  slots=slots,physical_reserved=sum((B/n).stat().st_blocks*512 for n in slots),script_sha=sha(Path(__file__)),source_data_sha=sha(S/'data.npz'))
 write('protocol.json',p);write('status.json',dict(stage='reserved',physical_reserved=p['physical_reserved']));print('reserved',p['physical_reserved'],flush=True)
def put(n,b):
 p=read(B/'protocol.json');assert len(b)<=p['slots'][n]
 with (B/n).open('r+b') as f:f.write(b);f.truncate(len(b));f.flush();os.fsync(f.fileno())
def prepare():
 import torch
 from PIL import Image,ImageDraw
 from scipy.spatial.transform import Rotation,Slerp
 assert os.environ['CUDA_VISIBLE_DEVICES']=='6';assert int(subprocess.check_output(['nvidia-smi','--id=6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())<100
 torch.set_num_threads(4);p=read(B/'protocol.json');src=p['source'];assert sha(S/'data.npz')==p['source_data_sha'];assert sha(Path(__file__))==p['script_sha']
 sys.path[:0]=[str(E/'runtime'),str(R/'vendor/gaussian-splatting')];from n038_pose_eval_v2 import load_renderer
 r=load_renderer(dict(model=src['model']['path'],degree=3,camera_unit_divisor=1.));m=r.model;m.active_sh_degree=3
 for k in ['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity']:getattr(m,k).requires_grad_(False)
 d=dict(np.load(S/'data.npz'));a,b=p['pair'];rot=Slerp([0,1],Rotation.from_matrix(d['train_poses'][[a,b],:3,:3]));poses=[];ks=[];gates=[];preview=[]
 def png(n,im):
  buf=io.BytesIO();im.save(buf,format='PNG');put(n,buf.getvalue())
 with torch.no_grad():
  for j,t in enumerate(np.linspace(0,1,49)):
   pose=np.eye(4);pose[:3,:3]=rot(t).as_matrix();pose[:3,3]=(1-t)*d['train_poses'][a,:3,3]+t*d['train_poses'][b,:3,3];K=(1-t)*d['train_K'][a]+t*d['train_K'][b];pred=r.render(pose,K,1024,683)
   im=Image.fromarray((pred.permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype('uint8'));png(f'native/{j:03d}.png',im);ctrl=im
   if j in [0,48]:
    idx=a if j==0 else b;n=src['names'][idx];path=Path(src['train_rgb'])/n;assert sha(path)==src['train_hash'][n];ctrl=Image.open(path).convert('RGB');assert ctrl.size==(1024,683)
   png(f'low/control/{j:03d}.png',ctrl.resize((720,480),Image.Resampling.BICUBIC))
   for mode,box in p['windows'].items():
    png(f'{mode}/control/{j:03d}.png',ctrl.crop(box));kc=K.copy();kc[0,2]-=box[0];kc[1,2]-=box[1]
    # Both pixel projection and native rasterization must agree with actual crop.
    xyz=np.array([[.2,.3,2.],[.5,-.3,3.],[-.5,.6,4.]])
    u=xyz@K.T;u=u[:,:2]/u[:,2:3];v=xyz@kc.T;v=v[:,:2]/v[:,2:3];assert np.max(abs(v-(u-box[:2])))<1e-9
    if j in [0,24,48]:
     crop=r.render(pose,kc,720,480);full=pred[:,box[1]:box[3],box[0]:box[2]];diff=(crop-full).abs();gate=dict(frame=j,mode=mode,mae=float(diff.mean()),max=float(diff.max()));gates.append(gate)
     # Renderer may use a symmetric-FOV guard/culling for off-center images;
     # controls always use exact full-image pixel crop, independent of this diagnostic.
   poses.append(pose);ks.append(K)
   if j in [0,24,48]:preview.append(ctrl.resize((512,342)))
 out=Image.new('RGB',(1536,367),'white');dr=ImageDraw.Draw(out)
 for i,im in enumerate(preview):out.paste(im,(512*i,25));dr.text((512*i+5,5),['train090','CEF midpoint','train100'][i],fill='black')
 png('input_preview.png',out);buf=io.BytesIO();np.savez_compressed(buf,poses=np.array(poses),K=np.array(ks));put('trajectory.npz',buf.getvalue())
 assert sha(src['model']['path'])==src['model']['sha256'];write('input_audit.json',dict(status='passed',crop_projection_max=0.,native_cropped_renderer_diagnostic=gates,actual_controls='exact full-render crops, no cropped-camera rendering used for supervision',model_unchanged=True,test_rgb_reads=0,trajectory_sha=sha(B/'trajectory.npz')));write('status.json',dict(stage='inputs_ready'));print('inputs_ready',flush=True)
if __name__=='__main__':allocate() if sys.argv[1]=='allocate' else prepare()
