"""Preserve256-square observations; adapt only diffusion canvas with explicit valid box."""
from pathlib import Path
import os,sys,json,hashlib,io
import numpy as np
from PIL import Image,ImageDraw
R=Path(os.environ['PROJECT_ROOT']);scene,sid=sys.argv[1:3];B=R/'results/n064_cross_multisegment_20261118'/scene;D=B/'segments'/sid;E=R/'results/n050_CEF_full_eval_20261116'
def read(p):return json.loads(Path(p).read_text().rstrip('\0 \r\n'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(B/'protocol.json');src=p['source'];assert sha(src['model']['path'])==src['model']['sha256'];assert sha(p['source_data'])==p['source_data_sha'];assert os.environ['CUDA_VISIBLE_DEVICES']=='4'
def put(n,raw):
 assert len(raw)<=p['slots'][f'segments/{sid}/{n}']
 with (D/n).open('r+b') as f:f.write(raw);f.truncate(len(raw));f.flush();os.fsync(f.fileno())
def png(n,im):buf=io.BytesIO();im.save(buf,format='PNG');put(n,buf.getvalue())
import torch
from scipy.spatial.transform import Rotation,Slerp
torch.set_num_threads(4);sys.path[:0]=[str(E/'runtime'),str(R/'vendor/gaussian-splatting')]
from n038_pose_eval_v2 import load_renderer
from evaluate_part12 import projection,distortion_map
from utils.loss_utils import ssim
r=load_renderer(dict(model=src['model']['path'],degree=p['max_sh'],camera_unit_divisor=1.));m=r.model;m.active_sh_degree=p['active_sh']
for k in ['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity']:getattr(m,k).requires_grad_(False)
if sid=='early':
 import cv2,lpips
 net=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False);ref=np.load(E/f'scenes/{scene}/reference.npz');qs=read(E/'protocol.json')['scenes'][scene];query={x['name']:x for x in read(E/'cases'/p['case_id']/'result.json')['rows']};checks=[]
 with torch.no_grad():
  for n in p['shown']:
   j=ref['names'].tolist().index(n);K,W,H,warp=distortion_map(ref['K'][j],ref['distortion'][j],int(ref['width']),int(ref['height']));a=r.render(np.array(query[n]['final_c2w']),K,W,H)
   if warp is not None:a=torch.from_numpy(cv2.remap(a.permute(1,2,0).cpu().numpy(),warp[...,0],warp[...,1],cv2.INTER_LINEAR).copy()).cuda().permute(2,0,1)
   path=Path(qs['rgb'])/n;assert sha(path)==qs['rgb_hash'][n];b=torch.from_numpy(np.array(Image.open(path).convert('RGB')).copy()).cuda().permute(2,0,1).float()/255
   x=dict(name=n,psnr=float(-10*torch.log10((a-b).square().mean())),ssim=float(ssim(a,b)),lpips=float(net(a[None]*2-1,b[None]*2-1)));old=query[n]['after']
   assert abs(x['psnr']-old['psnr'])<.002 and abs(x['ssim']-old['ssim'])<2e-5 and abs(x['lpips']-old['lpips'])<2e-5;checks.append(x)
 (B/'baseline_forward_gate.json').write_text(json.dumps(dict(passed=True,rows=checks,scope='reproduce saved CEF, no model or pose update; metrics never enter target/mask construction'),indent=2));del net;torch.cuda.empty_cache()
data=np.load(p['source_data']);seg=next(x for x in p['segments'] if x['id']==sid);a,b=seg['pair'];slerp=Slerp([0,1],Rotation.from_matrix(data['train_poses'][[a,b],:3,:3]));poses=[];Ks=[];GKs=[];roundtrip=[]
with torch.no_grad():
 for j,t in enumerate(np.linspace(0,1,49)):
  pose=np.eye(4);pose[:3,:3]=slerp(t).as_matrix();pose[:3,3]=(1-t)*data['train_poses'][a,:3,3]+t*data['train_poses'][b,:3,3];K=(1-t)*data['train_K'][a]+t*data['train_K'][b]
  native=r.render(pose,K,256,256);im=Image.fromarray((native.permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype('uint8'));png(f'native/{j:03d}.png',im);ctrl=im
  if j in [0,48]:
   n=src['names'][a if j==0 else b];path=Path(src['train_rgb'])/n;assert sha(path)==src['train_hash'][n];ctrl=Image.open(path).convert('RGB');assert ctrl.size==(256,256)
  resized=np.array(ctrl.resize((480,480),Image.Resampling.BICUBIC));canvas=Image.fromarray(np.pad(resized,((0,0),(120,120),(0,0)),mode='reflect'));png(f'whole/control/{j:03d}.png',canvas)
  restored=canvas.crop((120,0,600,480)).resize((256,256),Image.Resampling.BOX);roundtrip.append(float(np.abs(np.array(restored).astype(float)-np.array(ctrl).astype(float)).mean()/255))
  scale=480/256;Kg=K.copy();Kg[:2]*=scale;Kg[0,2]+=120+(scale-1)/2;Kg[1,2]+=(scale-1)/2
  xyz=np.array([[.2,.3,2.],[.5,-.3,3.],[-.5,.6,4.]]);u=xyz@K.T;u=u[:,:2]/u[:,2:3];v=xyz@Kg.T;v=v[:,:2]/v[:,2:3];expected=(u+.5)*scale-.5+np.array([120,0]);assert np.max(abs(v-expected))<1e-9
  poses.append(pose);Ks.append(K);GKs.append(Kg)
buf=io.BytesIO();np.savez_compressed(buf,poses=np.array(poses),K=np.array(Ks),generator_K=np.array(GKs));put('trajectory.npz',buf.getvalue())
out=dict(status='passed',frames=49,native_size=[256,256],canvas_size=[720,480],valid_box=[120,0,600,480],projection_max_below=1e-9,
 roundtrip_mean_mae=float(np.mean(roundtrip)),roundtrip_max_mae=max(roundtrip),no_additional_input=True,source_sha_unchanged=sha(src['model']['path'])==src['model']['sha256'],trajectory_sha=sha(D/'trajectory.npz'),training_query_rgb_used_as_control=False)
(D/'input_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
