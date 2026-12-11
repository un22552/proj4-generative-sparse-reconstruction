"""Freeze a train-camera/pseudo-camera-only Gaussian active set; no RGB labels."""
from pathlib import Path
import os, sys, json, hashlib, io, time
import numpy as np

R=Path(os.environ['PROJECT_ROOT']);B=R/'results/n062_active_set_20261118'
OLD=R/'results/n060_cef_part3_20261117/native_pilot'
E=R/'results/n050_CEF_full_eval_20261116'
ATTR=R/'results/n055_cef_static_cleanup_20261116'
FIELDS=['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']
def read(p): return json.loads(Path(p).read_text().rstrip('\0 \r\n'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def write(n,d):(B/n).write_text(json.dumps(d,indent=2))

def run():
 import torch
 from torch.utils.cpp_extension import load
 sys.path[:0]=[str(E/'runtime'),str(R/'vendor/gaussian-splatting')]
 from n038_pose_eval_v2 import load_renderer
 from evaluate_part12 import projection,distortion_map
 from diff_gaussian_rasterization import _C
 torch.set_num_threads(4)
 p=read(B/'protocol.json');src=p['source'];assert sha(src['model']['path'])==src['model']['sha256']
 assert not (B/'active_lock.json').exists()
 ext=load(name='n055_attribution_v1',sources=[str(ATTR/'n055_attribution.cpp'),str(ATTR/'n055_attribution.cu')],
  extra_cflags=['-O2'],extra_cuda_cflags=['-O3'],build_directory=str(ATTR/'build'),verbose=False)
 r=load_renderer(dict(model=src['model']['path'],degree=3,camera_unit_divisor=1.));m=r.model;m.active_sh_degree=3
 for k in FIELDS:getattr(m,k).requires_grad_(False)
 xyz=m.get_xyz.detach();sc=m.get_scaling.detach();op=m.get_opacity.detach();rot=m.get_rotation.detach();features=m.get_features.detach()
 N=len(xyz);empty=torch.empty(0,device='cuda');bg=torch.zeros(3,device='cuda');assert N==235924
 def raw(pose,K,W,H,colors=empty,sh=features):
  view=torch.as_tensor(np.linalg.inv(pose),device='cuda',dtype=torch.float32).T.contiguous();proj=projection(K,W,H,torch)
  return _C.rasterize_gaussians(bg,xyz,colors,op,sc,rot,1.,empty,view,view@proj,
   W/(2*float(K[0,0])),H/(2*float(K[1,1])),H,W,sh,3 if sh.numel() else 0,
   torch.as_tensor(pose[:3,3],device='cuda',dtype=torch.float32),False,False,False)
 def fields(out,W,H):
  rendered,color,radii,geom,binning,img,invdepth=out
  def parser(buf):
   off=0
   def take(count,dtype,size,shape=None):
    nonlocal off
    off=(off+127)//128*128;v=buf[off:off+count*size].view(dtype);off+=count*size
    return v.reshape(shape) if shape else v
   return take
  g=parser(geom);z=g(N,torch.float32,4);g(3*N,torch.uint8,1);g(N,torch.int32,4)
  xy=g(2*N,torch.float32,4,(N,2));g(6*N,torch.float32,4);con=g(4*N,torch.float32,4,(N,4));rgb=g(3*N,torch.float32,4,(N,3))
  ids=parser(binning)(rendered,torch.int32,4)
  im=parser(img);T=im(W*H,torch.float32,4);im(W*H,torch.int32,4);ranges=im(2*W*H,torch.int32,4,(W*H,2))
  peak,inner,med,alpha,recon=ext.attribute(xy,con,rgb,z,ids,ranges,T,W,H)
  diff=float((recon-color).abs().max());adiff=float((alpha-(1-T.reshape(H,W))).abs().max())
  assert diff<3e-5 and adiff<3e-5,(diff,adiff)
  return peak,dict(rgb_max=diff,alpha_max=adiff)
 tr=np.load(OLD/'trajectory.npz');peaks=[];gates=[]
 with torch.no_grad():
  for j in range(1,48):
   out=raw(tr['poses'][j],tr['K'][j],1024,683);peak,gate=fields(out,1024,683)
   d=float((out[1].clamp(0,1)-r.render(tr['poses'][j],tr['K'][j],1024,683)).abs().max());assert d<2e-5
   peaks.append(peak.cpu().numpy());gates.append(dict(frame=j,native_max=d,**gate))
 peak=np.max(peaks,axis=0);active=peak>p['active_rule']['threshold'];assert 0<active.sum()<N
 rawbuf=io.BytesIO();np.savez_compressed(rawbuf,active=active,peak=peak,view_peaks=np.stack(peaks));data=rawbuf.getvalue()
 assert len(data)<=p['slots']['active.npz']
 with (B/'active.npz').open('r+b') as f:f.write(data);f.truncate(len(data));f.flush();os.fsync(f.fileno())
 # Lock first. Evaluation poses below describe spillover, and cannot alter the active set.
 lock=dict(points=N,active=int(active.sum()),inactive=int((~active).sum()),active_fraction=float(active.mean()),
  nonzero_below_threshold=int(((peak>0)&~active).sum()),sha256=sha(B/'active.npz'),source_sha=src['model']['sha256'],
  selection_domain='47 fixed pseudo poses, full image, no query cameras/RGB, no loss/gradient-derived selection',
  rule=p['active_rule'],gates=gates,locked_at=time.time())
 write('active_lock.json',lock);print('ACTIVE LOCK',lock['active'],N,flush=True)
 # Sum of existing compositing weights assigned to active Gaussians, preserving occlusion by inactive ones.
 col=torch.zeros((N,3),device='cuda');col[:,0]=torch.as_tensor(active,device='cuda').float();col[:,1]=1.
 d=np.load(R/'results/n054_cef_semantic_vda_20261116/data.npz')
 ref=np.load(E/'scenes/waymo-405841/reference.npz');query={x['name']:x for x in read(E/'cases/waymo-405841__raw__s42__E_SH3_topology_reset/result.json')['rows']}
 rows=[]
 with torch.no_grad():
  for split,names in [('train',src['names']),('query',ref['names'].tolist())]:
   for n in names:
    if split=='train':
     j=src['names'].index(n);pose=d['train_poses'][j];K=d['train_K'][j];W,H=map(int,d['train_sizes'][j]);warp=None
    else:
     j=ref['names'].tolist().index(n);pose=np.array(query[n]['final_c2w']);K,W,H,warp=distortion_map(ref['K'][j],ref['distortion'][j],int(ref['width']),int(ref['height']))
    out=raw(pose,K,W,H,colors=col,sh=empty)[1]
    if warp is not None:
     import cv2
     out=torch.from_numpy(cv2.remap(out.permute(1,2,0).cpu().numpy(),warp[...,0],warp[...,1],cv2.INTER_LINEAR).copy()).permute(2,0,1)
    rows.append(dict(split=split,name=n,active_pixel_fraction=float((out[0]>1e-4).float().mean()),
     active_mass_fraction=float(out[0].sum()/out[1].sum().clamp_min(1e-12)),peak_active_alpha=float(out[0].max())))
 write('visibility_overlap.json',dict(rows=rows,query_rgb_opened=False,mask_locked_before_query_poses=True,
  note='Trajectory membership is not disjoint Gaussian visibility. Frozen inactive rows do not guarantee unchanged other views.'))
 assert sha(src['model']['path'])==src['model']['sha256'];print('VISIBILITY DONE',flush=True)
if __name__=='__main__':run()
