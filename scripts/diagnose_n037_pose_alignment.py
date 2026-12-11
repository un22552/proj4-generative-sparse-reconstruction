"""N037: three camera policies on the same frozen N036 selected models.

The third policy explicitly uses test RGB to estimate pose; it is not blind NVS
or a claimed reproduction of any paper's exact evaluation implementation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/omega_R_validation_20261113'
BASE=ROOT/'results/n037_frozen_pose_alignment_20261113'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
POLICIES=['global_sim3','train_interpolation','test_rgb_pose_100']
GPU=os.environ.get('PROJ4_GPU_UUID', '')
PARAMS=['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity']


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    from course_storage import write_json
    write_json(p,obj)
def allocate(p,size):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        # A failed preparation may leave only uncommitted blank slots. Never
        # reuse any slot containing a result, even when its dimensions match.
        assert p.stat().st_size==size,p
        with p.open('rb') as f:
            while True:
                block=f.read(1024**2)
                if not block:break
                assert not any(block),p
        assert p.stat().st_blocks*512>=size
        return
    with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,size);os.fsync(f.fileno())
def frame_number(name):return int(re.findall(r'\d+',Path(name).stem)[-1])


def interpolate(left,right,u):
    """A fully specified train-only linear-center/SLERP rule, no test ref/RGB."""
    p=np.eye(4);p[:3,3]=(1-u)*left[:3,3]+u*right[:3,3]
    p[:3,:3]=Slerp([0.,1.],Rotation.from_matrix(np.stack([left[:3,:3],right[:3,:3]])))([u]).as_matrix()[0]
    return p


def estimated_train_poses(scene):
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    from scene.colmap_loader import read_extrinsics_text,qvec2rotmat
    src=OLD/'sources'/scene/'omega'
    names=read(OLD/'protocol.json')['split'][scene]['train']
    byname={x.name:x for x in read_extrinsics_text(str(src/'scene/sparse/0/images.txt')).values()}
    poses=[]
    for name in names:
        e=byname[name];w=np.eye(4);w[:3,:3]=qvec2rotmat(e.qvec);w[:3,3]=e.tvec;poses.append(np.linalg.inv(w))
    return names,np.array(poses)


def local_poses(names,train_names,train_poses):
    times=np.array([frame_number(n) for n in train_names]);poses=[];brackets=[]
    assert np.all(np.diff(times)>0)
    for name in names:
        t=frame_number(name);j=int(np.searchsorted(times,t));assert 0<j<len(times) and t!=times[j]
        u=float((t-times[j-1])/(times[j]-times[j-1]));assert 0<u<1
        poses.append(interpolate(train_poses[j-1],train_poses[j],u))
        brackets.append(dict(name=name,left=train_names[j-1],right=train_names[j],u=u))
    return np.array(poses),brackets


def prepare(usage):
    budget=256*1024**2;assert usage+budget<2_000_000_000_000
    stat=os.statvfs(ROOT);assert stat.f_bavail*stat.f_frsize>budget
    BASE.mkdir(exist_ok=True)
    for n in ['protocol.json','status.json','summary.json','gradient_gate.json']:allocate(BASE/n,1024**2)
    allocate(BASE/'run.log',8*1024**2)
    for scene in SCENES:
        allocate(BASE/scene/'gate.json',1024**2)
        for policy in POLICIES:
            allocate(BASE/scene/(policy+'.json'),2*1024**2)
            for i in range(3):allocate(BASE/scene/f'{policy}_sample{i}.png',2*1024**2)
    allocated=sum(p.stat().st_blocks*512 for p in BASE.rglob('*') if p.is_file());assert allocated<budget,(allocated,budget)
    sources={}
    for scene in SCENES:
        selection=read(OLD/'evaluation'/scene/'omega/selection.json');model=OLD/'selected'/scene/'omega/gaussians.ply'
        assert sha(model)==selection['model_sha256']
        sources[scene]=dict(model=str(model),model_sha256=sha(model),selected_step=selection['selected_step'],
            reference='conditional' if scene.startswith('waymo') else 'packaged')
    policy=dict(node='N037',status='prepared',sources=sources,gpu=4,gpu_uuid=GPU,
        storage=dict(project_bytes=usage,budget_bytes=budget,actual_preallocation_bytes=allocated),
        camera_policies=dict(global_sim3='reproduce N036 selected-model reference; Waymo calibration-aware conditional',
            train_interpolation='actual COLMAP-serialized estimated train c2w; linear camera centers + SO3 SLERP at numeric frame-time fraction; no test reference pose or test RGB',
            test_rgb_pose_100='train_interpolation initial pose; exactly 100 Adam pose-only steps, final step only, RGB .8L1+.2(1-SSIM); explicitly uses test RGB'),
        pose_optimizer=dict(steps=100,rotation_lr=.0005,translation_lr=.002,translation_unit='median adjacent estimated training baseline',
            perturbation='left multiplicative SE3 exponential on world-to-camera; translation scaled by above unit',
            no_lr_search=True,no_best_step_selection=True),
        frozen=['all Gaussian parameters','exposure','intrinsics','distortion','frame membership','evaluation resolution'],
        scope='Previously inspected development scenes; test-RGB pose fitting is a separate tracking-assisted diagnostic, not sparse-only blind NVS or certified paper-protocol replication',
        script_sha256=sha(__file__),original_protocol_sha256=sha(OLD/'protocol.json'))
    write(BASE/'protocol.json',policy);write(BASE/'status.json',dict(status='prepared'))
    print(json.dumps(dict(status='prepared',storage=policy['storage'])),flush=True)


class RigidRenderer:
    """Differentiate a rigid camera motion through camera-frame means/covariance.

    Map tensors are frozen. This avoids assuming that the stock CUDA renderer
    returns gradients for its camera-matrix settings. N036 is SH0.
    """
    def __init__(self,model):
        import torch
        from utils.general_utils import build_scaling_rotation
        assert model.active_sh_degree==0
        self.xyz=model.get_xyz.detach();self.opacity=model.get_opacity.detach()
        self.colors=(.28209479177387814*model.get_features[:,0]+.5).clamp_min(0).detach()
        L=build_scaling_rotation(model.get_scaling.detach(),model.get_rotation.detach())
        self.cov=(L@L.transpose(1,2)).detach();self.torch=torch

    def render(self,w,k,width,height):
        from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
        from evaluate_part12 import projection
        torch=self.torch;R=w[:3,:3];means=self.xyz@R.T+w[:3,3]
        cov=R[None]@self.cov@R.T[None]
        packed=torch.stack([cov[:,0,0],cov[:,0,1],cov[:,0,2],cov[:,1,1],cov[:,1,2],cov[:,2,2]],dim=1).contiguous()
        settings=GaussianRasterizationSettings(image_height=height,image_width=width,
            tanfovx=width/(2*k[0,0]),tanfovy=height/(2*k[1,1]),bg=torch.zeros(3,device='cuda'),
            scale_modifier=1.,viewmatrix=torch.eye(4,device='cuda'),projmatrix=projection(k,width,height,torch),
            sh_degree=0,campos=torch.zeros(3,device='cuda'),prefiltered=False,debug=False,antialiasing=False)
        result=GaussianRasterizer(raster_settings=settings)(means3D=means.contiguous(),means2D=torch.zeros_like(means),
            shs=None,colors_precomp=self.colors,opacities=self.opacity,scales=None,rotations=None,cov3D_precomp=packed)
        return result[0].clamp(0,1)


def moved_w2c(w0,rotation,translation,unit):
    import torch
    x,y,z=rotation.unbind();zero=x*0
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero]).reshape(3,3)
    top=torch.cat([skew,translation[:,None]*unit],dim=1)
    A=torch.cat([top,torch.zeros((1,4),device=w0.device,dtype=w0.dtype)],dim=0)
    return torch.matrix_exp(A)@w0


def grid_for(mapping,width,height):
    import torch
    if mapping is None:return None
    # OpenCV INTER_LINEAR uses 1/32-pixel coefficient tables. Match that fixed
    # image-domain remap in the differentiable grid_sample path.
    ar=np.round(mapping*32)/32
    ar[...,0]=2*ar[...,0]/(width-1)-1;ar[...,1]=2*ar[...,1]/(height-1)-1
    return torch.tensor(ar,device='cuda')[None]


def warped(image,grid):
    import torch.nn.functional as F
    return image if grid is None else F.grid_sample(image[None],grid,align_corners=True,padding_mode='zeros')[0]


def gradient_gate():
    import torch
    from utils.loss_utils import ssim
    # Test the smooth interior of one ellipsoid: the CUDA alpha cutoff is a
    # discrete forward branch whose boundary is not a differentiable function.
    # A full-image probe crossing that cutoff is not a valid local derivative
    # check. Interior pixels keep the same visibility/support for all epsilons.
    torch.manual_seed(42);n=1
    xyz=torch.tensor([[.2,.1,3.5]],device='cuda')
    model=SimpleNamespace(active_sh_degree=0,get_xyz=xyz,get_opacity=torch.full((n,1),.6,device='cuda'),
        get_features=torch.tensor([[[.1,.4,-.2]]],device='cuda'),get_scaling=torch.tensor([[.3,.2,.25]],device='cuda'),
        get_rotation=torch.tensor([[.95,.1,-.04,.2]],device='cuda'))
    r=RigidRenderer(model);K=np.array([[100.,0,63.],[0,105.,62.],[0,0,1.]])
    yy,xx=torch.meshgrid(torch.arange(128,device='cuda'),torch.arange(128,device='cuda'),indexing='ij')
    interior=((xx>=65)&(xx<=72)&(yy>=62)&(yy<=69)).float()
    probe=torch.stack([torch.sin(xx/27)+torch.cos(yy/31),xx/128,yy/128])*interior
    def objective(v):
        return (r.render(moved_w2c(torch.eye(4,device='cuda'),v[:3],v[3:],1.),K,128,128)*probe).sum()/probe.abs().sum()
    v=torch.zeros(6,device='cuda',requires_grad=True);loss=objective(v);g=torch.autograd.grad(loss,v)[0].detach();rows=[]
    for j in range(6):
        values=[]
        for eps in [.0001,.0003,.001]:
            d=torch.zeros(6,device='cuda');d[j]=eps
            with torch.no_grad():fd=float((objective(d)-objective(-d))/(2*eps))
            err=abs(fd-float(g[j]))/max(abs(fd),abs(float(g[j])),.00001)
            values.append(dict(eps=eps,numerical=fd,relative_error=err))
        rows.append(dict(dof=j,autograd=float(g[j]),finite_differences=values,passed=min(x['relative_error'] for x in values)<.05))
    report=dict(status='passed' if all(x['passed'] for x in rows) else 'failed',rows=rows,scope='smooth-interior synthetic six-DoF camera derivative, including transformed covariance; fixed support away from CUDA alpha cutoff')
    write(BASE/'gradient_gate.json',report);assert report['status']=='passed',report


def evaluate_scene(scene,protocol):
    import torch,cv2,lpips
    from PIL import Image
    from course_storage import BoundedFile
    from evaluate_part12 import distortion_map
    from run_n036 import renderer
    source=protocol['sources'][scene];modelpath=Path(source['model']);renderer,ssim=renderer(modelpath)
    model=renderer.model
    for name in PARAMS:getattr(model,name).requires_grad_(False);getattr(model,name).grad=None
    modelhash=sha(modelpath)
    def state_hash():return {n:hashlib.sha256(getattr(model,n).detach().cpu().numpy().tobytes()).hexdigest() for n in PARAMS}
    before=state_hash();rigid=RigidRenderer(model)
    label='test_conditional' if scene.startswith('waymo') else 'test_packaged'
    camera=OLD/'cameras'/scene/'omega'/(label+'.npz')
    with np.load(camera) as z:ev={k:z[k] for k in z.files}
    rgb=OLD/'evaluation_rgb'/scene/'test';manifest=read(rgb/'manifest.json');names=ev['names'].tolist()
    assert names==manifest['names'] and all(sha(rgb/'images'/n)==manifest['sha256'][n] for n in names)
    train_names,trains=estimated_train_poses(scene);interps,brackets=local_poses(names,train_names,trains)
    unit=float(np.median(np.linalg.norm(np.diff(trains[:,:3,3],axis=0),axis=1)));assert unit>1e-8
    network=lpips.LPIPS(net='vgg').cuda().eval();results={p:[] for p in POLICIES};poses={p:[] for p in POLICIES};traces=[];forward=[]
    previews={0,len(names)//2,len(names)-1};start=time.perf_counter()
    for i,name in enumerate(names):
        k,w,h,mapping=distortion_map(ev['K'][i],ev['distortion'][i],int(ev['width']),int(ev['height']))
        grid=grid_for(mapping,w,h)
        with Image.open(rgb/'images'/name) as im:truth=torch.tensor(np.array(im.convert('RGB')),device='cuda').permute(2,0,1).float()/255
        def native(p):
            image=renderer.render(p,k,w,h)
            if mapping is not None:
                a=cv2.remap(image.permute(1,2,0).cpu().numpy(),mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
                image=torch.from_numpy(a.copy()).cuda().permute(2,0,1)
            return image
        if i==0:
            with torch.no_grad():
                original=native(interps[i]);transformed=warped(rigid.render(torch.tensor(np.linalg.inv(interps[i]),device='cuda',dtype=torch.float32),k,w,h),grid)
                error=float((original-transformed).abs().mean());metric_error=abs(float(-10*torch.log10((original-truth).square().mean()))-float(-10*torch.log10((transformed-truth).square().mean())))
            forward.append(dict(name=name,mean_abs_error=error,psnr_difference=metric_error))
            assert error<.00002 and metric_error<.002,forward
        rotation=torch.zeros(3,device='cuda',requires_grad=True);translation=torch.zeros(3,device='cuda',requires_grad=True)
        optimizer=torch.optim.Adam([dict(params=[rotation],lr=.0005),dict(params=[translation],lr=.002)])
        w0=torch.tensor(np.linalg.inv(interps[i]),device='cuda',dtype=torch.float32);trace=[]
        for step in range(100):
            optimizer.zero_grad(set_to_none=True)
            pred=warped(rigid.render(moved_w2c(w0,rotation,translation,unit),k,w,h),grid)
            loss=.8*(pred-truth).abs().mean()+.2*(1-ssim(pred,truth));assert torch.isfinite(loss)
            loss.backward();assert torch.isfinite(rotation.grad).all() and torch.isfinite(translation.grad).all()
            optimizer.step();trace.append(float(loss.detach()))
        final=np.linalg.inv(moved_w2c(w0,rotation,translation,unit).detach().cpu().numpy().astype('float64'))
        assert all(getattr(model,n).grad is None for n in PARAMS)
        traces.append(dict(name=name,steps=100,pre_update_photo_losses=trace,final_rotation_parameter=rotation.detach().cpu().tolist(),final_translation_parameter=translation.detach().cpu().tolist()))
        for policy,p in zip(POLICIES,[ev['poses'][i],interps[i],final]):
            with torch.no_grad():
                pred=native(p);l1=float((pred-truth).abs().mean());ss=float(ssim(pred,truth))
                row=dict(name=name,psnr=float(-10*torch.log10((pred-truth).square().mean().clamp_min(1e-12))),ssim=ss,
                    lpips=float(network(pred[None]*2-1,truth[None]*2-1)),photo=.8*l1+.2*(1-ss))
                results[policy].append(row);poses[policy].append(p.tolist())
                if i in previews:
                    image=Image.fromarray((torch.cat([truth,pred],dim=2).permute(1,2,0).cpu().numpy()*255).round().astype('u1'))
                    image.thumbnail((1024,480));slot=BASE/scene/f'{policy}_sample{sorted(previews).index(i)}.png'
                    with slot.open('r+b') as f:image.save(BoundedFile(f,slot.stat().st_size),format='PNG');n=f.tell();f.flush();os.fsync(f.fileno());f.truncate(n)
        print(json.dumps(dict(scene=scene,frame=name,index=i+1,frames=len(names),metrics={p:results[p][-1] for p in POLICIES})),flush=True)
        write(BASE/'status.json',dict(status='running',scene=scene,frame=i+1,frames=len(names)))
    after=state_hash();assert before==after and sha(modelpath)==modelhash
    prior=read(OLD/'evaluation'/scene/'omega/test'/source['reference']/'summary.json')
    differences={k:max(abs(a[k]-b[k]) for a,b in zip(results['global_sim3'],prior['rows'])) for k in ['psnr','ssim','lpips']}
    assert differences['psnr']<.002 and differences['ssim']<.00002 and differences['lpips']<.00002,differences
    for policy in POLICIES:
        report=dict(status='completed',scene=scene,policy=policy,model_sha256=modelhash,selected_step=source['selected_step'],
            reference=source['reference'],camera_source_sha256=sha(camera),rgb_sha256=manifest['sha256'],test_rgb_used_for_pose=policy=='test_rgb_pose_100',
            test_rgb_used_to_update_map=False,model_tensor_hashes_before=before,model_tensor_hashes_after=after,
            rows=results[policy],poses_c2w=poses[policy],mean={k:float(np.mean([r[k] for r in results[policy]])) for k in ['psnr','ssim','lpips','photo']},
            interpolation_brackets=brackets if policy!='global_sim3' else None,translation_unit=unit,
            optimizer_trace=traces if policy=='test_rgb_pose_100' else None,scene_seconds=time.perf_counter()-start)
        write(BASE/scene/(policy+'.json'),report)
    gate=dict(status='passed',original_scores_max_abs_difference=differences,rigid_forward_equivalence=forward,
        model_file_unchanged=True,model_tensors_unchanged=True,no_gaussian_gradients=True)
    write(BASE/scene/'gate.json',gate)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4'
    info=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    rows=[x.split(', ') for x in info.strip().splitlines()];row=next(x for x in rows if x[0]=='4')
    assert row[1]==GPU and int(row[2])<100,(row,'GPU4 became busy; do not occupy it')
    protocol=read(BASE/'protocol.json');assert protocol['script_sha256']==sha(__file__)
    write(BASE/'status.json',dict(status='running',pid=os.getpid(),gpu=4,current='gradient_gate'))
    import torch
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    torch.manual_seed(42);np.random.seed(42)
    gradient_gate()
    for scene in SCENES:evaluate_scene(scene,protocol);torch.cuda.empty_cache()
    results={s:{p:read(BASE/s/(p+'.json'))['mean'] for p in POLICIES} for s in SCENES}
    write(BASE/'summary.json',dict(status='completed',results=results,scope=protocol['scope']))
    write(BASE/'status.json',dict(status='completed',pid=os.getpid(),gpu=4))
    print(json.dumps(dict(status='completed',results=results)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','run']);ap.add_argument('--usage',type=int);a=ap.parse_args()
    if a.phase=='prepare':assert a.usage is not None;prepare(a.usage)
    else:
        try:run()
        except BaseException as e:
            if BASE.exists():write(BASE/'status.json',dict(status='failed',error=repr(e),pid=os.getpid()))
            raise
