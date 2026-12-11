"""N038 v2: native forward plus anchored pose derivatives; immutable v1 remains archived."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/n038_common_pose_eval_20261113'
OLD=ROOT/'results/omega_R_validation_20261113'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
PARAMS=['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity']
UUID=os.environ.get('PROJ4_GPU_UUID', '')

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,d):
    from course_storage import write_json
    write_json(Path(p),d)
def allocate(p,n):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,n);os.fsync(f.fileno())
def npz(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def transform(T,poses):
    q=np.einsum('ij,njk->nik',T,poses)
    q[:,:3,:3]/=np.linalg.norm(T[0,:3]);return q

def prepare(usage):
    """CPU only; use GSFixer's actual parser to recover its frozen world gauge."""
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert usage+2*1024**3<2_000_000_000_000
    assert os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize>2*1024**3
    from n036_common import reference_dir
    from evaluate_foundation_geometry import fit_and_export
    from evaluate_waymo_reference import calibration_composition
    sys.path.insert(0,str(ROOT/'vendor/gsfixer/Reconstruction'))
    from datasets.colmap_debug import Parser
    # Use the standard COLMAP loader only in this isolated CPU process.
    import importlib.util
    sp=importlib.util.spec_from_file_location('n038_colmap',ROOT/'vendor/gaussian-splatting/scene/colmap_loader.py')
    cm=importlib.util.module_from_spec(sp);sp.loader.exec_module(cm)
    BASE.mkdir();cases=[];data={};sources={}
    for n in ['protocol.json','status.json','summary.json','gradient_gate.json']:allocate(BASE/n,2<<20)
    allocate(BASE/'queue.log',8<<20)
    for scene in SCENES:
        ref=npz(reference_dir(scene)/'reference_cameras.npz')
        rgb=OLD/'evaluation_rgb'/scene/'test';manifest=read(rgb/'manifest.json')
        assert ref['names'].tolist()==manifest['names']
        assert all(sha(rgb/'images'/n)==manifest['sha256'][n] for n in manifest['names'])
        correction=calibration_composition(ROOT/'results/waymo_intervention_trials_20261112/evaluation/FRONT/calib/000000.txt') if scene.startswith('waymo') else np.eye(4)
        for arm in ['raw','omega']:
            source=OLD/'sources'/scene/arm
            extr=cm.read_extrinsics_text(str(source/'scene/sparse/0/images.txt'))
            byname={x.name:x for x in extr.values()};names=ref['train_names'].tolist();trains=[]
            for n in names:
                e=byname[n];w=np.eye(4);w[:3,:3]=cm.qvec2rotmat(e.qvec);w[:3,3]=e.tvec;trains.append(np.linalg.inv(w))
            trains=np.asarray(trains)
            label='test_conditional' if scene.startswith('waymo') else 'test_packaged'
            cam=OLD/'cameras'/scene/arm/(label+'.npz');ev=npz(cam)
            fit=read(cam.with_suffix('.json'))['fit']
            _,serialized_fit=fit_and_export(trains,ref['train_poses']@correction,ref['poses']@correction)
            sel=read(OLD/'evaluation'/scene/arm/'selection.json')
            case=dict(id=scene+'__R_'+arm,cohort='N036_R',scene=scene,arm=arm,seed=42,
                model=str(OLD/'selected'/scene/arm/'gaussians.ply'),degree=0,camera_unit_divisor=1.,
                selected_step=sel['selected_step'],historical=read(OLD/'evaluation'/scene/arm/'test'/('conditional' if scene.startswith('waymo') else 'packaged')/'summary.json'),
                raw_ate=fit,serialized_camera_ate=serialized_fit,training_poses_source=str(source/'scene/sparse/0/images.txt'))
            data[case['id']]=dict(**ev,trains=trains,historical_poses=ev['poses']);cases.append(case)
        # Exact parser used by the old GSFixer training process, no GPU/model load.
        work=ROOT/'results/course_full_20261105'/scene
        parser=Parser(str(work/'source/data_gs'),factor=1,normalize=True,test_every=8)
        names=parser.image_names;assert names==ref['train_names'].tolist()
        T=parser.transform;raw=transform(np.linalg.inv(T),parser.camtoworlds)
        common,fit=fit_and_export(raw,ref['train_poses']@correction,ref['poses']@correction)
        packaged,packfit=fit_and_export(raw,ref['train_poses'],ref['poses'])
        oldev=npz(work/'evaluation_cameras.npz')
        assert oldev['names'].tolist()==ref['names'].tolist()
        assert np.allclose(packaged,oldev['poses'],atol=2e-6)
        assert np.array_equal(oldev['K'],ref['K']) and np.array_equal(oldev['distortion'],ref['distortion'])
        assert int(oldev['width'])==int(ref['width']) and int(oldev['height'])==int(ref['height'])
        for seed in [42,43,44]:
            for arm in ['original','perceptual','perceptual_hinge']:
                out=work/f'arms/seed{seed}'/arm
                case=dict(id=scene+f'__GS_{arm}_s{seed}',cohort='old_fixed_target_GSFixer',scene=scene,arm=arm,seed=seed,
                    model=str(out/'point_cloud/iteration_30000/point_cloud.ply'),degree=3,camera_unit_divisor=1.,selected_step=30000,
                    historical=read(out/'metrics.json'),raw_ate=fit,packaged_ate=packfit,training_poses_source=str(work/'source/data_gs/sparse/0/images.bin'),
                    normalization_transform=T.tolist(),training_protocol_sha256=sha(out/'protocol.json'))
                data[case['id']]=dict(**{k:v for k,v in ref.items() if k not in ['train_names','train_poses','poses']},poses=transform(T,common),trains=parser.camtoworlds,historical_poses=transform(T,oldev['poses']))
                cases.append(case)
        sources[scene]=dict(rgb=str(rgb/'images'),rgb_sha256=manifest['sha256'],reference='calibration-aware conditional' if scene.startswith('waymo') else 'packaged',
            reference_sha256=sha(reference_dir(scene)/'reference_cameras.npz'))
    # New R->GSFixer is a distinct supplementary cohort, never the old ablation.
    scene='waymo-405841';work=ROOT/'results/r_gsfixer_20261113'/scene
    bridge=read(work/'bridge_audit.json');assert bridge['status']=='passed'
    parser=Parser(str(work/'source/data_gs'),factor=1,normalize=True,test_every=8)
    T=parser.transform;assert np.allclose(T,bridge['transform'],atol=1e-10)
    ref=npz(reference_dir(scene)/'reference_cameras.npz');ev=npz(work/'evaluation_cameras.npz')
    raw=transform(np.linalg.inv(T),parser.camtoworlds)
    correction=calibration_composition(ROOT/'results/waymo_intervention_trials_20261112/evaluation/FRONT/calib/000000.txt')
    expected,serialized_fit=fit_and_export(raw,ref['train_poses']@correction,ref['poses']@correction)
    # N035 deliberately retained the exact source R evaluation cameras. Their
    # train fit precedes COLMAP quaternion canonicalization; do not replace it.
    source_camera=OLD/'cameras'/scene/'raw/test_conditional.npz'
    assert np.array_equal(npz(source_camera)['poses'],ev['poses'])
    fit=read(source_camera.with_suffix('.json'))['fit']
    case=dict(id=scene+'__N035_R_GS_original_s42',cohort='N035_R_GSFixer_supplement',scene=scene,arm='original',seed=42,
        model=str(work/'arms/seed42/original/point_cloud/iteration_30000/point_cloud.ply'),degree=3,
        camera_unit_divisor=bridge['scale'],selected_step=30000,historical=read(work/'arms/seed42/original/metrics.json'),raw_ate=fit,
        training_poses_source=str(work/'source/data_gs/sparse/0/images.bin'),normalization_transform=T.tolist(),serialized_camera_ate=serialized_fit)
    data[case['id']]=dict(**ev,trains=parser.camtoworlds,historical_poses=transform(T,ev['poses']))
    data[case['id']]['poses']=transform(T,ev['poses']);cases.append(case)
    for case in cases:
        out=BASE/'cases'/case['id'];out.mkdir(parents=True)
        for n,cap in [('result.json',2<<20),('status.json',1<<20),('run.log',4<<20)]:allocate(out/n,cap)
        for i in range(3):allocate(out/f'sample{i}.png',2<<20)
        np.savez(out/'cameras.npz',**data[case['id']]);case['camera_sha256']=sha(out/'cameras.npz')
        assert Path(case['model']).is_file();case['model_sha256']=sha(case['model'])
        case['translation_unit']=float(np.median(np.linalg.norm(np.diff(data[case['id']]['trains'][:,:3,3],axis=0),axis=1)))
        assert case['translation_unit']>0
        case['historical_reference']='packaged' if case['cohort']=='old_fixed_target_GSFixer' else sources[case['scene']]['reference']
        write(out/'status.json',dict(status='prepared'))
    allocated=sum(p.stat().st_blocks*512 for p in BASE.rglob('*') if p.is_file());assert allocated<2*1024**3
    protocol=dict(node='N038',cases=cases,sources=sources,gpu=4,gpu_uuid=UUID,script_sha256=sha(__file__),
        storage=dict(project_bytes=usage,reserved_physical_bytes=allocated,quota_bytes=2_000_000_000_000),
        pose_optimizer=dict(steps=100,rotation_lr=.0005,translation_lr=.002,translation_unit='median adjacent estimated training baseline',
            initial='one global train-center-fitted Sim3 applied to reference test cameras; no local warp',
            perturbation='left SE3 exponential on w2c',loss='.8 RGB L1 + .2 (1-standard SSIM)',selection='fixed last100, no best-step/model/seed selection'),
        frozen=['all Gaussian tensors','training cameras','intrinsics','distortion','exposure','selected models','splits'],
        scope='Reference-initialized, test-RGB query localization with frozen maps; not blind NVS, not a replication of any paper exact evaluation; no map optimization or feedback to training/generation')
    write(BASE/'protocol.json',protocol);write(BASE/'status.json',dict(status='prepared',cases=len(cases),storage=protocol['storage']))
    print(json.dumps(dict(status='prepared',cases=len(cases),storage=protocol['storage'])),flush=True)

class RigidRenderer:
    """Native forward with an equivalent infinitesimal object-motion pose VJP.

    The current camera is a detached anchor, not a different camera estimate.
    W_anchor^{-1} W is identity in forward, so geometry uses native scales and
    quaternions without an ill-conditioned covariance frame conversion. Its
    derivatives move the frozen geometry exactly as a camera perturbation would.
    SH remains in the original world frame and uses the differentiable center.
    No image correction, threshold relaxation, or Gaussian update is performed.
    """
    def __init__(self,model,unit_divisor=1.):
        self.xyz=model.get_xyz.detach();self.opacity=model.get_opacity.detach()
        self.features=model.get_features.detach().transpose(1,2).contiguous()
        self.scales=model.get_scaling.detach();self.rotations=model.get_rotation.detach()
        self.degree=model.active_sh_degree;self.divisor=unit_divisor

    def render(self,w,k,width,height):
        import torch,math
        from utils.sh_utils import eval_sh
        from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
        from evaluate_part12 import projection
        anchor=w.detach()
        invR=torch.linalg.inv(anchor[:3,:3])
        dR=invR@(w[:3,:3]-anchor[:3,:3])
        dt=invR@(w[:3,3]-anchor[:3,3])
        means=self.xyz+(self.xyz@dR.T+dt)
        # At the current anchor this is exactly zero; its tangent is half-angle.
        v=.25*torch.stack([dR[2,1]-dR[1,2],dR[0,2]-dR[2,0],dR[1,0]-dR[0,1]])
        q=self.rotations
        dq=torch.cat([-(q[:,1:]*v).sum(1,keepdim=True),q[:,:1]*v+torch.cross(v.expand_as(q[:,1:]),q[:,1:],dim=1)],dim=1)
        rotations=q+dq
        center=torch.linalg.solve(w[:3,:3],-w[:3,3])
        direction=self.xyz-center[None];direction=direction/direction.norm(dim=1,keepdim=True)
        colors=(eval_sh(self.degree,self.features,direction)+.5).clamp_min(0)
        view=anchor.T.contiguous();proj=projection(k,width,height,torch)
        full=view@proj
        if self.divisor!=1.:
            # Keep the explicitly constructed projection; do not reconstruct
            # it via inv(view) @ full_proj, which loses float32 accuracy.
            view=view.clone();view[:,:3]/=self.divisor;full=view@proj
        settings=GaussianRasterizationSettings(image_height=height,image_width=width,
            tanfovx=math.tan(math.atan(width/(2*k[0,0]))),tanfovy=math.tan(math.atan(height/(2*k[1,1]))),
            bg=torch.zeros(3,device='cuda'),scale_modifier=1.,viewmatrix=view,projmatrix=full,
            sh_degree=0,campos=center.detach(),prefiltered=False,debug=False,antialiasing=False)
        return GaussianRasterizer(raster_settings=settings)(means3D=means.contiguous(),means2D=torch.zeros_like(means),
            shs=None,colors_precomp=colors,opacities=self.opacity,scales=self.scales,
            rotations=rotations,cov3D_precomp=None)[0].clamp(0,1)


def gradient_gate():
    import torch
    from diagnose_n037_pose_alignment import moved_w2c
    torch.manual_seed(42);reports=[]
    yy,xx=torch.meshgrid(torch.arange(128,device='cuda'),torch.arange(128,device='cuda'),indexing='ij')
    probe=torch.stack([torch.sin(xx/27)+torch.cos(yy/31),xx/128,yy/128])*((xx>=65)&(xx<=72)&(yy>=62)&(yy<=69))
    for degree in [0,3]:
        features=torch.randn(1,(degree+1)**2,3,device='cuda')*.1
        features[:,0]=torch.tensor([.1,.4,-.2],device='cuda')
        model=SimpleNamespace(active_sh_degree=degree,get_xyz=torch.tensor([[.2,.1,3.5]],device='cuda'),get_opacity=torch.tensor([[.6]],device='cuda'),
            get_features=features,get_scaling=torch.tensor([[.3,.2,.25]],device='cuda'),get_rotation=torch.nn.functional.normalize(torch.tensor([[.95,.1,-.04,.2]],device='cuda'),dim=1))
        r=RigidRenderer(model);K=np.array([[100.,0,63.],[0,105.,62.],[0,0,1.]])
        def obj(v):return (r.render(moved_w2c(torch.eye(4,device='cuda'),v[:3],v[3:],1.),K,128,128)*probe).sum()/probe.abs().sum()
        v=torch.zeros(6,device='cuda',requires_grad=True);g=torch.autograd.grad(obj(v),v)[0].detach();rows=[]
        for j in range(6):
            fds=[]
            for eps in [.0001,.0003,.001]:
                d=torch.zeros(6,device='cuda');d[j]=eps
                with torch.no_grad():fd=float((obj(d)-obj(-d))/(2*eps))
                err=abs(fd-float(g[j]))/max(abs(fd),abs(float(g[j])),.00001)
                fds.append(dict(eps=eps,numerical=fd,relative_error=err))
            rows.append(dict(dof=j,autograd=float(g[j]),finite_differences=fds,passed=min(x['relative_error'] for x in fds)<.05))
        assert all(x['passed'] for x in rows),rows
        reports.append(dict(degree=degree,rows=rows))
    write(BASE/'gradient_gate.json',dict(status='passed',reports=reports,scope='smooth interior fixed support, six-DoF with covariance and nonzero SH3 view-direction derivatives'))

def load_renderer(case):
    import torch
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from evaluate_part12 import StandardRenderer, projection
    import math, types
    r=StandardRenderer.__new__(StandardRenderer);r.torch=torch;r.model=GaussianModel(case['degree']);r.model.load_ply(case['model']);r.render_fn=render
    r.pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    def native_render(self,pose,k,width,height):
        view=torch.as_tensor(np.linalg.inv(pose),dtype=torch.float32,device='cuda').T.contiguous()
        proj=projection(k,width,height,torch)
        camera=SimpleNamespace(image_width=width,image_height=height,
            FoVx=2*math.atan(width/(2*k[0,0])),FoVy=2*math.atan(height/(2*k[1,1])),
            world_view_transform=view,full_proj_transform=view@proj,projection_matrix=proj,
            camera_center=torch.as_tensor(pose[:3,3],dtype=torch.float32,device='cuda'))
        return self.render_fn(camera,self.model,self.pipe,torch.zeros(3,device='cuda'))['render'].clamp(0,1)
    r.render=types.MethodType(native_render,r)
    divisor=case['camera_unit_divisor']
    if divisor!=1.:
        # Same physical near-clip plane as N035 adapter. SH uses world directions.
        original=r.render_fn
        def adjusted(cam,*args,**kwargs):
            view=cam.world_view_transform.clone();view[:,:3]/=divisor
            proj=cam.projection_matrix
            modified=SimpleNamespace(**vars(cam));modified.world_view_transform=view;modified.full_proj_transform=view@proj
            return original(modified,*args,**kwargs)
        r.render_fn=adjusted
    return r

def evaluate(case,protocol):
    import torch,cv2,lpips
    from PIL import Image
    from utils.loss_utils import ssim
    from evaluate_part12 import distortion_map
    from diagnose_n037_pose_alignment import grid_for,warped,moved_w2c
    from course_storage import BoundedFile
    out=BASE/'cases'/case['id'];start=time.perf_counter()
    assert sha(out/'cameras.npz')==case['camera_sha256'] and sha(case['model'])==case['model_sha256']
    ev=npz(out/'cameras.npz');source=protocol['sources'][case['scene']];names=ev['names'].tolist()
    assert all(sha(Path(source['rgb'])/n)==source['rgb_sha256'][n] for n in names)
    r=load_renderer(case);model=r.model
    for n in PARAMS:getattr(model,n).requires_grad_(False);getattr(model,n).grad=None
    def tensor_hashes():return {n:hashlib.sha256(getattr(model,n).detach().cpu().numpy().tobytes()).hexdigest() for n in PARAMS}
    before=tensor_hashes();rigid=RigidRenderer(model,case['camera_unit_divisor']);network=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    rows=[];gates=[];samples={0,len(names)//2,len(names)-1}
    for i,name in enumerate(names):
        K,w,h,mapping=distortion_map(ev['K'][i],ev['distortion'][i],int(ev['width']),int(ev['height']));grid=grid_for(mapping,w,h)
        with Image.open(Path(source['rgb'])/name) as im:gt=torch.tensor(np.array(im.convert('RGB')).copy(),device='cuda').permute(2,0,1).float()/255
        def native(p):
            im=r.render(p,K,w,h)
            if mapping is not None:
                a=cv2.remap(im.permute(1,2,0).cpu().numpy(),mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
                im=torch.tensor(a.copy(),device='cuda').permute(2,0,1)
            return im
        def metrics(im):
            assert im.shape==gt.shape and torch.isfinite(im).all()
            ss=float(ssim(im,gt));return dict(psnr=float(-10*torch.log10((im-gt).square().mean().clamp_min(1e-12))),ssim=ss,
                lpips=float(network(im[None]*2-1,gt[None]*2-1)),photo=.8*float((im-gt).abs().mean())+.2*(1-ss))
        w0=torch.tensor(np.linalg.inv(ev['poses'][i]),device='cuda',dtype=torch.float32)
        with torch.no_grad():
            pred0=native(ev['poses'][i]);pre=metrics(pred0)
            historical=metrics(native(ev['historical_poses'][i])) if not np.array_equal(ev['historical_poses'][i],ev['poses'][i]) else pre
            if True:  # Gate every image, without changing the original tolerances.
                test=warped(rigid.render(w0,K,w,h),grid);gate=dict(name=name,mae=float((test-pred0).abs().mean()),psnr_diff=abs(metrics(test)['psnr']-pre['psnr']))
                gates.append(gate);assert gate['mae']<2e-5 and gate['psnr_diff']<.002,gate
        rot=torch.zeros(3,device='cuda',requires_grad=True);trans=torch.zeros(3,device='cuda',requires_grad=True)
        opt=torch.optim.Adam([dict(params=[rot],lr=.0005),dict(params=[trans],lr=.002)]);trace=[]
        for step in range(100):
            opt.zero_grad(set_to_none=True)
            pred=warped(rigid.render(moved_w2c(w0,rot,trans,case['translation_unit']),K,w,h),grid)
            loss=.8*(pred-gt).abs().mean()+.2*(1-ssim(pred,gt));assert torch.isfinite(loss)
            loss.backward();assert torch.isfinite(rot.grad).all() and torch.isfinite(trans.grad).all();opt.step();trace.append(float(loss.detach()))
        final=np.linalg.inv(moved_w2c(w0,rot,trans,case['translation_unit']).detach().cpu().numpy().astype('f8'))
        assert all(getattr(model,n).grad is None for n in PARAMS)
        with torch.no_grad():
            pred1=native(final);post=metrics(pred1)
            check_w=torch.tensor(np.linalg.inv(final),device='cuda',dtype=torch.float32)
            test1=warped(rigid.render(check_w,K,w,h),grid)
            gate1=dict(name=name,stage='after',mae=float((test1-pred1).abs().mean()),psnr_diff=abs(metrics(test1)['psnr']-post['psnr']))
            gates.append(gate1)
            assert gate1['mae']<2e-5 and gate1['psnr_diff']<.002,gate1
        row=dict(name=name,before=pre,after=post,historical_reproduced=historical,pose_before_c2w=ev['poses'][i].tolist(),pose_after_c2w=final.tolist(),
            optimizer_updates=100,pre_update_loss_trace=trace,final_rotation_parameter=rot.detach().cpu().tolist(),final_translation_parameter=trans.detach().cpu().tolist())
        rows.append(row)
        if i in samples:
            im=Image.fromarray((torch.cat([gt,pred0,pred1],2).detach().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype('u1'));im.thumbnail((1536,512))
            slot=out/f'sample{sorted(samples).index(i)}.png'
            with slot.open('r+b') as f:im.save(BoundedFile(f,slot.stat().st_size),format='PNG');f.flush();os.fsync(f.fileno());f.truncate(f.tell())
        write(out/'status.json',dict(status='running',frame=i+1,frames=len(names),last=row['after'],seconds=time.perf_counter()-start))
        print(json.dumps(dict(case=case['id'],frame=i+1,frames=len(names),before=pre,after=post)),flush=True)
    after=tensor_hashes();assert before==after and sha(case['model'])==case['model_sha256']
    prior=case['historical']['rows'];assert [x['name'] for x in prior]==names
    diff={k:max(abs(a['historical_reproduced'][k]-b[k]) for a,b in zip(rows,prior)) for k in ['psnr','ssim','lpips']}
    assert diff['psnr']<.002 and diff['ssim']<2e-5 and diff['lpips']<2e-5,diff
    means={p:{k:float(np.mean([x[p][k] for x in rows])) for k in ['psnr','ssim','lpips','photo']} for p in ['before','after','historical_reproduced']}
    report=dict(status='completed',id=case['id'],cohort=case['cohort'],scene=case['scene'],arm=case['arm'],seed=case['seed'],
        mean=means,rows=rows,original_training_ate=case['raw_ate'],historical_scores=case['historical'].get('mean'),
        model_sha256=case['model_sha256'],camera_sha256=case['camera_sha256'],gaussian_points=len(model.get_xyz),active_sh_degree=model.active_sh_degree,
        gaussian_tensors_before=before,gaussian_tensors_after=after,model_file_unchanged=True,no_gaussian_gradients=True,
        model_updates=0,test_pose_updates=100*len(names),forward_gates=gates,historical_max_difference=diff,seconds=time.perf_counter()-start)
    write(out/'result.json',report);write(out/'status.json',dict(status='completed',mean=means,seconds=report['seconds']))

def worker(case_id):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4'
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    import torch
    torch.manual_seed(42);np.random.seed(42)
    p=read(BASE/'protocol.json');assert p['script_sha256']==sha(__file__)
    if case_id=='gate':gradient_gate();return
    case=next(x for x in p['cases'] if x['id']==case_id);evaluate(case,p)

def queue():
    import fcntl
    with (BASE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=read(BASE/'protocol.json');assert sha(__file__)==protocol['script_sha256']
        jobs=['gate']+[x['id'] for x in protocol['cases']];finished=[]
        for job in jobs:
            status=BASE/'gradient_gate.json' if job=='gate' else BASE/'cases'/job/'status.json'
            try:old=read(status)
            except (ValueError,OSError):old={}
            if old.get('status') in ['passed','completed']:finished.append(job);continue
            # Allow delayed release of the preceding CUDA process without using GPU6.
            deadline=time.time()+7200
            while True:
                text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
                row=next(x.split(', ') for x in text.splitlines() if x.startswith('4,'))
                assert row[1]==UUID
                if int(row[2])<100:break
                write(BASE/'status.json',dict(status='waiting_for_gpu4',case=job,completed=finished,gpu4_memory_mb=int(row[2])))
                assert time.time()<deadline,'GPU4 not free within2h';time.sleep(15)
            write(BASE/'status.json',dict(status='running',case=job,completed=finished,pid=os.getpid(),gpu=4))
            log=BASE/'queue.log' if job=='gate' else BASE/'cases'/job/'run.log'
            with log.open('r+b') as f:
                rc=subprocess.run([str(ROOT/'.envs/part12/bin/python'),'-u',__file__,'worker','--case',job],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
            if rc:
                write(BASE/'status.json',dict(status='failed',case=job,returncode=rc,completed=finished));raise RuntimeError((job,rc))
            finished.append(job)
        results={x['id']:read(BASE/'cases'/x['id']/'result.json') for x in protocol['cases']}
        write(BASE/'summary.json',dict(status='completed',results={k:{f:v[f] for f in ['cohort','scene','arm','seed','mean','original_training_ate','seconds']} for k,v in results.items()}))
        write(BASE/'status.json',dict(status='completed',cases=len(results),gpu=4,model_updates=0))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','queue','worker']);ap.add_argument('--usage',type=int);ap.add_argument('--case');a=ap.parse_args()
    try:
        if a.phase=='prepare':prepare(a.usage)
        elif a.phase=='queue':queue()
        else:worker(a.case)
    except Exception:
        traceback.print_exc()
        if a.phase=='worker' and a.case!='gate':write(BASE/'cases'/a.case/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise
