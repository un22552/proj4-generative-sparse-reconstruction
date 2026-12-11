"""N033: same-count SH0 F0/R/P, 1000 actual Adam updates, no topology changes."""
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace, MethodType
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/native_transfer_pair_20261113'
SCENES=['dl3dv-2','waymo-405841'];STEPS=[0,100,500,1000]
PARAMS=['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(a.tobytes()).hexdigest()
def save(p,value):
    p=Path(p);data=json.dumps(value,indent=2).encode();cap=p.stat().st_size
    assert len(data)<=cap,(p,len(data),cap)
    with p.open('r+b') as f:f.write(data);f.flush();os.fsync(f.fileno())
    # JSON slots retain their reserved capacity, using whitespace as valid padding.
    with p.open('r+b') as f:f.seek(len(data));f.write(b' '*(cap-len(data)));f.flush()
def allocate(p,n):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,n);os.fsync(f.fileno())
def prepare(usage):
    assert usage+4*1024**3<2_000_000_000_000
    st=os.statvfs(ROOT);assert st.f_bavail*st.f_frsize>4*1024**3
    BASE.mkdir();sources=read(ROOT/'reports/n031_backend_camera_20261113/protocol.json')['sources'];spec={}
    for scene in SCENES:
        src=sources[scene+'/baseline'];folder=Path(src['folder']);model=folder/'frontend/gaussians.ply'
        assert sha(model)==src['native_model_sha256'];assert sha(folder/'bundle/geometry.npz')==src['geometry_sha256']
        assert read(folder/'frontend/complete.json')['config']['model_params']['sh_degree']==0
        with np.load(folder/'bundle/geometry.npz') as z:names=z['names'].tolist()
        rng=random.Random(42);stack=[];sample=[]
        for i in range(1000):
            if not stack:stack=list(range(len(names)))
            sample.append(stack.pop(rng.randrange(len(stack))))
        spec[scene]=dict(**src,names=names,sample=sample,sample_sha256=ah(np.array(sample,dtype='i4')),
            export_sha256=sha(folder/'scene/export.json'))
        d=BASE/scene;d.mkdir();(d/'F0.ply').symlink_to(model)
        for arm in ['R','P']:
            out=d/arm;out.mkdir()
            for n in ['run.json','camera_audit.json']:allocate(out/n,2*1024**2)
            allocate(out/'curve.jsonl',2*1024**2)
            for step in STEPS:
                if arm=='P' and step==0:(out/'0.ply').symlink_to(model)
                else:allocate(out/f'{step}.ply',model.stat().st_size+1024**2)
        refs=['packaged','conditional'] if scene.startswith('waymo') else ['packaged']
        for label in ['F0']+['R_'+str(s) for s in STEPS]+['P_'+str(s) for s in STEPS[1:]]:
            for ref in refs:
                out=d/'evaluation'/label/ref;allocate(out/'summary.json',2*1024**2)
                if label in ['F0','R_1000','P_1000']:
                    for idx in [0,1,2]:allocate(out/f'sample{idx}.png',16*1024**2)
        for job in ['R','P','eval']:allocate(BASE/'logs'/f'{scene}_{job}.log',8*1024**2)
    for n in ['status.json','comparison.json','completion_audit.json']:allocate(BASE/n,2*1024**2)
    allocated=sum(p.stat().st_blocks*512 for p in BASE.rglob('*') if p.is_file() and not p.is_symlink());assert allocated<4*1024**3
    protocol=dict(status='prepared',seed=42,gpu=6,steps=STEPS,optimizer_updates=1000,sh_degree=0,point_count_fixed=True,
        densification=False,pruning=False,opacity_reset=False,extra_depth=False,exposure=False,camera_optimization=False,gsfixer=False,
        sources=spec,storage=dict(project_bytes=usage,quota_bytes=2_000_000_000_000,allocated_bytes=allocated,budget_bytes=4*1024**3),
        script_sha256=sha(__file__),upstream_sha256={str(p.relative_to(ROOT/'vendor/gaussian-splatting')):sha(p) for p in (ROOT/'vendor/gaussian-splatting').rglob('*.py') if '__pycache__' not in str(p)},
        main_endpoint=1000,scope='Fixed initial map; new Adam; matched camera draws and default standard LR clock, no test-based selection')
    (BASE/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(dict(status='prepared',storage=protocol['storage'])))
def setup_model(scene,arm):
    import torch
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    spec=read(BASE/'protocol.json')['sources'][scene];folder=Path(spec['folder']);m=GaussianModel(0)
    m.load_ply(str(folder/'frontend/gaussians.ply'))
    original={n:ah(getattr(m,n).detach().cpu().numpy()) for n in PARAMS}
    if arm=='R':
        from simple_knn._C import distCUDA2
        dist=torch.clamp_min(distCUDA2(m._xyz.detach().contiguous()),1e-7)
        m._scaling=torch.nn.Parameter(torch.log(torch.sqrt(dist))[:,None].repeat(1,3))
        rots=torch.zeros((len(m._xyz),4),device='cuda');rots[:,0]=1;m._rotation=torch.nn.Parameter(rots)
        m._opacity=torch.nn.Parameter(m.inverse_opacity_activation(torch.full((len(m._xyz),1),.1,device='cuda')))
    after={n:ah(getattr(m,n).detach().cpu().numpy()) for n in PARAMS}
    assert all(torch.isfinite(getattr(m,n)).all() for n in PARAMS)
    assert after['_xyz']==original['_xyz'] and after['_features_dc']==original['_features_dc']
    if arm=='P':assert after==original
    return m,render,folder,spec,original,after
def train(scene,arm):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6';import torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    m,render,folder,spec,original,initial=setup_model(scene,arm)
    import scene as scene_module
    from arguments import ModelParams,OptimizationParams,PipelineParams
    from argparse import ArgumentParser
    import utils.camera_utils as cu
    from utils.loss_utils import l1_loss,ssim
    from scene.colmap_loader import read_extrinsics_text,qvec2rotmat
    from scipy.spatial.transform import Rotation
    exported={Path(c.name).stem:c for c in read_extrinsics_text(str(folder/'scene/sparse/0/images.txt')).values()}
    with np.load(folder/'bundle/geometry.npz') as z:g={k:z[k] for k in z.files}
    byname={Path(n).stem:i for i,n in enumerate(spec['names'])};projection=[];old_load=cu.loadCam
    def loadcam(*args,**kwargs):
        cam=old_load(*args,**kwargs);idx=byname[Path(cam.image_name).stem];k=g['K'][idx];w,h=cam.image_width,cam.image_height
        assert [w,h]==g['sizes'][idx].tolist()
        p=torch.zeros((4,4),device='cuda');p[0,0]=2*k[0,0]/w;p[1,1]=2*k[1,1]/h;p[0,2]=2*k[0,2]/w-1;p[1,2]=2*k[1,2]/h-1
        p[2,2]=cam.zfar/(cam.zfar-cam.znear);p[2,3]=-cam.zfar*cam.znear/(cam.zfar-cam.znear);p[3,2]=1
        cam.projection_matrix=p.T.contiguous();cam.full_proj_transform=cam.world_view_transform@cam.projection_matrix
        expected=np.linalg.inv(g['c2w'][idx]);actual=cam.world_view_transform.T.detach().cpu().numpy()
        # COLMAP serialization projects near-rotations onto SO(3). Check that
        # exact existing export, without changing the loaded camera or loosening
        # a raw nonorthogonal-bundle comparison for late Waymo frames.
        e=exported[Path(cam.image_name).stem];canonical=np.eye(4);canonical[:3,:3]=qvec2rotmat(e.qvec);canonical[:3,3]=e.tvec
        assert np.max(np.abs(canonical[:3,:3]-Rotation.from_matrix(expected[:3,:3]).as_matrix()))<1e-10
        assert np.max(np.abs(canonical[:3,3]-expected[:3,3]))<1e-10
        assert np.max(np.abs(canonical-actual))<5e-6
        projection.append(dict(name=cam.image_name,view_sha256=ah(actual),projection_sha256=ah(p.detach().cpu().numpy()),image_sha256=ah(cam.original_image.cpu().numpy()),raw_bundle_max_error=float(np.max(np.abs(expected-actual))),canonical_max_error=float(np.max(np.abs(canonical-actual)))))
        return cam
    cu.loadCam=loadcam
    def bind_loaded(self,pcd,cam_infos,extent):
        self.spatial_lr_scale=extent;self.max_radii2D=torch.zeros(len(self._xyz),device='cuda')
        self.exposure_mapping={cam.image_name:i for i,cam in enumerate(cam_infos)};self.pretrained_exposures=None
        self._exposure=torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(cam_infos),1,1),requires_grad=False)
    m.create_from_pcd=MethodType(bind_loaded,m)
    out=BASE/scene/arm
    assert not (out/'input.ply').exists(),'Already entered training setup; do not overwrite an attempt'
    parser=ArgumentParser();mp=ModelParams(parser);op=OptimizationParams(parser);pp=PipelineParams(parser)
    args=parser.parse_args(['-s',str(folder/'scene'),'-m',str(out),'--resolution','1','--data_device','cpu','--sh_degree','0'])
    data=mp.extract(args);opt=op.extract(args);pipe=pp.extract(args)
    opt.iterations=1000;opt.densify_until_iter=0;opt.depth_l1_weight_init=0.;opt.depth_l1_weight_final=0.
    scene_obj=scene_module.Scene(data,m,shuffle=False);m.training_setup(opt)
    cameras={Path(cam.image_name).stem:cam for cam in scene_obj.getTrainCameras()}
    assert len(cameras)==len(spec['names']) and len(projection)==len(cameras)
    assert m.spatial_lr_scale>0 and m.active_sh_degree==0
    assert {n:ah(getattr(m,n).detach().cpu().numpy()) for n in PARAMS}==initial
    save(out/'camera_audit.json',dict(rows=projection,spatial_lr_scale=m.spatial_lr_scale))
    from plyfile import PlyData
    writer=PlyData.write
    def bounded_write(self,p):
        target=Path(p);cap=target.stat().st_size
        with target.open('r+b') as f:writer(self,f);length=f.tell();assert length<=cap;f.flush();os.fsync(f.fileno());f.truncate(length)
    PlyData.write=bounded_write
    if arm=='R':m.save_ply(str(out/'0.ply'))
    record=dict(status='running',scene=scene,arm=arm,points=len(m._xyz),seed=42,original_hashes=original,initial_hashes=initial,optimization=vars(opt),
        source_sha256=sha(folder/'frontend/gaussians.ply'),sample_sha256=spec['sample_sha256'],spatial_lr_scale=m.spatial_lr_scale,
        renderer_sha256=sha(__import__('diff_gaussian_rasterization')._C.__file__),optimizer_updates=0,checkpoints={'0':sha(out/'0.ply')})
    save(out/'run.json',record);bg=torch.zeros(3,device='cuda');start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    curve=out/'curve.jsonl';cap=curve.stat().st_size
    with curve.open('r+b') as stream:
        for step,uid in enumerate(spec['sample'],1):
            m.update_learning_rate(step);cam=cameras[Path(spec['names'][uid]).stem]
            image=render(cam,m,pipe,bg)['render'];gt=cam.original_image.cuda()
            l1=l1_loss(image,gt);loss=.8*l1+.2*(1-ssim(image,gt));assert torch.isfinite(loss)
            loss.backward();assert all(x.grad is None or torch.isfinite(x.grad).all() for x in [getattr(m,n) for n in PARAMS])
            m.optimizer.step();m.optimizer.zero_grad(set_to_none=True);record['optimizer_updates']=step
            assert len(m._xyz)==record['points'] and m.active_sh_degree==0
            row=dict(step=step,uid=uid,name=spec['names'][uid],loss_pre_update=float(loss.detach()),l1_pre_update=float(l1.detach()),points=len(m._xyz))
            line=(json.dumps(row)+'\n').encode();assert stream.tell()+len(line)<cap;stream.write(line)
            if step in STEPS:
                m.save_ply(str(out/f'{step}.ply'));record['checkpoints'][str(step)]=sha(out/f'{step}.ply')
                stream.flush();save(out/'run.json',record);print(json.dumps(row),flush=True)
        stream.truncate(stream.tell());stream.flush();os.fsync(stream.fileno())
    assert record['optimizer_updates']==1000
    assert sha(folder/'frontend/gaussians.ply')==spec['native_model_sha256']
    record.update(status='completed',seconds=time.monotonic()-start,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        final_hashes={n:ah(getattr(m,n).detach().cpu().numpy()) for n in PARAMS},gsfixer=False,reset_events=0,topology_events=0,camera_updates=0,exposure_updates=0)
    save(out/'run.json',record);print(json.dumps(dict(status='completed',scene=scene,arm=arm,seconds=record['seconds'])))
def evaluate(scene):
    import torch,cv2,lpips
    from PIL import Image
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from utils.loss_utils import ssim
    from evaluate_part12 import StandardRenderer,distortion_map
    from course_storage import BoundedFile
    torch.set_grad_enabled(False);network=lpips.LPIPS(net='vgg').cuda().eval();spec=read(BASE/'protocol.json')['sources'][scene]
    rgb=ROOT/'inputs/foundation_v1/evaluation_rgb'/scene;manifest=read(rgb/'manifest.json')
    assert all(sha(rgb/'images'/n)==manifest['sha256'][n] for n in manifest['names'])
    cams=ROOT/'results/n031_backend_camera_20261113/cameras'/scene/'baseline'
    labels=['F0']+['R_'+str(s) for s in STEPS]+['P_'+str(s) for s in STEPS[1:]]
    for label in labels:
        modelpath=BASE/scene/'F0.ply' if label=='F0' else BASE/scene/label.split('_')[0]/(label.split('_')[1]+'.ply')
        r=StandardRenderer.__new__(StandardRenderer);r.torch=torch;r.render_fn=render;r.model=GaussianModel(0);r.model.load_ply(str(modelpath))
        r.pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
        for camfile in sorted(cams.glob('global_*.npz')):
            ref=camfile.stem.removeprefix('global_');out=BASE/scene/'evaluation'/label/ref
            with np.load(camfile) as z:ev={k:z[k] for k in z.files}
            assert ev['names'].tolist()==manifest['names'];rows=[];w,h=int(ev['width']),int(ev['height']);selected=[0,len(ev['names'])//2,len(ev['names'])-1]
            for i,n in enumerate(ev['names']):
                k,rw,rh,mapping=distortion_map(ev['K'][i],ev['distortion'][i],w,h);pred=r.render(ev['poses'][i],k,rw,rh)
                if mapping is not None:
                    ar=cv2.remap(pred.permute(1,2,0).cpu().numpy(),mapping[...,0],mapping[...,1],cv2.INTER_LINEAR);pred=torch.tensor(ar,device='cuda').permute(2,0,1)
                with Image.open(rgb/'images'/str(n)) as im:gt=torch.tensor(np.array(im.convert('RGB')),device='cuda').permute(2,0,1).float()/255
                assert torch.isfinite(pred).all() and pred.shape==gt.shape
                rows.append(dict(name=str(n),psnr=float(-10*torch.log10((pred-gt).square().mean().clamp_min(1e-12))),ssim=float(ssim(pred,gt)),lpips=float(network(pred[None]*2-1,gt[None]*2-1))))
                if i in selected and label in ['F0','R_1000','P_1000']:
                    slot=out/f'sample{selected.index(i)}.png';arr=(torch.cat([gt,pred],2).permute(1,2,0).cpu().numpy()*255).round().astype('u1')
                    with slot.open('r+b') as f:Image.fromarray(arr).save(BoundedFile(f,slot.stat().st_size),format='PNG');length=f.tell();f.flush();os.fsync(f.fileno());f.truncate(length)
            summary=dict(status='completed',scene=scene,label=label,reference=ref,rows=rows,mean={k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','lpips']},
                camera_sha256=sha(camfile),model_sha256=sha(modelpath),test_rgb_sha256=manifest['sha256'],test_rgb_fitted=False)
            save(out/'summary.json',summary);print(json.dumps(dict(scene=scene,label=label,ref=ref,mean=summary['mean'])),flush=True)
def report():
    proto=read(BASE/'protocol.json');checks={};results={}
    checks['upstream_unchanged']=all(sha(ROOT/'vendor/gaussian-splatting'/p)==h for p,h in proto['upstream_sha256'].items())
    for scene in SCENES:
        spec=proto['sources'][scene];runs={a:read(BASE/scene/a/'run.json') for a in ['R','P']};rows={a:[json.loads(x) for x in (BASE/scene/a/'curve.jsonl').read_text().splitlines()] for a in ['R','P']}
        checks[scene+'_updates']=all(runs[a]['status']=='completed' and runs[a]['optimizer_updates']==1000 and len(rows[a])==1000 and [r['step'] for r in rows[a]]==list(range(1,1001)) for a in runs)
        checks[scene+'_samples']=all([r['uid'] for r in rows[a]]==spec['sample'] for a in runs)
        checks[scene+'_cameras']=read(BASE/scene/'R/camera_audit.json')==read(BASE/scene/'P/camera_audit.json')
        checks[scene+'_optimizer']=runs['R']['optimization']==runs['P']['optimization'] and runs['R']['renderer_sha256']==runs['P']['renderer_sha256']
        checks[scene+'_inherit']=runs['P']['initial_hashes']==runs['P']['original_hashes']
        checks[scene+'_fixed_points']=runs['R']['points']==runs['P']['points'] and all(r['points']==runs['P']['points'] for a in rows for r in rows[a])
        checks[scene+'_source']=sha(Path(spec['folder'])/'frontend/gaussians.ply')==spec['native_model_sha256']
        for a in runs:
            checks[scene+'_'+a+'_checkpoint_hashes']=all(sha(BASE/scene/a/(s+'.ply'))==h for s,h in runs[a]['checkpoints'].items())
        table={}
        for p in sorted((BASE/scene/'evaluation').glob('*/*/summary.json')):
            r=read(p);checks[scene+'_'+r['label']+'_'+r['reference']+'_mean']=all(abs(float(np.mean([x[k] for x in r['rows']]))-r['mean'][k])<1e-10 for k in r['mean'])
            table.setdefault(r['reference'],{})[r['label']]=r
        old=read(ROOT/'reports/n031_backend_camera_20261113/diagnostics_partial.json')['summary'][scene]['baseline']['native']
        differences={}
        for ref,t in table.items():
            checks[scene+'_'+ref+'_f0_reproduce']=all(abs(t['F0']['mean'][k]-old['global_'+ref]['mean'][k])<1e-4 for k in t['F0']['mean'])
            checks[scene+'_'+ref+'_eval_inputs']=all(t[l]['camera_sha256']==t['F0']['camera_sha256'] and t[l]['test_rgb_sha256']==t['F0']['test_rgb_sha256'] for l in t)
            differences[ref]={}
            for left,right in [('P_1000','F0'),('R_1000','F0'),('P_1000','R_1000')]:
                differences[ref][left+'-'+right]={k:t[left]['mean'][k]-t[right]['mean'][k] for k in t[left]['mean']}
        results[scene]=dict(metrics={ref:{l:r['mean'] for l,r in t.items()} for ref,t in table.items()},differences=differences,runs={a:dict(seconds=runs[a]['seconds'],points=runs[a]['points']) for a in runs})
    assert all(checks.values()),{k:v for k,v in checks.items() if not v}
    save(BASE/'completion_audit.json',dict(status='passed',checks=checks))
    save(BASE/'comparison.json',dict(status='completed',results=results,main_endpoint=1000,scope=proto['scope']));print(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','eval','report']);p.add_argument('--scene',choices=SCENES);p.add_argument('--arm',choices=['R','P']);p.add_argument('--usage',type=int);a=p.parse_args()
    if a.action=='prepare':prepare(a.usage)
    elif a.action=='train':train(a.scene,a.arm)
    elif a.action=='eval':evaluate(a.scene)
    else:report()
