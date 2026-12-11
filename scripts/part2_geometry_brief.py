"""Frozen-map Part2 geometry proxies, all N053 C/E/F pairs; GPU5 only.

No optimizer, generation, point deletion or map writes. Geometry uses the common
reference cameras BEFORE test-RGB pose fitting. Full is a surrogate, never GT.
"""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import time
import traceback
import numpy as np

ROOT=Path(os.environ['PROJECT_ROOT'])
SOURCE=ROOT/'results/n053_full_CEF_20261116'
BASE=ROOT/'results/part2_geometry_brief_20261116'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
ARMS=['C_topology','E_SH3_topology_reset','F_SH0_topology_reset']
E=ARMS[1]
MIB=1024**2


def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m


def source():return load(SOURCE/'runtime/n053_full_CEF.py','part2_geometry_source')


def read(p):
    p=Path(p)
    with p.open() as f:
        s=f.read(4096)
        if not s.strip('\x00 \r\n'):return None
        while True:
            try:return json.JSONDecoder().raw_decode(s.lstrip('\x00 \r\n'))[0]
            except json.JSONDecodeError:
                z=f.read(65536)
                if not z:raise
                s+=z


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*MIB),b''):h.update(b)
    return h.hexdigest()


def normal(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:normal(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [normal(v) for v in x]
    return x


def put(p,data):
    p=Path(p);assert len(data)<=p.stat().st_size,(str(p),len(data),p.stat().st_size)
    with p.open('r+b') as f:f.write(data);f.flush();os.fsync(f.fileno())


def write(p,data):
    b=json.dumps(normal(data),indent=2,ensure_ascii=False,allow_nan=False).encode();cap=Path(p).stat().st_size
    put(p,b+b' '*(cap-len(b)))


def npzw(p,**arrays):
    b=io.BytesIO();np.savez_compressed(b,**arrays);payload=b.getvalue();put(p,payload)
    return dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())


def npzr(p,meta):
    with Path(p).open('rb') as f:b=f.read(meta['bytes'])
    assert hashlib.sha256(b).hexdigest()==meta['sha256']
    with np.load(io.BytesIO(b)) as z:return {k:z[k] for k in z.files}


def csvout(p,rows):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);put(p,f.getvalue().encode())


def case_folder(scene,mode,arm):return SOURCE/'jobs'/f'{scene}__{mode}__s42/arms'/arm


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not BASE.exists()
    m=source();assert read(SOURCE/'status.json')['stage']=='completed'
    assert read(SOURCE/'completion_audit.json')['status']=='passed'
    cases=[];slots={'protocol.json':2*MIB,'status.json':128<<10,'storage.json':MIB,'progress.log':4*MIB,
                  'render_gates.json':MIB,'per_view.csv':2*MIB,'summary.csv':MIB,'voxel.csv':MIB,
                  'visibility.json':MIB,'manifest.json':2*MIB,'verification.json':2*MIB,
                  'runtime/part2_geometry_brief.py':len(Path(__file__).read_bytes())}
    for scene in SCENES:
        q=read(SOURCE/'jobs'/f'{scene}__sparse__s42/protocol.json');ref=m.npzr(q['evaluation_reference'])
        names=ref['names'].tolist();indices=sorted(set([0,len(names)//2,len(names)-1]+([names.index('000035.png')] if scene.startswith('waymo') else [])))
        for mode in ['full','sparse']:
            cp=read(SOURCE/'jobs'/f'{scene}__{mode}__s42/protocol.json')
            d=m.npzr(SOURCE/'jobs'/f'{scene}__{mode}__s42/data.npz',cp['data'])
            for arm in ARMS:
                test=read(case_folder(scene,mode,arm)/'test.json');step=test['selected_step']
                if mode=='full':run=read(case_folder(scene,mode,arm)/'run.json')
                else:run=read(Path(read(SOURCE/'sparse_selection_lock.json')['selected'][scene][arm]['cell']['folder'])/'run.json')
                model=cp['source'] if step==1000 else run['checkpoints'][str(step)]['path']
                assert sha(model)==test['model_sha256']
                points=cp['initial_points'] if step==1000 else run['checkpoints'][str(step)]['points']
                case=dict(scene=scene,mode=mode,arm=arm,step=step,model=model,model_sha256=test['model_sha256'],
                          points=points,storage_sh=0 if step==1000 else 3,active_sh=0 if step==1000 else run['checkpoints'][str(step)]['active_sh'],
                          train_views=len(cp['train_names']),extra_optimizer_seconds=run['seconds'],
                          fit=test['training_ate_original'],pose_source='initial_c2w (before query RGB fitting)',
                          test_reference=q['evaluation_reference'],test_reference_sha256=sha(q['evaluation_reference']),
                          test_rgb=q['test_rgb'],selected_preview_indices=indices,width=int(ref['width']),height=int(ref['height']))
                cases.append(case)
                if arm==E:
                    slots[f'clouds/{scene}__{mode}.npz']=int(points)*40+(128<<10)
                    for i in indices:
                        slots[f'frames/{scene}__{mode}__{i}.npz']=int(ref['width'])*int(ref['height'])*11+(128<<10)
        for i in indices:
            slots[f'gt/{scene}__{i}.png']=int(ref['width'])*int(ref['height'])*4+(128<<10)
            if scene.startswith('waymo'):slots[f'visibility/{scene}__{i}.npz']=int(ref['width'])*int(ref['height'])+(128<<10)
    BASE.mkdir()
    for rel,size in slots.items():m.allocate(BASE/rel,size)
    put(BASE/'runtime/part2_geometry_brief.py',Path(__file__).read_bytes())
    p=dict(status='prepared',gpu=5,gpu_uuid=m.UUID,cases=cases,arms=ARMS,
           checkpoint_source=str(SOURCE),launcher_sha256=sha(__file__),
           alpha_thresholds=[.1,.5,.9],gaussian_opacity_threshold=.05,
           depth='Expected camera Z = render(Z * contribution)/alpha, then multiply map-to-reference Sim3 scale; warp sums and alpha separately.',
           depth_roi='Paired Full alpha>=.9, finite positive depth; Sparse alpha>=.5; missing Sparse counts as a failure in reference-ROI recovery.',
           relative_depth_thresholds=[.05,.1,.2],voxel_width_fractions=[.02,.05,.1],voxel_extra_waymo_width=.1,
           voxel='Opacity>.05 Gaussian-center overlap, common Full-E 1-99% reference bbox; two grid origins; exact and one-cell Chebyshev tolerance, precision+recall.',
           camera_policy='Same query filenames and reference poses, each mapped by its fixed shared-anchor Sim3. Geometry never uses RGB-optimized query cameras.',
           visibility='Waymo fixed first/middle/last plus prior turn frame000035, 2px query grid; Full-E expected-depth agreement<10% at the20 sparse reference training cameras. Model proxy, not independent visibility truth.',
           scope='No GT geometry. Full is a model-derived surrogate. Alpha saturation, floaters and expected-depth blending can confound these proxies. No training, generation, permanent editing or query-RGB geometry fitting.')
    write(BASE/'protocol.json',p);write(BASE/'status.json',dict(stage='prepared',gpu=5,cases=len(cases)))
    physical=sum((BASE/f).stat().st_blocks*512 for f in slots)
    write(BASE/'storage.json',dict(status='all_outputs_actually_preallocated',physical_reserved_bytes=physical,logical_bytes=sum(slots.values()),slots=slots))
    print('PREPARED',len(cases),physical,flush=True)


def map_to_ref(x,fit):return float(fit['scale'])*x@np.asarray(fit['rotation']).T+np.asarray(fit['translation'])


def ref_to_map_pose(c,fit):
    c=np.asarray(c);R=np.asarray(fit['rotation']);t=np.asarray(fit['translation']);s=float(fit['scale'])
    out=c.copy();out[:3,:3]=R.T@c[:3,:3];out[:3,3]=R.T@(c[:3,3]-t)/s;return out


def renderer(case,worker):
    from n038_pose_eval_v2 import load_renderer
    r=load_renderer(dict(model=case['model'],degree=case['storage_sh'],camera_unit_divisor=1.))
    r.model.active_sh_degree=case['active_sh']
    for a in worker.PARAMS:getattr(r.model,a).requires_grad_(False);getattr(r.model,a).grad=None
    return r


def maps(r,worker,pose,K,w,h,mapping,scale,gate=False):
    import torch,cv2
    with torch.no_grad():
        c=torch.tensor(pose,device='cuda',dtype=torch.float32);world=torch.linalg.inv(c)
        rgb=worker.joint_render(r.model,world,K,w,h)['render']
        one=torch.ones_like(r.model.get_xyz)
        a=worker.joint_render(r.model,world,K,w,h,colors=one)['render']
        z=(r.model.get_xyz@world[2,:3]+world[2,3]).clamp_min(0)
        zsum=worker.joint_render(r.model,world,K,w,h,colors=z[:,None].expand(-1,3).contiguous())['render'][0]
        gates={}
        if gate:
            native=worker.native(r.model,world,K,w,h)['render']
            gates['rgb_forward_mae']=float((rgb-native).abs().mean());assert gates['rgb_forward_mae']<2e-5
            two=worker.joint_render(r.model,world,K,w,h,colors=2*one)['render']
            gates['constant_depth_max_error']=float((two-2*a).abs().max());assert gates['constant_depth_max_error']<2e-5
            gates['alpha_channel_error']=float((a-a[:1]).abs().max());assert gates['alpha_channel_error']<1e-6
        rgb=rgb.permute(1,2,0).cpu().numpy();a=a[0].cpu().numpy();zsum=zsum.cpu().numpy()
    if mapping is not None:
        rgb=cv2.remap(rgb,mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
        a=cv2.remap(a,mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
        zsum=cv2.remap(zsum,mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
    assert np.isfinite(a).all() and a.min()>-1e-5 and a.max()<1.0001
    depth=np.full_like(a,np.nan);valid=(a>1e-5)&np.isfinite(zsum)&(zsum>0)
    depth[valid]=zsum[valid]/a[valid]*float(scale)
    return dict(rgb=np.round(rgb.clip(0,1)*255).astype('u1'),alpha=a.astype('f4'),depth=depth.astype('f4')),gates


def cloud(r,case):
    xyz=r.model.get_xyz.detach().cpu().numpy();op=r.model.get_opacity.detach().cpu().numpy().ravel()
    rgb=(r.model.get_features.detach().cpu().numpy()[:,0,:]*.28209479177387814+.5).clip(0,1)
    return dict(xyz=map_to_ref(xyz.astype('f8'),case['fit']),rgb=rgb.astype('f4'),opacity=op.astype('f4'))


def voxel_pair(full,sparse,lo,hi,h,phase):
    from scipy.spatial import cKDTree
    origin=lo+phase*h
    def grid(c):
        x=c['xyz'];mask=(c['opacity']>.05)&np.all((x>=lo)&(x<=hi),axis=1)
        return np.unique(np.floor((x[mask]-origin)/h).astype('i8'),axis=0),int(mask.sum())
    f,nf=grid(full);s,ns=grid(sparse);assert len(f) and len(s)
    sf=cKDTree(s).query(f,k=1,p=np.inf,workers=4)[0]
    fs=cKDTree(f).query(s,k=1,p=np.inf,workers=4)[0]
    rec=float(np.mean(sf<=1));prec=float(np.mean(fs<=1))
    return dict(h=float(h),origin_phase=float(phase),full_voxels=len(f),sparse_voxels=len(s),full_points_inside=nf,sparse_points_inside=ns,
                recall_exact=float(np.mean(sf==0)),precision_exact=float(np.mean(fs==0)),recall_1cell=rec,precision_1cell=prec,
                f1_1cell=2*rec*prec/max(rec+prec,1e-12))


def run():
    import torch,cv2
    from PIL import Image
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    torch.set_num_threads(4);torch.set_grad_enabled(False)
    m=source();p=read(BASE/'protocol.json');assert sha(__file__)==p['launcher_sha256'];assert int(m.gpu()[2])<100
    manifest={'clouds':{},'frames':{},'visibility':{}};rows=[];vox=[];gates=[];visibility={};pointrows=[]
    try:
        for scene in SCENES:
            by={(c['mode'],c['arm']):c for c in p['cases'] if c['scene']==scene}
            q=read(SOURCE/'jobs'/f'{scene}__sparse__s42/protocol.json');d=m.npzr(SOURCE/'jobs'/f'{scene}__sparse__s42/data.npz',q['data'])
            ref=m.npzr(q['evaluation_reference']);B=float(np.median(np.linalg.norm(np.diff(d['reference_train'][:,:3,3],axis=0),axis=1)))
            worker=m.core(scene+'__full__s42')
            from evaluate_part12 import distortion_map
            # Fixed display/voxel bounds from Full E before reading any comparative proxy result.
            r=renderer(by['full',E],worker);c=cloud(r,by['full',E]);lo,hi=np.quantile(c['xyz'][c['opacity']>.05],[.01,.99],axis=0)
            del r;torch.cuda.empty_cache()
            for arm in ARMS:
                fullcase,sparsecase=by['full',arm],by['sparse',arm]
                write(BASE/'status.json',dict(stage='running',scene=scene,arm=arm,gpu=5,pid=os.getpid()))
                fr=renderer(fullcase,worker);sr=renderer(sparsecase,worker)
                fc=cloud(fr,fullcase);sc=cloud(sr,sparsecase)
                for mode,c,case in [('full',fc,fullcase),('sparse',sc,sparsecase)]:
                    pointrows.append(dict(scene=scene,mode=mode,arm=arm,points=len(c['xyz']),points_opacity_gt005=int((c['opacity']>.05).sum()),extra_optimizer_seconds=case['extra_optimizer_seconds'],train_views=case['train_views'],ate=case['fit']['ate_reference_units']))
                    if arm==E:
                        key=scene+'__'+mode;manifest['clouds'][key]=npzw(BASE/'clouds'/(key+'.npz'),**c,train_poses_ref=map_to_ref(d['train_poses'][:,:3,3],case['fit']) if mode=='sparse' else map_to_ref(m.npzr(SOURCE/'jobs'/f'{scene}__full__s42/data.npz',read(SOURCE/'jobs'/f'{scene}__full__s42/protocol.json')['data'])['train_poses'][:,:3,3],case['fit']),reference_train_centers=d['reference_train'][:,:3,3],bbox_lo=lo,bbox_hi=hi)
                widths=[(.02*B,'0.02B'),(.05*B,'0.05B'),(.1*B,'0.10B')]+([(.1,'0.1_conditional_m')] if scene.startswith('waymo') else [])
                for h,label in widths:
                    for phase in [0,.5]:vox.append(dict(scene=scene,arm=arm,baseline_reference_units=B,width_label=label,**voxel_pair(fc,sc,lo,hi,h,phase)))
                ft=read(case_folder(scene,'full',arm)/'test.json');st=read(case_folder(scene,'sparse',arm)/'test.json')
                assert [r['name'] for r in ft['rows']]==[r['name'] for r in st['rows']]==ref['names'].tolist()
                for i,name in enumerate(ref['names'].tolist()):
                    K,w,h,mapping=distortion_map(ref['K'][i],ref['distortion'][i],int(ref['width']),int(ref['height']))
                    ff,fg=maps(fr,worker,np.asarray(ft['rows'][i]['initial_c2w']),K,w,h,mapping,fullcase['fit']['scale'],gate=i==0)
                    ss,sg=maps(sr,worker,np.asarray(st['rows'][i]['initial_c2w']),K,w,h,mapping,sparsecase['fit']['scale'],gate=i==0)
                    if i==0:gates.extend([dict(scene=scene,arm=arm,mode=mode,**g) for mode,g in [('full',fg),('sparse',sg)]])
                    roi=(ff['alpha']>=.9)&np.isfinite(ff['depth'])&(ff['depth']>0)
                    good=(ss['alpha']>=.5)&np.isfinite(ss['depth'])&(ss['depth']>0)&roi
                    rel=np.full_like(ff['depth'],np.nan);rel[good]=abs(ss['depth'][good]-ff['depth'][good])/ff['depth'][good]
                    row=dict(scene=scene,arm=arm,name=name,full_ref_roi_fraction=float(roi.mean()),
                             sparse_valid_on_full_roi=float(good.sum()/max(roi.sum(),1)),
                             absrel_median_joint=float(np.median(rel[good])) if good.any() else None)
                    for tau in [.05,.1,.2]:row['reference_recovery_'+str(tau)]=float(((rel<tau)&good).sum()/max(roi.sum(),1))
                    for mode,img in [('full',ff),('sparse',ss)]:
                        for tau in [.1,.5,.9]:row[mode+'_coverage_'+str(tau)]=float((img['alpha']>=tau).mean())
                        row[mode+'_mean_alpha']=float(img['alpha'].mean())
                    rows.append(row)
                    if arm==E and i in fullcase['selected_preview_indices']:
                        for mode,img in [('full',ff),('sparse',ss)]:
                            key=f'{scene}__{mode}__{i}'
                            manifest['frames'][key]=npzw(BASE/'frames'/(key+'.npz'),**img,reference_pose=ref['poses'][i],K=ref['K'][i],distortion=ref['distortion'][i],name=np.asarray(name))
                        with Image.open(Path(q['test_rgb'])/name) as gt:
                            b=io.BytesIO();gt.convert('RGB').save(b,format='PNG');put(BASE/'gt'/f'{scene}__{i}.png',b.getvalue())
                if scene.startswith('waymo') and arm==E:
                    queries={}
                    for i in fullcase['selected_preview_indices']:
                        key=f'{scene}__full__{i}';f=npzr(BASE/'frames'/(key+'.npz'),manifest['frames'][key]);spimg=npzr(BASE/'frames'/f'{scene}__sparse__{i}.npz',manifest['frames'][f'{scene}__sparse__{i}'])
                        yy,xx=np.mgrid[0:f['alpha'].shape[0]:2,0:f['alpha'].shape[1]:2];uv=np.stack([xx,yy],axis=-1).astype('f8')
                        rays=cv2.undistortPoints(uv.reshape(-1,1,2),f['K'],f['distortion']).reshape(*xx.shape,2)
                        z=f['depth'][::2,::2];cam=np.concatenate([rays,np.ones((*xx.shape,1))],axis=-1)*z[...,None]
                        world=cam@f['reference_pose'][:3,:3].T+f['reference_pose'][:3,3]
                        valid=(f['alpha'][::2,::2]>=.9)&np.isfinite(z)&(z>0)
                        sd=spimg['depth'][::2,::2];mismatch=valid&((spimg['alpha'][::2,::2]<.5)|~np.isfinite(sd)|(abs(sd-z)/np.maximum(z,1e-12)>.1))
                        queries[i]=dict(world=world,valid=valid,mismatch=mismatch,frusta=np.zeros(xx.shape,'u1'),support=np.zeros(xx.shape,'u1'))
                    for j,T in enumerate(d['reference_train']):
                        pose=ref_to_map_pose(T,fullcase['fit']);tw,th=map(int,d['train_sizes'][j])
                        im,_=maps(fr,worker,pose,d['train_K'][j],tw,th,None,fullcase['fit']['scale'])
                        inv=np.linalg.inv(T)
                        for obj in queries.values():
                            pc=obj['world']@inv[:3,:3].T+inv[:3,3];z=pc[...,2]
                            pu=pc@d['train_K'][j].T
                            u=np.rint(np.nan_to_num(pu[...,0]/np.maximum(z,1e-12),nan=-1,posinf=-1,neginf=-1).clip(-1e9,1e9)).astype('i8');v=np.rint(np.nan_to_num(pu[...,1]/np.maximum(z,1e-12),nan=-1,posinf=-1,neginf=-1).clip(-1e9,1e9)).astype('i8')
                            inside=obj['valid']&(z>0)&(u>=0)&(u<tw)&(v>=0)&(v<th)
                            obj['frusta']+=inside.astype('u1');u=u.clip(0,tw-1);v=v.clip(0,th-1)
                            dz=im['depth'][v,u];agree=inside&(im['alpha'][v,u]>=.9)&np.isfinite(dz)&(abs(dz-z)/np.maximum(z,1e-12)<.1)
                            obj['support']+=agree.astype('u1')
                    for i,obj in queries.items():
                        key=f'{scene}__{i}';manifest['visibility'][key]=npzw(BASE/'visibility'/(key+'.npz'),frusta=obj['frusta'],support=obj['support'],roi=obj['valid'],mismatch=obj['mismatch'])
                        roi=obj['valid'];mm=obj['mismatch'];visibility[key]=dict(query_step=2,full_roi_pixels=int(roi.sum()),mismatch_pixels=int(mm.sum()),
                              full_roi_no_frustum=float(((obj['frusta']==0)&roi).sum()/max(roi.sum(),1)),
                              full_roi_no_depth_support=float(((obj['support']==0)&roi).sum()/max(roi.sum(),1)),
                              mismatch_no_depth_support=float(((obj['support']==0)&mm).sum()/max(mm.sum(),1)),
                              mismatch_two_plus_depth_support=float(((obj['support']>=2)&mm).sum()/max(mm.sum(),1)))
                del fr,sr;torch.cuda.empty_cache()
                print('GEOMETRY_PAIR_DONE',scene,arm,flush=True)
        checks={}
        for c in p['cases']:checks[c['scene']+'/'+c['mode']+'/'+c['arm']+'/map_sha_unchanged']=sha(c['model'])==c['model_sha256']
        checks['all_render_gates']=all(x['rgb_forward_mae']<2e-5 and x['constant_depth_max_error']<2e-5 for x in gates)
        checks['114_common_query_pairs']=len(rows)==3*(10+9+19)
        assert all(checks.values()),checks
        summary=[]
        for s in SCENES:
            for arm in ARMS:
                rr=[r for r in rows if r['scene']==s and r['arm']==arm]
                vals={k:float(np.mean([r[k] for r in rr if r[k] is not None])) for k in rr[0] if k not in ['scene','arm','name']}
                summary.append(dict(scene=s,arm=arm,test_frames=len(rr),**vals))
        csvout(BASE/'per_view.csv',rows);csvout(BASE/'summary.csv',summary);csvout(BASE/'voxel.csv',vox)
        write(BASE/'visibility.json',visibility);write(BASE/'manifest.json',dict(**manifest,point_summary=pointrows))
        write(BASE/'render_gates.json',dict(status='passed',gates=gates))
        write(BASE/'verification.json',dict(status='passed',checks=checks,map_updates=0,geometry_uses_test_rgb_pose=False,views_rendered=2*len(rows),voxel_rows=len(vox)))
        write(BASE/'status.json',dict(stage='completed',gpu=5,pid=os.getpid(),paired_queries=len(rows),maps=18,at_ns=time.time_ns()))
        print('ALL_GEOMETRY_DONE',len(rows),flush=True)
    except BaseException:
        write(BASE/'status.json',dict(stage='failed',gpu=5,error=traceback.format_exc(),at_ns=time.time_ns()));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','run']);args=ap.parse_args()
    if args.phase=='prepare':prepare()
    else:run()
