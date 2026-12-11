"""Frozen paths, data split and camera preparation for Omega + R validation."""
from pathlib import Path
import hashlib
import json
import os
import types
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/omega_R_validation_20261113'
REPORT=ROOT/'reports/omega_R_validation_20261113'
OLD=ROOT/'results/n029_standard_3dgs_20261112'
FIX=ROOT/'results/n029_validity_retest_20261113'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
ARMS=['raw','omega']
STEPS=[1000,3000,7000,15000,30000]
UUID=os.environ.get('PROJ4_GPU_UUID', '')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2),encoding='utf-8')
def allocate(p,n):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,n);os.fsync(f.fileno());assert os.fstat(f.fileno()).st_blocks*512>=n

def reference_dir(scene):return OLD/scene/'evaluation_inputs' if scene=='re10k-1' else ROOT/'inputs/foundation_v1/evaluation_rgb'/scene

def source_spec(scene,arm):
    p=BASE/'sources'/scene/arm
    with np.load(p/'bundle/geometry.npz') as z:names=z['names'].tolist()
    from plyfile import PlyData
    v=PlyData.read(p/'frontend/gaussians.ply')['vertex']
    assert all(np.isfinite(v[n]).all() for n in v.data.dtype.names)
    assert not any(n.startswith('f_rest_') for n in v.data.dtype.names)
    assert read(p/'frontend/complete.json')['config']['model_params']['sh_degree']==0
    return dict(folder=str(p),names=names,native_model_sha256=sha(p/'frontend/gaussians.ply'),geometry_sha256=sha(p/'bundle/geometry.npz'),
                export_sha256=sha(p/'scene/export.json'),points=len(v))

def implementation(arm):
    template=ROOT/'scripts/native_transfer_pair.py';code=template.read_text(encoding='utf-8')
    for a,b in [("assert os.environ['CUDA_VISIBLE_DEVICES']=='6'","assert os.environ['CUDA_VISIBLE_DEVICES']=='4'"),
                ('opt.iterations=1000;','opt.iterations=30000;'),
                ("assert record['optimizer_updates']==1000","assert record['optimizer_updates']==30000")]:
        assert code.count(a)==1,(a,code.count(a));code=code.replace(a,b)
    m=types.ModuleType('n036_R');m.__file__=str(template)
    exec(compile(code,str(template),'exec'),m.__dict__)
    m.BASE=BASE/'runs'/arm;m.SCENES=SCENES;m.STEPS=[0]+STEPS
    return m

def update_sources():
    import random
    from evaluate_foundation_geometry import fit_and_export
    from evaluate_waymo_reference import calibration_composition
    sources={}
    for arm in ARMS:
        specs={}
        for scene in SCENES:
            spec=source_spec(scene,arm);sources[scene+'/'+arm]=spec
            rng=random.Random(42);stack=[];sample=[]
            for _ in range(30000):
                if not stack:stack=list(range(len(spec['names'])))
                sample.append(stack.pop(rng.randrange(len(stack))))
            specs[scene]=dict(**spec,sample=sample,sample_sha256=hashlib.sha256(np.array(sample,dtype='i4').tobytes()).hexdigest())
            with np.load(Path(spec['folder'])/'bundle/geometry.npz') as z:g={k:z[k] for k in z.files}
            with np.load(reference_dir(scene)/'reference_cameras.npz') as z:ref={k:z[k] for k in z.files}
            with np.load(BASE/'evaluation_rgb'/scene/'validation/reference.npz') as z:val={k:z[k] for k in z.files}
            assert g['names'].tolist()==ref['train_names'].tolist()==val['train_names'].tolist()
            for label,d,transform in [('validation',val,np.eye(4)),('test_packaged',ref,np.eye(4))]+([('test_conditional',ref,calibration_composition(ROOT/'results/waymo_intervention_trials_20261112/evaluation/FRONT/calib/000000.txt'))] if scene.startswith('waymo') else []):
                poses,fit=fit_and_export(g['c2w'],ref['train_poses']@transform,d['poses']@transform)
                output=BASE/'cameras'/scene/arm;output.mkdir(parents=True,exist_ok=True)
                np.savez(output/(label+'.npz'),poses=poses,names=d['names'],K=d['K'],distortion=d['distortion'],width=d['width'],height=d['height'])
                write(output/(label+'.json'),dict(policy=label,fit=fit,fit_uses='training reference camera centers only',camera_sha256=sha(output/(label+'.npz')),test_rgb_fitted=False))
        write(BASE/'runs'/arm/'protocol.json',dict(sources=specs))
    write(BASE/'prepared_sources.json',sources)
