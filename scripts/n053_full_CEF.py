"""N053: Full C/E/F versus the matching seed42 Sparse N049 continuations.

Only GPU5. Reuse immutable R1000 inputs and the exact frozen N049 math.
Reserve every output before CUDA; keep all validation choices independent of test.
"""
from pathlib import Path
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
BASE = ROOT/'results/n053_full_CEF_20261116'
N049 = ROOT/'results/n049_CEF_multiseed_20261116'
PARENT = ROOT/'results/n049_topology_followup_20261115'
N051 = ROOT/'results/n051_full_sparse_20261116'
N052 = ROOT/'results/n052_full_sparse_R_20261116'
SCENES = ['dl3dv-2', 're10k-1', 'waymo-405841']
STEPS = [1000, 3000, 7000, 15000, 30000]
ARMS = {
    'C_topology': dict(sh=0, topology=True, reset=False),
    'E_SH3_topology_reset': dict(sh=3, topology=True, reset=True),
    'F_SH0_topology_reset': dict(sh=0, topology=True, reset=True),
}
UUID = os.environ.get('PROJ4_GPU_UUID', '')
MIB = 1024**2


def read(p):
    with Path(p).open() as f:
        s = f.read(4096)
        if not s.strip('\x00 \r\n'): return None
        while True:
            try: return json.JSONDecoder().raw_decode(s.lstrip('\x00 \r\n'))[0]
            except json.JSONDecodeError:
                z = f.read(65536)
                if not z: raise
                s += z


def sha(p, n=None):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        while n is None or n > 0:
            b = f.read(8*MIB if n is None else min(n, 8*MIB))
            if not b: break
            h.update(b)
            if n is not None: n -= len(b)
    assert n is None or n == 0
    return h.hexdigest()


def ah(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def npzr(p, meta=None):
    if meta:
        with Path(p).open('rb') as f: b = f.read(meta['bytes'])
        assert hashlib.sha256(b).hexdigest() == meta['sha256']
        src = io.BytesIO(b)
    else: src = p
    with np.load(src) as z: return {k: z[k] for k in z.files}


def npzb(**d):
    f = io.BytesIO(); np.savez(f, **d); return f.getvalue()


def put(p, b):
    p = Path(p); cap = p.stat().st_size
    assert len(b) <= cap, (str(p), len(b), cap)
    with p.open('r+b') as f: f.write(b); f.flush(); os.fsync(f.fileno())


def write(p, d):
    b = json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False).encode()
    cap = Path(p).stat().st_size
    assert len(b) <= cap, (str(p), len(b), cap)
    put(p, b+b' '*(cap-len(b)))


def allocate(p, n):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as f: os.posix_fallocate(f.fileno(), 0, n); os.fsync(f.fileno())


def load(p, name):
    sp = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def gpu():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    row = next(x.split(', ') for x in out.splitlines() if x.startswith('5,'))
    assert row[1] == UUID
    return row


def cells(scene):
    q = read(N049/'protocol.json')
    a = [x for x in q['matrix'] if x['scene'] == scene and x['family'] == 'raw' and x['seed'] == 42 and x['arm'] in ARMS]
    assert len(a) == 3 and {x['arm'] for x in a} == set(ARMS)
    return {x['arm']: x for x in a}


def prepare():
    from scipy.spatial.transform import Rotation
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not BASE.exists()
    assert read(N051/'status.json')['stage'] == read(N052/'status.json')['stage'] == 'completed'
    parent = read(PARENT/'protocol.json'); n51 = read(N051/'protocol.json'); n52 = read(N052/'protocol.json')
    runtime = {n: (PARENT/'runtime'/n).read_bytes() for n in parent['frozen_runtime_sha256']}
    assert all(hashlib.sha256(b).hexdigest() == parent['frozen_runtime_sha256'][n] for n, b in runtime.items())
    runtime['n053_full_CEF.py'] = Path(__file__).read_bytes()
    plans = []; audits = []
    colmap = load(ROOT/'vendor/gaussian-splatting/scene/colmap_loader.py', 'n053_colmap')
    for scene in SCENES:
        canonical = PARENT/'jobs'/f'{scene}__raw__s42'
        q = read(canonical/'protocol.json'); d0 = npzr(canonical/'data.npz', q['data'])
        assert q['steps'] == STEPS and q['new_updates'] == 29000 and q['total_updates'] == 30000
        assert read(canonical/'risk.json')['status'] == 'disabled'
        s = n51['scenes'][scene]; tr = npzr(N051/'jobs'/scene/'full/trajectory.npz')
        assert tr['names'].tolist() == s['names']
        src52 = Path(n52['sources'][scene]['folder']); geom = npzr(src52/'bundle/geometry.npz')
        assert geom['names'].tolist() == s['names']
        run52 = read(N052/'runs'/scene/'R/run.json')
        assert run52['status'] == 'completed' and run52['optimizer_updates'] == 30000
        assert run52['source_sha256'] == read(N051/'jobs'/scene/'full/complete.json')['map_sha256']
        assert run52['optimization'] == q['optimization']
        byname = {v.name: v for v in colmap.read_extrinsics_text(str(src52/'scene/sparse/0/images.txt')).values()}
        poses = []
        for name in s['names']:
            e = byname[name]; w = np.eye(4); w[:3, :3] = colmap.qvec2rotmat(e.qvec); w[:3, 3] = e.tvec
            raw = np.linalg.inv(tr['poses'][s['names'].index(name)])
            # Match the exact existing R export, which projects accumulated near-rotations onto SO(3).
            assert np.max(abs(w[:3,:3]-Rotation.from_matrix(raw[:3,:3]).as_matrix())) < 1e-10
            assert np.max(abs(w[:3,3]-raw[:3,3])) < 1e-10
            poses.append(np.linalg.inv(w))
        poses = np.asarray(poses)
        export_difference = float(np.max(abs(poses-tr['poses'])))
        anchors = [s['names'].index(n) for n in s['sparse_names']]
        assert s['sparse_names'] == q['train_names']
        anchor_poses = poses[anchors]
        refpath = N051/'jobs'/scene/'test_reference.npz'
        assert sha(refpath) == s['test_reference_sha256']
        ref = npzr(refpath); assert ref['names'].tolist() == s['test']
        assert len(ref['names']) == {'dl3dv-2': 10, 're10k-1': 9, 'waymo-405841': 19}[scene]
        assert len(d0['val_names']) == 5
        assert set(s['names']).isdisjoint(set(s['test']) | set(d0['val_names'].tolist()))
        sparse_cells = cells(scene)
        for arm, cell in sparse_cells.items():
            cq = read(cell['protocol'])
            assert cq['arms'][cell['stored_arm']] == ARMS[arm]
            for k in ['source_sha256', 'optimization', 'spatial_lr_scale', 'topology', 'loss', 'clock', 'sample_sha256']:
                assert cq[k] == q[k], (scene, arm, k)
        for mode in ['full', 'sparse']:
            p = copy.deepcopy(q); d = copy.deepcopy(d0); ident = scene+'__'+mode+'__s42'
            count = q['initial_points']
            if mode == 'full':
                source = N052/'runs'/scene/'R/1000.ply'
                assert sha(source) == run52['checkpoints']['1000']
                names = s['names']; rgb = src52/'scene/images'; count = n52['sources'][scene]['points']
                p.update(source=str(source), source_sha256=sha(source), source_scene=str(src52),
                         train_rgb=str(rgb), train_names=names, train_hash={n: sha(rgb/n) for n in names},
                         initial_points=count, spatial_lr_scale=run52['spatial_lr_scale'])
                d.update(train_names=np.asarray(names), train_poses=poses, train_K=geom['K'], train_sizes=geom['sizes'],
                         schedule=np.asarray(n52['sources'][scene]['sample'][1000:30000], dtype='i4'), anchor_poses=anchor_poses)
            else:
                d['anchor_poses'] = d['train_poses'].copy()
                assert sha(p['source']) == p['source_sha256']
            assert len(d['schedule']) == 29000 and d['schedule'].min() >= 0 and d['schedule'].max() < len(d['train_names'])
            assert all(sha(Path(p['train_rgb'])/n) == p['train_hash'][n] for n in p['train_names'])
            p['topology']['cap_points'] = 4*count
            p['selection']['translation_unit'] = float(np.median(np.linalg.norm(np.diff(d['anchor_poses'][:, :3, 3], axis=0), axis=1)))
            p['selection']['camera_alignment'] = 'Global Sim3 from the same sparse-anchor names for Full and Sparse; each map uses its own estimated shared anchors.'
            p.update(node_ids=['N053'], seed=42, mode=mode, arms=copy.deepcopy(ARMS),
                     camera_sha256=ah(d['train_poses']), sample_sha256=ah(d['schedule']),
                     evaluation_reference=str(refpath), evaluation_reference_sha256=sha(refpath),
                     test_names=ref['names'].tolist(), test_rgb=str(ROOT/'results/n050_CEF_full_eval_20261116/scenes'/scene/'rgb') if scene.startswith('waymo') else q['test_rgb'],
                     role='full_input_density_CEF' if mode == 'full' else 'read_only_sparse_re_evaluation',
                     risk=dict(disabled=True), gpu=5, gpu_uuid=UUID,
                     source_alignment_anchors=s['sparse_names'], paired_sparse_cells=sparse_cells,
                     scope='seed42 raw frontend only; 1k warmup plus29k continuation; no Omega/generation/pose changes')
            p['test_expected_hash'] = {n: sha(Path(p['test_rgb'])/n) for n in p['test_names']}
            assert set(p['train_names']).isdisjoint(set(p['test_names']) | set(p['validation_hash']))
            payload = npzb(**d)
            p['data'] = dict(bytes=len(payload), reserved=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            p['worker_sha256'] = parent['frozen_runtime_sha256']['worker.py']
            p['runtime_sha256'] = {n: h for n, h in parent['frozen_runtime_sha256'].items() if n != 'worker.py'}
            plans.append(dict(id=ident, scene=scene, mode=mode, p=p, data=payload, count=count))
            audits.append(dict(job=ident, train_views=len(p['train_names']), points=count,
                               source_sha256=p['source_sha256'], sample_sha256=p['sample_sha256'],
                               validation_views=5, test_views=len(p['test_names']), updates=29000,
                               common_anchor_count=len(p['source_alignment_anchors']), test_rgb_used_for_selection=False))
            audits[-1]['existing_R_export_vs_raw_trajectory_max_abs'] = export_difference if mode=='full' else None
    slots = {'protocol.json':2*MIB, 'status.json':128<<10, 'storage.json':MIB, 'admission.json':2*MIB,
             'preflight.json':MIB, 'selection_lock.json':MIB, 'sparse_selection_lock.json':MIB,
             'summary.json':4*MIB, 'verification.json':4*MIB, 'comparison.csv':MIB,
             'validation.csv':MIB, 'paired_deltas.csv':MIB, 'queue.log':4*MIB, 'queue.lock':4096,
             'emergency.reserve':512*MIB}
    for n, b in runtime.items(): slots['runtime/'+n] = len(b)
    maxpoints = max(4*x['count'] for x in plans if x['mode'] == 'full')
    rolling = ((maxpoints*1000+32*MIB+MIB-1)//MIB)*MIB
    for i in [0, 1]:
        slots[f'rolling/checkpoint_{i}.bin'] = rolling; slots[f'rolling/checkpoint_{i}.json'] = 256<<10
    for x in plans:
        pre = 'jobs/'+x['id']+'/'
        for n, cap in [('protocol.json',2*MIB), ('gate.json',256<<10), ('gate.log',MIB), ('common_validation.json',MIB)]: slots[pre+n] = cap
        slots[pre+'data.npz'] = len(x['data'])
        if x['mode'] == 'full':
            slots[pre+'risk.npz'] = 20*x['count']+65536; slots[pre+'risk.json'] = 64<<10
        for arm in ARMS:
            ap = pre+'arms/'+arm+'/'
            for n, cap in [('evaluation.json',2*MIB), ('eval.log',MIB), ('test.json',2*MIB), ('test.log',MIB)]: slots[ap+n] = cap
            if x['mode'] != 'full': continue
            for n, cap in [('run.json',2*MIB), ('status.json',128<<10), ('curve.jsonl',2*MIB), ('train.log',MIB), ('preflight.json',256<<10), ('preflight.log',MIB)]: slots[ap+n] = cap
            cap = ((4*x['count']*248+2*MIB+MIB-1)//MIB)*MIB
            for step in STEPS[1:]:
                slots[ap+f'{step}.ply'] = cap; slots[ap+f'{step}_poses.npz'] = 256<<10
    BASE.mkdir()
    for n, cap in slots.items(): allocate(BASE/n, cap)
    for n, b in runtime.items(): put(BASE/'runtime'/n, b)
    for x in plans:
        out = BASE/'jobs'/x['id']; (out/'runtime').symlink_to(BASE/'runtime', target_is_directory=True)
        put(out/'data.npz', x['data']); write(out/'protocol.json', x['p'])
        if x['mode'] == 'full':
            b = npzb(base=np.zeros(x['count'],'f4'), xyz0=np.zeros((x['count'],3),'f4'), ell=np.ones(x['count'],'f4'))
            put(out/'risk.npz',b); write(out/'risk.json',dict(status='disabled',data=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())))
            for arm in ARMS: (out/'arms'/arm/'rolling').symlink_to(BASE/'rolling', target_is_directory=True)
    protocol = dict(node='N053',gpu=5,gpu_uuid=UUID,seed=42,scenes=SCENES,arms=ARMS,steps=STEPS,
                    jobs=[dict(id=x['id'],scene=x['scene'],mode=x['mode']) for x in plans],
                    frozen_runtime_sha256={n:hashlib.sha256(b).hexdigest() for n,b in runtime.items()},
                    launcher_sha256=sha(__file__), sparse_parent=str(N049), input_parent=str(N051), warmup_parent=str(N052),
                    training='Exact unmodified N049 train/model/render/topology/reset functions. Full and Sparse use their own immutable R1000, fresh Adam,29k new updates, clock1001..30000.',
                    selection='Five disjoint validation images;100 frozen-map pose steps; min mean .8L1+.2DSSIM; earliest step on ties. All9 Full selections locked before any Full test.',
                    sparse_policy='Reuse N049 seed42 raw C/E/F training and validation, wait for parent global selection lock, then re-evaluate selected maps on the same10/9/19 common test views. No GPU4/6 modifications.',
                    fairness='Equal optimization updates and per-step recipe, not equal input information or wall time. Point cap is4x own initial count; spatial LR scale is derived by the same R scene rule.',
                    scope='Raw frontend only, seed42; no generated targets or GSFixer; common heldout evaluation, not full nontraining query coverage. Waymo fixed conditional reference, Re packaged indexing preserved.')
    write(BASE/'protocol.json',protocol)
    physical=sum((BASE/n).stat().st_blocks*512 for n in slots)
    write(BASE/'storage.json',dict(status='all_outputs_physically_reserved',logical_bytes=sum(slots.values()),physical_bytes_at_prepare=physical,slots=slots,
                                 method='posix_fallocate per output, in-place bounded writes, dedicated shared Adam double buffer, no shared filler promise',quota='2TB user quota; allocation success, not df/du, is admission evidence'))
    write(BASE/'status.json',dict(stage='prepared',gpu=5,full_training_arms=9,sparse_re_evaluations=9))
    write(BASE/'admission.json',dict(status='pending_independent_gate',audits=audits,training_math_changed=False))
    print(json.dumps(dict(stage='prepared',physical_bytes=physical,logical_bytes=sum(slots.values()))),flush=True)


def assert_runtime():
    p=read(BASE/'protocol.json')
    assert sha(__file__)==p['launcher_sha256']
    assert all(sha(BASE/'runtime'/n)==h for n,h in p['frozen_runtime_sha256'].items())
    return p


def core(job):
    assert_runtime(); out=BASE/'jobs'/job
    sys.path.insert(0,str(BASE/'runtime')); sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    m=load(BASE/'runtime/worker.py','n053_immutable_worker'); m.ROOT=ROOT; m.BASE=out
    p=read(out/'protocol.json'); m.ARMS=p['arms']; m.SCENE=p['scene']; m.read=read; m.write=write
    # Only replace environment/input admission; all training and evaluation math stays byte-identical.
    def context():
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
        assert os.environ.get('TORCH_HOME')==str(ROOT/'.cache/torch')
        assert_runtime(); assert sha(p['source'])==p['source_sha256']
        import torch
        torch.set_num_threads(4); random.seed(p['seed']); np.random.seed(p['seed']); torch.manual_seed(p['seed'])
        return p,npzr(out/'data.npz',p['data'])
    m.context=context
    return m


def gate(job):
    m=core(job); p,d=m.context(); import torch
    assert p['mode']=='full'
    model=m.model_load(p); i=0; K=d['train_K'][i]; w,h=map(int,d['train_sizes'][i])
    world=torch.tensor(np.linalg.inv(d['train_poses'][i]),dtype=torch.float32,device='cuda'); errors=[]
    for sh in [0,3]:
        model.active_sh_degree=sh
        a=m.native(model,world,K,w,h)['render']; b=m.joint_render(model,world,K,w,h)['render']
        error=float((a-b).abs().mean()); assert error<2e-5; errors.append(error); del a,b
    model.active_sh_degree=0; pack=m.joint_render(model,world,K,w,h)
    pack['render'].square().mean().backward(); model.optimizer.step()
    with torch.no_grad():
        model.xyz_gradient_accum[:]=.001; model.denom[:]=1
        ev=m.controlled_topology(model,dict(p['topology'],cap_points=len(model._xyz)+32),pack['radii'])
        assert ev['selected']==32
        model.reset_opacity(); assert float(model.get_opacity.max())<=.010001
    assert sha(p['source'])==p['source_sha256']
    write(m.BASE/'gate.json',dict(status='passed',gpu=5,native_forward_mae=errors,topology=ev,reset=True,source_unchanged=True,
                               numerical_gradient_gate_reused=str(ROOT/'results/part2_mechanism_suite_20261115/gate.json'),math_sha256=sha(BASE/'runtime/worker.py')))


def validate(job,arm):
    m=core(job);p,d=m.context(); assert p['mode']=='full'
    out=m.BASE/'arms'/arm; run=read(out/'run.json'); assert run['status']=='completed'
    de=copy.deepcopy(d); de['train_poses']=d['anchor_poses']
    common=m.BASE/'common_validation.json'
    old=read(common)
    if not old:
        write(common,m.evaluate_case(p,de,p['source'],0,de['train_poses'],'validation'))
    value=dict(status='running',arm=arm,candidates={'1000':read(common)})
    for step in STEPS[1:]:
        info=run['checkpoints'][str(step)]; assert sha(info['path'])==info['sha256']
        poses=npzr(out/f'{step}_poses.npz',info['poses'])['poses']; assert np.array_equal(poses,d['train_poses'])
        value['candidates'][str(step)]=m.evaluate_case(p,de,info['path'],info['active_sh'],de['train_poses'],'validation')
        write(out/'evaluation.json',value)
    value.update(status='completed',selected_step=min(STEPS,key=lambda s:(value['candidates'][str(s)]['mean']['after']['photo'],s)),selection_at_ns=time.time_ns())
    write(out/'evaluation.json',value)


def sparse_lock():
    lock=read(N049/'selection_lock.json')
    if not lock or lock.get('status')!='locked': return False
    selected={}
    for scene in SCENES:
        selected[scene]={}
        for arm,cell in cells(scene).items():
            folder=Path(cell['folder']); run=read(folder/'run.json'); ev=read(folder/'evaluation.json')
            assert run['status']==ev['status']=='completed' and run['spec']==ARMS[arm]
            assert run['new_updates']==29000 and run['total_updates']==30000 and run['camera_updates']==0
            q=read(cell['protocol']); assert sha(q['source'])==q['source_sha256']==run['source_sha256']
            step=min(STEPS,key=lambda s:(ev['candidates'][str(s)]['mean']['after']['photo'],s))
            assert step==ev['selected_step']
            if not cell['reused']: assert lock['selected'][cell['job']][cell['stored_arm']]==step
            selected[scene][arm]=dict(step=step,cell=cell,run_sha256=sha(folder/'run.json'),evaluation_sha256=sha(folder/'evaluation.json'))
    write(BASE/'sparse_selection_lock.json',dict(status='locked',selected=selected,parent_lock_sha256=sha(N049/'selection_lock.json'),test_RGB_used=False,at_ns=time.time_ns()))
    return True


def test(job,arm):
    m=core(job);p,d=m.context();scene=p['scene'];mode=p['mode'];out=m.BASE/'arms'/arm
    if mode=='full':
        lock=read(BASE/'selection_lock.json'); assert lock['status']=='locked'
        step=lock['selected'][scene][arm]; run=read(out/'run.json')
    else:
        lock=read(BASE/'sparse_selection_lock.json'); assert lock['status']=='locked'
        chosen=lock['selected'][scene][arm]; step=chosen['step']; folder=Path(chosen['cell']['folder'])
        assert sha(folder/'run.json')==chosen['run_sha256'] and sha(folder/'evaluation.json')==chosen['evaluation_sha256']
        run=read(folder/'run.json')
        write(out/'evaluation.json',read(folder/'evaluation.json'))
    model=p['source'] if step==1000 else run['checkpoints'][str(step)]['path']
    active=0 if step==1000 else run['checkpoints'][str(step)]['active_sh']
    assert sha(model)==(p['source_sha256'] if step==1000 else run['checkpoints'][str(step)]['sha256'])
    assert all(sha(Path(p['test_rgb'])/n)==p['test_expected_hash'][n] for n in p['test_names'])
    de=copy.deepcopy(d);de['train_poses']=d['anchor_poses']
    result=m.evaluate_case(p,de,model,active,de['train_poses'],'test')
    result.update(selected_step=step,scene=scene,mode=mode,arm=arm,source_sha256=p['source_sha256'],
                  alignment='same shared sparse-anchor filename set',query_camera_unit=p['selection']['translation_unit'])
    assert [x['name'] for x in result['rows']]==p['test_names']
    write(out/'test.json',result)


def done(p,field='status',expected='completed'):
    try:return (read(p) or {}).get(field)==expected
    except (OSError,ValueError):return False


def report():
    checks={}; rows=[]; vals=[]; result={}
    for scene in SCENES:
        result[scene]={}
        for mode in ['full','sparse']:
            job=BASE/'jobs'/f'{scene}__{mode}__s42';q=read(job/'protocol.json')
            checks[scene+'/'+mode+'/source_immutable']=sha(q['source'])==q['source_sha256']
            result[scene][mode]={}
            for arm in ARMS:
                t=read(job/'arms'/arm/'test.json'); ev=read(job/'arms'/arm/'evaluation.json'); tag='/'.join([scene,mode,arm])
                s=min(STEPS,key=lambda x:(ev['candidates'][str(x)]['mean']['after']['photo'],x))
                checks[tag+'/selection']=s==t['selected_step']==ev['selected_step']
                checks[tag+'/frozen']=t['frozen_map'] and t['map_updates']==0
                checks[tag+'/queries']=[x['name'] for x in t['rows']]==q['test_names']
                checks[tag+'/pose_updates']=t['pose_updates']==100*len(q['test_names'])
                checks[tag+'/model_hash']=sha(q['source'] if s==1000 else (read(job/'arms'/arm/'run.json')['checkpoints'][str(s)]['path'] if mode=='full' else read(Path(cells(scene)[arm]['folder'])/'run.json')['checkpoints'][str(s)]['path']))==t['model_sha256']
                for stage in ['before','after']:
                    for metric in ['psnr','ssim','lpips','photo']:
                        checks[tag+'/'+stage+'/'+metric]=abs(np.mean([v[stage][metric] for v in t['rows']])-t['mean'][stage][metric])<1e-9
                    rows.append(dict(scene=scene,mode=mode,arm=arm,selected_step=s,stage=stage,**t['mean'][stage]))
                for st in STEPS:
                    for stage in ['before','after']:vals.append(dict(scene=scene,mode=mode,arm=arm,step=st,stage=stage,**ev['candidates'][str(st)]['mean'][stage]))
                result[scene][mode][arm]=dict(step=s,mean=t['mean'])
    pairs=[]
    for sc in SCENES:
        for arm in ARMS:
            for stage in ['before','after']:
                a=result[sc]['full'][arm]['mean'][stage];b=result[sc]['sparse'][arm]['mean'][stage]
                pairs.append(dict(scene=sc,arm=arm,stage=stage,**{k:a[k]-b[k] for k in a}))
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    for name,values in [('comparison.csv',rows),('validation.csv',vals),('paired_deltas.csv',pairs)]:
        f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values);put(BASE/name,f.getvalue().encode())
    write(BASE/'summary.json',dict(status='completed',results=result,paired_full_minus_sparse=pairs,gpu=5,scope=read(BASE/'protocol.json')['scope']))
    write(BASE/'verification.json',dict(status='passed',checks={k:bool(v) for k,v in checks.items()},count=len(checks)))


def queue():
    with (BASE/'queue.lock').open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert_runtime();assert done(BASE/'admission.json',expected='passed')
        env=dict(os.environ,PROJECT_ROOT=str(ROOT),CUDA_VISIBLE_DEVICES='5',TORCH_HOME=str(ROOT/'.cache/torch'),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        def child(phase,job,arm=None):
            deadline=time.monotonic()+12*3600
            while int(gpu()[2])>=100:
                write(BASE/'status.json',dict(stage='waiting_gpu5',phase=phase,job=job,gpu=5,pid=os.getpid()))
                assert time.monotonic()<deadline;time.sleep(10)
            out=BASE/'jobs'/job
            log=out/('gate.log' if phase=='gate' else f'arms/{arm}/'+{'preflight':'preflight.log','train':'train.log','validate':'eval.log','test':'test.log'}[phase])
            write(BASE/'status.json',dict(stage='running',phase=phase,job=job,arm=arm,gpu=5,pid=os.getpid(),at_ns=time.time_ns()))
            args=[sys.executable,str(Path(__file__).resolve()),phase,'--job',job]+(['--arm',arm] if arm else [])
            with log.open('r+b') as f:
                proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                start=time.monotonic();cap=log.stat().st_size
                try:
                    while proc.poll() is None:
                        assert time.monotonic()-start<3*3600,'worker timeout'
                        assert f.tell()<cap-4096,'bounded log near capacity'
                        time.sleep(2)
                    assert proc.returncode==0,(phase,job,arm,proc.returncode)
                except BaseException:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    raise
        try:
            for scene in SCENES:
                job=scene+'__full__s42';p=BASE/'jobs'/job
                if not done(p/'gate.json',expected='passed'):child('gate',job)
                for arm in ARMS:
                    if not done(p/'arms'/arm/'preflight.json',expected='passed'):child('preflight',job,arm)
            write(BASE/'preflight.json',dict(status='passed',jobs=3,arms=9,gpu=5,at_ns=time.time_ns()))
            for scene in SCENES:
                job=scene+'__full__s42';p=BASE/'jobs'/job
                for arm in ARMS:
                    if not done(p/'arms'/arm/'run.json'):child('train',job,arm)
                    if not done(p/'arms'/arm/'evaluation.json'):child('validate',job,arm)
            selected={s:{a:read(BASE/'jobs'/f'{s}__full__s42/arms'/a/'evaluation.json')['selected_step'] for a in ARMS} for s in SCENES}
            write(BASE/'selection_lock.json',dict(status='locked',selected=selected,test_RGB_used=False,at_ns=time.time_ns()))
            for scene in SCENES:
                for arm in ARMS:
                    job=scene+'__full__s42'
                    if not done(BASE/'jobs'/job/'arms'/arm/'test.json'):child('test',job,arm)
            while not sparse_lock():
                write(BASE/'status.json',dict(stage='waiting_sparse_parent_selection_lock',gpu=5,pid=os.getpid(),full_selected=selected))
                time.sleep(20)
            for scene in SCENES:
                for arm in ARMS:
                    job=scene+'__sparse__s42'
                    if not done(BASE/'jobs'/job/'arms'/arm/'test.json'):child('test',job,arm)
            report()
            with (BASE/'emergency.reserve').open('r+b') as f:f.truncate(0);f.flush();os.fsync(f.fileno())
            write(BASE/'status.json',dict(stage='completed',gpu=5,pid=os.getpid(),at_ns=time.time_ns(),full_arms=9,sparse_comparisons=9))
        except BaseException:
            write(BASE/'status.json',dict(stage='failed',gpu=5,pid=os.getpid(),error=traceback.format_exc(),at_ns=time.time_ns()))
            raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','queue','gate','preflight','train','validate','test','report']);ap.add_argument('--job');ap.add_argument('--arm',choices=list(ARMS));args=ap.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='queue':queue()
    elif args.phase=='gate':gate(args.job)
    elif args.phase=='validate':validate(args.job,args.arm)
    elif args.phase=='test':test(args.job,args.arm)
    elif args.phase=='report':report()
    else:core(args.job).train(args.arm,preflight=args.phase=='preflight')
