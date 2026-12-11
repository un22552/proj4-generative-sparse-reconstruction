"""GPU6-only, frozen-map C/E/F evaluation over every non-training frame.

Expands coverage, not a claim of exact BRPO reproduction. Seed42 first; the
GPU4 multiseed queue and all its training/selection rules remain untouched.
"""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
BASE = ROOT/'results/n050_CEF_full_eval_20261116'
PARENT = ROOT/'results/n049_CEF_multiseed_20261116'
CANON = ROOT/'results/n049_topology_followup_20261115'
OLD = ROOT/'results/omega_R_validation_20261113'
RAW = ROOT/'results/adags_full_20261112/eval_raw'
UUID = os.environ.get('PROJ4_GPU_UUID', '')
SCENES = ['dl3dv-2', 're10k-1', 'waymo-405841']
ARMS = ['C_topology', 'E_SH3_topology_reset', 'F_SH0_topology_reset']


def read(path):
    with Path(path).open() as f:
        s = f.read(4096)
        if not s.strip('\x00 \n\r\t'):
            return None
        while True:
            try:
                return json.JSONDecoder().raw_decode(s.lstrip('\x00 \n\r\t'))[0]
            except json.JSONDecodeError:
                chunk = f.read(65536)
                if not chunk:
                    raise
                s += chunk


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def alloc(path, size):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and os.environ.get('N050_RESUME_PREPARATION') == '1':
        assert path.is_file() and not path.is_symlink() and path.stat().st_size == size
        with path.open('r+b') as f:
            os.posix_fallocate(f.fileno(), 0, size); os.fsync(f.fileno())
        return
    with path.open('xb') as f:
        os.posix_fallocate(f.fileno(), 0, size); os.fsync(f.fileno())


def blob(path, payload):
    path = Path(path)
    assert len(payload) <= path.stat().st_size, (path, len(payload), path.stat().st_size)
    with path.open('r+b') as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def write(path, value):
    blob(path, (json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n').encode())


def npz_read(path, meta=None):
    if meta:
        with Path(path).open('rb') as f:
            data = f.read(meta['bytes'])
        assert hashlib.sha256(data).hexdigest() == meta['sha256']
        src = io.BytesIO(data)
    else:
        src = path
    with np.load(src, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def npz_save(path, **arrays):
    b = io.BytesIO(); np.savez(b, **arrays)
    meta = blob(path, b.getvalue())
    # Immutable input NPZ must have its ZIP directory within the final64KiB.
    with Path(path).open('r+b') as f:
        f.truncate(meta['bytes'])
    return meta


def physical():
    return sum(x.stat().st_blocks*512 for x in BASE.rglob('*') if x.is_file() and not x.is_symlink())


def gpu(free=False):
    row = subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True).strip().split(',')
    assert row[0].strip() == UUID
    if free:
        assert int(row[1]) < 100, row
    return int(row[1])


def canonical(scene, family):
    directory = CANON/'jobs'/f'{scene}__{family}__s42'
    p = read(directory/'protocol.json')
    d = npz_read(directory/'data.npz', p['data'])
    return directory, p, d


def resolve_case(case):
    """Only validation decides the checkpoint; never compare test scores."""
    folder = Path(case['folder'])
    e = read(folder/'evaluation.json')
    if not e or e.get('status') != 'completed':
        return None
    if not case['reused']:
        lock = read(PARENT/'selection_lock.json')
        if not lock or lock.get('status') != 'locked':
            return None
    pp = read(case['protocol'])
    step = e['selected_step']
    assert step == min(pp['steps'], key=lambda s: (e['candidates'][str(s)]['mean']['after']['photo'], s))
    if step == 1000:
        model = pp['source']; active = 0; poses = canonical(case['scene'], case['family'])[2]['train_poses']
    else:
        run = read(folder/'run.json'); assert run['status'] == 'completed'
        info = run['checkpoints'][str(step)]
        model, active = info['path'], info['active_sh']
        assert sha(model) == info['sha256']
        poses = npz_read(folder/f'{step}_poses.npz', info['poses'])['poses']
    _, cp, data = canonical(case['scene'], case['family'])
    assert np.array_equal(poses, data['train_poses']), 'C/E/F must not update training cameras'
    assert pp['source_sha256'] == cp['source_sha256'] and pp['train_names'] == cp['train_names']
    return dict(id=case['id'], scene=case['scene'], family=case['family'], seed=42, arm=case['arm'],
                selected_step=step, active_sh=int(active), model=str(model), model_sha256=sha(model),
                validation_photo=e['candidates'][str(step)]['mean']['after']['photo'],
                selection_at_ns=e.get('selection_at_ns'), evaluation_file=str(folder/'evaluation.json'),
                evaluation_sha256=sha(folder/'evaluation.json'), source_protocol=case['protocol'],
                original_training_camera_sha256=hashlib.sha256(poses.tobytes()).hexdigest(),
                parent_global_selection_locked=not case['reused'], frozen_at_ns=time.time_ns())


def load_core():
    sys.path.insert(0, str(BASE/'runtime'))
    sys.path.insert(0, str(ROOT/'vendor/gaussian-splatting'))
    spec = importlib.util.spec_from_file_location('n050_frozen_core', BASE/'runtime/worker.py')
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    core.ROOT = ROOT; core.write = write
    source = inspect.getsource(core.evaluate_case)
    old = '    rows = []; gates = []'
    new = '''    rows = []; gates = []
    saved = read(_progress_path)
    if saved:
        assert saved['identity'] == _identity
        rows, gates = saved['rows'], saved['gates']
        assert [x['name'] for x in rows] == names[:len(rows)]
        assert len(rows) == len(gates)
        assert all(x['pose_updates'] == len(x['photo_trace']) == 100 for x in rows)
    resumed = len(rows)
    started = time.monotonic()'''
    assert source.count(old) == 1; source = source.replace(old, new)
    old = '    for i, name in enumerate(names):'
    assert source.count(old) == 1
    source = source.replace(old, old+'\n        if i < resumed: continue')
    old = '        gates.append(gate)'
    assert source.count(old) == 1
    source = source.replace(old, old+'''\n        write(_progress_path, dict(identity=_identity, rows=rows, gates=gates, map_updates=0))
        write(_heartbeat_path, dict(stage='evaluating', done=len(rows), total=len(names), name=name,
                                  seconds=time.monotonic()-started, resumed_queries=resumed, gpu=6))
        print(json.dumps(dict(stage='query_done', done=len(rows), total=len(names), name=name)), flush=True)''')
    core.read = read
    exec(compile(source, '<n050_same_math_prefix_resume>', 'exec'), core.__dict__)
    return core, source


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resume = os.environ.get('N050_RESUME_PREPARATION') == '1'
    if resume:
        assert BASE.is_dir() and read(BASE/'protocol.json') is None
        assert read(BASE/'status.json') is None and not (BASE/'queue.lock').exists()
    else:
        assert not BASE.exists(); BASE.mkdir()
    (BASE/'runtime').mkdir(exist_ok=resume)
    parent = read(PARENT/'protocol.json')
    matrix = [dict(x, id=f"{x['scene']}__{x['family']}__s42__{x['arm']}")
              for x in parent['matrix'] if x['seed']==42 and x['arm'] in ARMS]
    assert len(matrix) == 18 and len({x['id'] for x in matrix}) == 18
    matrix.sort(key=lambda x: (SCENES.index(x['scene']), x['family'], ARMS.index(x['arm'])))
    # Immutable runtime is copied from the already-used N049 evaluator, not a moving vendor worktree.
    for name, expected in read(CANON/'jobs/dl3dv-2__omega__s42/protocol.json')['runtime_sha256'].items():
        src = CANON/'runtime'/name; assert sha(src) == expected
        shutil.copyfile(src, BASE/'runtime'/name)
    src = CANON/'runtime/worker.py'
    assert sha(src) == 'ebc3a3b46db7730332b1a9dcc5d35734eb9e6adc139bbfe82e6694c1d19ae2e2'
    shutil.copyfile(src, BASE/'runtime/worker.py')
    shutil.copyfile(__file__, BASE/'runtime/n050_CEF_full_eval.py')
    # Reserve every result/log/RGB slot before any GPU worker is admitted.
    for name, cap in [('protocol.json',4<<20),('storage.json',1<<20),('preparation_audit.json',2<<20),
                      ('status.json',1<<20),('selection_lock.json',2<<20),('summary.json',4<<20),
                      ('queue.log',4<<20),('metrics.csv',2<<20),('per_view.csv',4<<20),('emergency.bin',128<<20)]:
        alloc(BASE/name, cap)
    for case in matrix:
        for name, cap in [('model_lock.json',1<<18),('result.json',8<<20),('progress.json',8<<20),
                          ('heartbeat.json',1<<18),('run.log',1<<20),('smoke_result.json',1<<20),
                          ('smoke_progress.json',1<<20),('smoke_heartbeat.json',1<<18),('smoke.log',1<<20)]:
            alloc(BASE/'cases'/case['id']/name, cap)
    for scene in SCENES:
        for name in ['reference.npz','smoke_reference.npz']:
            alloc(BASE/'scenes'/scene/name,1<<20)
    ready = {}
    for case in matrix:
        selected = resolve_case(case)
        if selected:
            write(BASE/'cases'/case['id']/'model_lock.json',selected); ready[case['id']] = selected
    assert len(ready) >= 12
    write(BASE/'selection_lock.json',dict(fixed_before_expanded_RGB=ready,pending=[c['id'] for c in matrix if c['id'] not in ready],
          rule='seed42 only; within-arm five-checkpoint validation-photo minimum; new N049 cells wait for its global lock; never reselect from expanded test',at_ns=time.time_ns()))
    conv = read(ROOT/'configs/foundation_eval_conventions_v1.json')
    from PIL import Image
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(BASE/'runtime'))
    from reconstruction_foundation import calibration
    from evaluate_waymo_reference import calibration_composition
    scenes = {}; audit = []
    # Filenames and resolution only at this stage; allocate all additional PNGs together.
    for scene in SCENES:
        _, p, d = canonical(scene,'raw')
        folder = RAW/{'dl3dv-2':'DL3DV-2','re10k-1':'Re10k-1','waymo-405841':'405841/FRONT'}[scene]
        rgbraw = folder/('images' if scene=='re10k-1' else 'rgb')
        allnames = sorted(x.name for x in rgbraw.glob('*.png'))
        expected = {'dl3dv-2':306,'re10k-1':279,'waymo-405841':199}[scene]
        assert len(allnames) == expected
        train = d['train_names'].tolist(); val = d['val_names'].tolist()
        names = sorted(set(allnames)-set(train))
        assert len(names) == {'dl3dv-2':295,'re10k-1':269,'waymo-405841':179}[scene]
        oldref = npz_read(p['evaluation_reference']); oldnames = oldref['names'].tolist()
        width,height = int(oldref['width']),int(oldref['height'])
        rgb = BASE/'scenes'/scene/'rgb';rgb.mkdir(exist_ok=resume)
        for name in names:
            previous = (Path(p['test_rgb'])/name) if name in oldnames else (Path(p['validation_rgb'])/name if name in val else None)
            if previous:
                assert previous.is_file()
                if (rgb/name).is_symlink():
                    assert resume and (rgb/name).resolve() == previous.resolve()
                else:
                    (rgb/name).symlink_to(previous.resolve())
            else:
                alloc(rgb/name,width*height*4+65536)
        scenes[scene] = dict(raw=str(folder),raw_rgb=str(rgbraw),rgb=str(rgb),all_names=allnames,train_names=train,
                             validation_names=val,names=names,strict_names=sorted(set(names)-set(val)),
                             old_test_names=oldnames,width=width,height=height)
    reserved = physical(); assert reserved < 3*1024**3
    slots = [x for x in BASE.rglob('*') if x.is_file() and not x.is_symlink()]
    # GPFS allocation accounting can lag fsync. Inspect every file and wait for
    # accounting to converge; never admit a worker while a capacity is missing.
    deadline=time.monotonic()+30
    while any(x.stat().st_blocks*512 < x.stat().st_size for x in slots) and time.monotonic()<deadline:
        os.sync();time.sleep(.5)
    assert all(x.stat().st_blocks*512 >= x.stat().st_size for x in slots)
    reserved=physical()
    write(BASE/'storage.json',dict(admission='actual posix_fallocate for every output/RGB slot',
          reserved_physical_bytes=reserved,quota_bytes=2_000_000_000_000,models_copied=0,slots=len(slots),
          exact_allocations=[dict(path=str(x.relative_to(BASE)),capacity=x.stat().st_size,physical=x.stat().st_blocks*512) for x in slots],
          at_ns=time.time_ns(),other_active_reservations_untouched=True))
    # Materialize only missing resized PNGs. Existing midpoint/validation pixels are reused verbatim.
    for scene, info in scenes.items():
        _, p, d = canonical(scene,'raw'); folder=Path(info['raw']); rgbraw=Path(info['raw_rgb']); rgb=Path(info['rgb'])
        names=info['names']; sizes=[]; raw_hashes={}; rgb_hashes={}; refs={}
        if scene == 'waymo-405841':
            correction=calibration_composition(folder/'calib/000000.txt')
            for n in info['train_names']+names:
                refs[n]=np.loadtxt(folder/'gt'/Path(n).with_suffix('.txt'))@correction
        else:
            rawrows={r['image_name']:r for r in read(folder/'cameras.json')}
            for n in info['train_names']+names:
                row=rawrows[n]; quat=np.asarray(row['cam_quat'],dtype=float)
                if conv[scene]['selected_quaternion_layout']=='wxyz':quat=np.roll(quat,-1)
                else:assert conv[scene]['selected_quaternion_layout']=='xyzw'
                t=np.eye(4);t[:3,:3]=Rotation.from_quat(quat).as_matrix();t[:3,3]=row['cam_trans']
                if conv[scene]['selected_direction']=='w2c':t=np.linalg.inv(t)
                else:assert conv[scene]['selected_direction']=='c2w'
                refs[n]=t
        reference_train=np.array([refs[n] for n in info['train_names']])
        assert np.max(np.abs(reference_train-d['reference_train']))<1e-9
        for family in ['raw','omega']:
            _, fp, fd=canonical(scene,family)
            assert fd['train_names'].tolist()==info['train_names']
            assert np.max(np.abs(fd['reference_train']-reference_train))<1e-9
        for n in names:
            raw_hashes[n]=sha(rgbraw/n)
            with Image.open(rgbraw/n) as im:
                sizes.append(im.size)
                image=im.convert('RGB').resize((info['width'],info['height']),Image.Resampling.LANCZOS)
            if (rgb/n).is_symlink():
                with Image.open(rgb/n) as im:assert np.array_equal(np.asarray(image),np.asarray(im.convert('RGB'))), (scene,n)
            else:
                b=io.BytesIO();image.save(b,format='PNG');data=b.getvalue();blob(rgb/n,data)
                with (rgb/n).open('r+b') as f:f.truncate(len(data))
            rgb_hashes[n]=sha(rgb/n)
        K,distortion=calibration(RAW,scene,names,sizes)
        for i,(w,h) in enumerate(sizes):K[i,0]*=info['width']/w;K[i,1]*=info['height']/h
        camera=dict(names=np.array(names),poses=np.array([refs[n] for n in names]),K=K,distortion=distortion,
                    width=info['width'],height=info['height'])
        oldref=npz_read(p['evaluation_reference'])
        for field in ['poses','K','distortion']:
            error=float(np.max(np.abs(camera[field][[names.index(n) for n in info['old_test_names']]]-oldref[field])))
            assert error<1e-8,(scene,field,error)
            audit.append(dict(scene=scene,check='old test camera '+field,max_abs_error=error))
        for field,key in [('poses','val_reference'),('K','val_K'),('distortion','val_distortion')]:
            error=float(np.max(np.abs(camera[field][[names.index(n) for n in info['validation_names']]]-d[key])))
            assert error<1e-8,(scene,field,error)
            audit.append(dict(scene=scene,check='validation camera '+field,max_abs_error=error))
        npz_save(BASE/'scenes'/scene/'reference.npz',**camera)
        smoke=[info['old_test_names'][0],info['old_test_names'][-1]]
        sc={k:(v[[names.index(n) for n in smoke]] if k in ['names','poses','K','distortion'] else v) for k,v in camera.items()}
        npz_save(BASE/'scenes'/scene/'smoke_reference.npz',**sc)
        info.update(reference_sha256=sha(BASE/'scenes'/scene/'reference.npz'),smoke_reference_sha256=sha(BASE/'scenes'/scene/'smoke_reference.npz'),
                    rgb_hash=rgb_hashes,raw_rgb_hash=raw_hashes,smoke_names=smoke)
        print(json.dumps(dict(stage='scene_prepared',scene=scene,nontrain=len(names),strict=len(info['strict_names']))),flush=True)
    _, derived=load_core();(BASE/'runtime/derived_evaluate.py').write_text(derived)
    protocol=dict(node='N050',created_at_ns=time.time_ns(),gpu=6,gpu_uuid=UUID,seed_scope=[42],cases=matrix,scenes=scenes,
        runtime_sha256={x.name:sha(x) for x in (BASE/'runtime').iterdir() if x.is_file()},
        parent_matrix_sha256=sha(PARENT/'protocol.json'),
        freeze_policy='Existing old cells fixed before new RGB. New N049 cells not evaluated before global50 selections lock. No test-based reselection.',
        pose_optimizer=dict(steps=100,rotation_lr=.0005,translation_lr=.002,loss='.8 L1+.2(1-standard SSIM)',
                            initialization='single train-fitted global Sim3 reference pose',map_updates=0,exposure_updates=0),
        metrics='Full-image float RGB PSNR, standard3DGS SSIM, LPIPS-VGG[-1,1], native-forward before/after100',
        reference='Waymo fixed conditional calibration-aware; DL/Re packaged conventions; same pixel domain/resolution as N049',
        subsets='All nontraining including validation; validation separately marked; strict nontraining/nonvalidation and old midpoint subsets also reported',
        differences_from_paper=['Waymo199/20/179, not stated200/20/180','DL306/11/295, not v2 300/10; existing 11-view maps not relabeled10-view',
            'Re10k279/10/269 is course extension, not BRPO benchmark; duplicate package indices retained',
            'Project shared100-step query localization; BRPO final query optimizer not fully disclosed',
            'Project fixed resolution/pixel domain and LPIPS-VGG; no claim of exact author evaluator'],
        scope='Real-only Part2 C/E/F selected maps. Expanded coverage inspired by papers, not exact BRPO reproduction. Previously inspected development scenes. No training or generation.')
    write(BASE/'protocol.json',protocol);write(BASE/'preparation_audit.json',dict(status='passed',checks=audit,model_locks=len(ready),reserved_physical_bytes=reserved,physical_after_RGB=physical()))
    write(BASE/'status.json',dict(stage='prepared',gpu=6,completed=[],pending=len(matrix),map_updates=0))
    print(json.dumps(dict(stage='prepared',cases=len(matrix),initial_locks=len(ready),queries=sum(len(x['names'])*6 for x in scenes.values()),reserved_physical_bytes=reserved)),flush=True)


def worker(ident, smoke=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='6';gpu()
    p=read(BASE/'protocol.json');case=next(c for c in p['cases'] if c['id']==ident);out=BASE/'cases'/ident
    model=read(out/'model_lock.json');assert model and sha(model['model'])==model['model_sha256']
    assert sha(model['evaluation_file'])==model['evaluation_sha256']
    for name,h in p['runtime_sha256'].items():assert sha(BASE/'runtime'/name)==h,name
    directory, cp, data=canonical(case['scene'],case['family']);info=p['scenes'][case['scene']]
    cp=copy.deepcopy(cp)
    reference=BASE/'scenes'/case['scene']/('smoke_reference.npz' if smoke else 'reference.npz')
    assert sha(reference)==info['smoke_reference_sha256' if smoke else 'reference_sha256']
    cp['evaluation_reference']=str(reference);cp['test_rgb']=info['rgb']
    for n in (info['smoke_names'] if smoke else info['names']):assert sha(Path(info['rgb'])/n)==info['rgb_hash'][n]
    import torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    core,source=load_core();assert source==(BASE/'runtime/derived_evaluate.py').read_text()
    prefix='smoke_' if smoke else ''
    core._progress_path=out/(prefix+'progress.json');core._heartbeat_path=out/(prefix+'heartbeat.json')
    core._identity=dict(case=ident,model=model['model_sha256'],reference=sha(reference),pose_steps=100,
                        active_sh=model['active_sh'],runtime=p['runtime_sha256'])
    started=time.time()
    result=core.evaluate_case(cp,data,model['model'],model['active_sh'],data['train_poses'],'test')
    result.update(case=ident,scene=case['scene'],family=case['family'],arm=case['arm'],seed=42,
                  selected_step=model['selected_step'],seconds=time.time()-started,gpu=6,completed_at_ns=time.time_ns())
    assert result['model_sha256']==model['model_sha256'] and sha(model['model'])==model['model_sha256']
    expected=info['smoke_names'] if smoke else info['names'];assert [r['name'] for r in result['rows']]==expected
    assert result['pose_updates']==100*len(expected) and result['map_updates']==0 and result['frozen_map']
    for row in result['rows']:
        row['selection_validation_frame']=row['name'] in info['validation_names']
    if smoke:
        prior=read(Path(case['folder'])/'test.json')
        assert prior and prior['status']=='completed'
        before={r['name']:r['before'] for r in prior['rows']}
        diffs={k:max(abs(r['before'][k]-before[r['name']][k]) for r in result['rows']) for k in ['psnr','ssim','lpips']}
        assert diffs['psnr']<.002 and diffs['ssim']<2e-5 and diffs['lpips']<2e-5,diffs
        result['old_subset_before_max_difference']=diffs
    write(out/(prefix+'result.json'),result)


def report():
    p=read(BASE/'protocol.json');means=[];views=[]
    for c in p['cases']:
        result=read(BASE/'cases'/c['id']/'result.json')
        if not result:continue
        info=p['scenes'][c['scene']]
        for subset,names in [('all_nontrain',info['names']),('strict_nontrain_nonvalidation',info['strict_names']),
                             ('selection_validation',info['validation_names']),('old_midpoint',info['old_test_names'])]:
            group=[r for r in result['rows'] if r['name'] in set(names)];assert len(group)==len(names)
            for phase in ['before','after']:
                means.append(dict(case=c['id'],scene=c['scene'],family=c['family'],arm=c['arm'],seed=42,
                    step=result['selected_step'],subset=subset,phase=phase,frames=len(group),
                    **{k:float(np.mean([r[phase][k] for r in group])) for k in ['psnr','ssim','lpips','photo']}))
        for row in result['rows']:
            views.append(dict(case=c['id'],scene=c['scene'],family=c['family'],arm=c['arm'],seed=42,name=row['name'],
                validation=row['selection_validation_frame'],**{ph+'_'+k:row[ph][k] for ph in ['before','after'] for k in ['psnr','ssim','lpips','photo']}))
    for filename,rows in [('metrics.csv',means),('per_view.csv',views)]:
        if rows:
            b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);blob(BASE/filename,b.getvalue().encode())
    write(BASE/'summary.json',dict(stage='completed' if len(means)==18*8 else 'partial',completed_cases=len(means)//8,
        means=means,total_queries=len(views),map_updates=0,exact_BRPO_reproduction=False,differences_from_paper=p['differences_from_paper']))


def queue():
    import fcntl
    with (BASE/'queue.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(BASE/'protocol.json');state=read(BASE/'status.json');completed=state.get('completed',[])
        state.update(stage='running',pid=os.getpid(),gpu=6,completed=completed)
        env=dict(os.environ,PROJECT_ROOT=str(ROOT),CUDA_VISIBLE_DEVICES='6',TORCH_HOME=str(ROOT/'.cache/torch'),
                 HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TMPDIR='/tmp/n050_cef')
        Path(env['TMPDIR']).mkdir(exist_ok=True)
        def child(c,smoke=False):
            while gpu()>=100:
                state.update(stage='waiting_gpu6',case=c['id']);write(BASE/'status.json',state);time.sleep(15)
            out=BASE/'cases'/c['id'];log=out/('smoke.log' if smoke else 'run.log')
            state.update(stage='running',phase='smoke' if smoke else 'full',case=c['id']);write(BASE/'status.json',state)
            args=[str(ROOT/'.envs/n012/bin/python'),'-u',str(BASE/'runtime/n050_CEF_full_eval.py'),'worker','--case',c['id']]
            if smoke:args.append('--smoke')
            with log.open('r+b') as sink:
                cap=log.stat().st_size;rc=subprocess.run(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=sink,stderr=subprocess.STDOUT).returncode
                assert sink.tell()<cap
            assert rc==0,(c['id'],smoke,rc)
        try:
            # E is already locked and tested in all6 scene/family combinations.
            for c in p['cases']:
                if c['arm']!='E_SH3_topology_reset':continue
                done=read(BASE/'cases'/c['id']/'smoke_result.json')
                if not done:child(c,smoke=True)
            while len(completed)<len(p['cases']):
                progressed=False
                for c in p['cases']:
                    if c['id'] in completed:continue
                    out=BASE/'cases'/c['id'];lock=read(out/'model_lock.json')
                    if not lock:
                        lock=resolve_case(c)
                        if not lock:continue
                        write(out/'model_lock.json',lock)
                    existing=read(out/'result.json')
                    if not existing:child(c)
                    completed.append(c['id']);state.update(completed=completed);write(BASE/'status.json',state)
                    report();progressed=True
                if not progressed:
                    parent=read(PARENT/'status.json')
                    assert parent.get('stage')!='failed',('parent failed',parent)
                    state.update(stage='waiting_parent_selection_lock',phase=None,case=None,parent_status=parent)
                    write(BASE/'status.json',state);time.sleep(20)
            report();state.update(stage='completed',phase=None,case=None,finished_at_ns=time.time_ns());write(BASE/'status.json',state)
            # Only release our blank emergency slot after successful completion.
            with (BASE/'emergency.bin').open('r+b') as f:f.truncate(0)
        except BaseException:
            state.update(stage='failed',error=traceback.format_exc());write(BASE/'status.json',state);raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','queue','worker','report']);ap.add_argument('--case');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='queue':queue()
    elif a.action=='worker':worker(a.case,a.smoke)
    else:report()
