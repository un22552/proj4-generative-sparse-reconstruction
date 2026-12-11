"""Complete the N049 3-scene x 2-family x 3-seed A/C/E/F matrix.

Exactly 50 missing continuations; 22 completed/already queued cells are reused.
Wait for the current F-cross queue, then run only GPU4. Frozen training code.
"""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import os
import random
import statistics
import subprocess
import time
import traceback
import numpy as np

ROOT=Path(os.environ.get('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
P0=ROOT/'results/part2_mechanism_suite_20261115'
P1=ROOT/'results/n049_topology_followup_20261115'
P2=ROOT/'results/n049_F_cross_20261115'
BASE=ROOT/'results/n049_CEF_multiseed_20261116'
ADMISSION=ROOT/'results/n049_CEF_admission_audit_20261115'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
FAMILIES=['raw','omega'];SEEDS=[42,43,44];STEPS=[1000,3000,7000,15000,30000]
ARMS={'A_control':dict(sh=0,topology=False,reset=False),
      'C_topology':dict(sh=0,topology=True,reset=False),
      'E_SH3_topology_reset':dict(sh=3,topology=True,reset=True),
      'F_SH0_topology_reset':dict(sh=0,topology=True,reset=True)}
UUID=os.environ.get('PROJ4_GPU_UUID', '');MIB=1024**2;GIB=1024**3
FIXED=['source','source_sha256','source_scene','train_rgb','train_hash','train_names','initial_points',
       'camera_sha256','optimization','spatial_lr_scale','topology','selection','reference_label',
       'test_rgb','test_names','test_expected_hash','validation_rgb','validation_hash',
       'worker_sha256','runtime_sha256','clock','loss','new_updates','total_updates']


def read(p):return json.loads(Path(p).read_text())


def sha(p,n=None):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while n is None or n>0:
            a=f.read(8*MIB if n is None else min(n,8*MIB))
            if not a:break
            h.update(a)
            if n is not None:n-=len(a)
    assert n is None or n==0
    return h.hexdigest()


def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def allocate(p,size):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,size);os.fsync(f.fileno())


def put(p,data):
    p=Path(p);assert len(data)<=p.stat().st_size,(str(p),len(data),p.stat().st_size)
    with p.open('r+b') as f:f.write(data);f.flush();os.fsync(f.fileno())


def write(p,value):
    data=json.dumps(value,indent=2,allow_nan=False).encode();p=Path(p)
    assert len(data)<=p.stat().st_size
    put(p,data+b' '*(p.stat().st_size-len(data)))


def npz_read(path,meta):
    with Path(path).open('rb') as f:data=f.read(meta['bytes'])
    assert hashlib.sha256(data).hexdigest()==meta['sha256']
    with np.load(io.BytesIO(data)) as z:return {k:z[k] for k in z.files}


def key(scene,family,seed,arm):return '/'.join([scene,family,str(seed),arm])


def ident(scene,family,seed):return f'{scene}__{family}__s{seed}'


def inventory():
    existing={}
    def add(scene,family,seed,arm,protocol,folder):
        name=key(scene,family,seed,arm);assert name not in existing
        q=read(protocol);actual='Winner' if folder.name=='Winner' else arm
        assert q['arms'][actual]==ARMS[arm]
        existing[name]=dict(key=name,job=ident(scene,family,seed),scene=scene,family=family,seed=seed,
            arm=arm,stored_arm=actual,protocol=str(protocol),folder=str(folder),reused=True)
    for arm in ['A_control','C_topology','E_SH3_topology_reset']:
        add('dl3dv-2','raw',42,arm,P0/'protocol.json',P0/'arms'/arm)
    p=read(P1/'protocol.json')
    for j in p['jobs']:
        folder=P1/'jobs'/j['id'];q=read(folder/'protocol.json')
        for arm in q['arms']:
            actual=q.get('winner_lock',{}).get('arm',arm) if arm=='Winner' else arm
            add(j['scene'],j['family'],j['seed'],actual,folder/'protocol.json',folder/'arms'/arm)
    p=read(P2/'protocol.json')
    for j in p['jobs']:
        folder=P2/'jobs'/j['id'];add(j['scene'],j['family'],j['seed'],'F_SH0_topology_reset',folder/'protocol.json',folder/'arms/F_SH0_topology_reset')
    missing=[]
    for scene,family,seed,arm in itertools.product(SCENES,FAMILIES,SEEDS,ARMS):
        name=key(scene,family,seed,arm)
        if name not in existing:missing.append(dict(key=name,job=ident(scene,family,seed),scene=scene,family=family,seed=seed,arm=arm,reused=False))
    assert len(existing)==22 and len(missing)==50
    return existing,missing


def frozen():
    spec=importlib.util.spec_from_file_location('cef_frozen_followup',BASE/'runtime/followup.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.ROOT=ROOT;mod.BASE=BASE
    return mod


def gpu():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    row=next(x.split(', ') for x in text.splitlines() if x.startswith('4,'));assert row[1]==UUID
    return row


def log(stage,**kw):print(json.dumps(dict(stage=stage,at_ns=time.time_ns(),**kw)),flush=True)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not BASE.exists()
    assert read(P1/'status.json')['stage']=='completed' and read(P0/'status.json')['stage']=='completed'
    old=read(P1/'protocol.json');assert all(sha(P1/'runtime'/n)==h for n,h in old['frozen_runtime_sha256'].items())
    existing,missing=inventory();plans=[];matrix=list(existing.values())
    # Finish every input check and scheduling decision before any reservation.
    for scene,family,seed in itertools.product(SCENES,FAMILIES,SEEDS):
        arms={x['arm']:ARMS[x['arm']] for x in missing if (x['scene'],x['family'],x['seed'])==(scene,family,seed)}
        if not arms:continue
        exact=P1/'jobs'/ident(scene,family,seed)
        canonical=exact if (exact/'protocol.json').is_file() else P1/'jobs'/ident(scene,family,42)
        q=read(canonical/'protocol.json');assert q['scene']==scene and q['family']==family
        assert q['steps']==STEPS and q['new_updates']==29000 and q['total_updates']==30000
        assert sha(q['source'])==q['source_sha256']
        assert all(sha(Path(q['train_rgb'])/n)==h for n,h in q['train_hash'].items())
        assert set(q['test_names']).isdisjoint(set(q['train_names'])|set(q['validation_hash']))
        assert sha(q['evaluation_reference'])==q['evaluation_reference_sha256']
        assert read(canonical/'gate.json')['status']=='passed'
        d=npz_read(canonical/'data.npz',q['data']);names=d['train_names'].tolist()
        assert names==q['train_names']
        if q['seed']==seed:
            data=(canonical/'data.npz').read_bytes();data_meta=copy.deepcopy(q['data'])
        else:
            rng=random.Random(seed);schedule=np.asarray([rng.randrange(len(names)) for _ in range(30000)][1000:],dtype='i4')
            d['schedule']=schedule;buf=io.BytesIO();np.savez(buf,**d);payload=buf.getvalue()
            assert len(payload)<=q['data']['reserved']
            data=payload+b'\0'*(q['data']['reserved']-len(payload))
            data_meta=dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),reserved=len(data))
        assert len(d['schedule'])==29000
        if seed in [43,44]:
            rng=random.Random(seed);expected=np.asarray([rng.randrange(len(names)) for _ in range(30000)][1000:],dtype='i4')
            assert np.array_equal(d['schedule'],expected)
        common=read(canonical/'common_validation.json');assert common['status']=='completed' and common['model_sha256']==q['source_sha256']
        risk=read(canonical/'risk.json');assert risk['status']=='disabled'
        assert sha(canonical/'risk.npz',risk['data']['bytes'])==risk['data']['sha256']
        inputs={'data.npz':data,'risk.npz':(canonical/'risk.npz').read_bytes(),
                'test_reference.npz':Path(q['evaluation_reference']).read_bytes()}
        job=dict(id=ident(scene,family,seed),scene=scene,family=family,seed=seed,arms=arms)
        plans.append(dict(job=job,canonical=str(canonical),canonical_sha256=sha(canonical/'protocol.json'),q=q,inputs=inputs,
            data_meta=data_meta,sample_sha256=ah(d['schedule']),common=common,risk=risk))
    assert len(plans)==17 and sum(len(x['job']['arms']) for x in plans)==50
    slots={'protocol.json':2*MIB,'status.json':128<<10,'queue.log':4*MIB,'queue.lock':4096,
           'preparation_audit.json':2*MIB,'prelaunch_verification.json':2*MIB,'storage.json':MIB,
           'reuse_lock.json':2*MIB,'selection_lock.json':MIB,'summary.json':4*MIB,'verification.json':4*MIB,
           'results.md':2*MIB,'selected_test_results.csv':MIB,'validation_all_checkpoints.csv':MIB,
           'test_per_view.csv':4*MIB,'paired_deltas.csv':MIB,'aggregate_results.csv':MIB,
           'aggregate_paired_deltas.csv':MIB,'emergency.reserve':512*MIB}
    runtime={n:(P1/'runtime'/n).read_bytes() for n in old['frozen_runtime_sha256']}
    runtime['CEF.py']=Path(__file__).read_bytes()
    for n,data in runtime.items():slots['runtime/'+n]=len(data)
    maximum=max(x['q']['topology']['cap_points'] for x in plans)
    rolling=((maximum*900+16*MIB+MIB-1)//MIB)*MIB
    for k in [0,1]:slots[f'rolling/checkpoint_{k}.bin']=rolling;slots[f'rolling/checkpoint_{k}.json']=256<<10
    for plan in plans:
        j=plan['job'];prefix='jobs/'+j['id']+'/';q=plan['q']
        for n,size in [('protocol.json',256<<10),('status.json',64<<10),('gate.json',256<<10),('gate.log',512<<10),
                       ('common_validation.json',256<<10),('risk.json',64<<10),('selection_lock.json',64<<10)]:slots[prefix+n]=size
        for n,data in plan['inputs'].items():slots[prefix+n]=len(data)
        for arm,spec in j['arms'].items():
            ap=prefix+'arms/'+arm+'/'
            for n,size in [('run.json',MIB),('status.json',64<<10),('curve.jsonl',MIB),('train.log',512<<10),
                           ('preflight.json',128<<10),('preflight.log',512<<10),('evaluation.json',MIB),
                           ('eval.log',MIB),('test.json',4*MIB),('test.log',512<<10)]:slots[ap+n]=size
            nmax=q['topology']['cap_points'] if spec['topology'] else q['initial_points']
            cap=((nmax*248+2*MIB+MIB-1)//MIB)*MIB
            for s in STEPS[1:]:slots[ap+f'{s}.ply']=cap;slots[ap+f'{s}_poses.npz']=128<<10
    st=os.statvfs(ROOT);assert st.f_bavail*st.f_frsize>24*GIB
    BASE.mkdir()
    for rel,size in slots.items():allocate(BASE/rel,size)
    for n,data in runtime.items():put(BASE/'runtime'/n,data)
    audits=[];jobs=[]
    for plan in plans:
        j=plan['job'];out=BASE/'jobs'/j['id'];q=copy.deepcopy(plan['q'])
        (out/'runtime').symlink_to(BASE/'runtime',target_is_directory=True)
        for n,data in plan['inputs'].items():put(out/n,data);assert sha(out/n)==hashlib.sha256(data).hexdigest()
        write(out/'common_validation.json',plan['common']);write(out/'risk.json',plan['risk'])
        q.update(seed=j['seed'],arms=j['arms'],data=plan['data_meta'],sample_sha256=plan['sample_sha256'],
            role='CEF_multiseed_completion',evaluation_reference=str(out/'test_reference.npz'),
            storage=dict(method='entire batch actually allocated; GPU4-only shared identity-checked Adam double buffer'),
            scope='Fixed seed42 R1000, continuation seeds42/43/44, existing development scenes. Same N049 training and pose100 selection. No generation or frontend changes.')
        q.pop('winner_lock',None)
        fixed={k:q[k]==plan['q'][k] for k in FIXED};assert all(fixed.values())
        write(out/'protocol.json',q);write(out/'status.json',dict(stage='prepared'))
        for arm in j['arms']:
            (out/'arms'/arm/'rolling').symlink_to(BASE/'rolling',target_is_directory=True)
            matrix.append(dict(key=key(j['scene'],j['family'],j['seed'],arm),job=j['id'],scene=j['scene'],family=j['family'],seed=j['seed'],arm=arm,stored_arm=arm,protocol=str(out/'protocol.json'),folder=str(out/'arms'/arm),reused=False))
        audits.append(dict(job=j['id'],canonical=plan['canonical'],canonical_sha256=plan['canonical_sha256'],
            fixed_fields=fixed,schedule_sha256=q['sample_sha256'],seed=q['seed'],source_sha256=q['source_sha256'],
            copied_inputs={n:sha(out/n) for n in plan['inputs']},common_validation_reused=True,test_RGB_read=False))
        jobs.append(j)
    assert len(matrix)==72 and len({x['key'] for x in matrix})==72
    physical=sum(p.stat().st_blocks*512 for p in BASE.rglob('*') if p.is_file() and not p.is_symlink())
    assert physical<24*GIB
    storage=dict(status='entire_batch_actually_allocated',physical_bytes_at_prepare=physical,logical_bytes=sum(slots.values()),
        physical_budget_bytes=24*GIB,emergency_logical_bytes=512*MIB,slots=slots,
        capacity_gate='Every posix_fallocate succeeded; per-file sizes and blocks must pass independent admission. df/du is not usable quota.',
        recovery_manifest=str(ADMISSION/'adam_tail_recovery.json'))
    p=dict(node='N049',jobs=jobs,matrix=matrix,scenes=SCENES,families=FAMILIES,seeds=SEEDS,arms=ARMS,steps=STEPS,
        total_cells=72,new_cells=50,reused_cells=22,storage=storage,gpu=4,gpu_uuid=UUID,
        wrapper_sha256=old['wrapper_sha256'],launcher_sha256=sha(__file__),frozen_runtime_sha256=old['frozen_runtime_sha256'],
        prerequisite=dict(folder=str(P2),protocol_sha256=sha(P2/'protocol.json'),launcher_sha256=read(P2/'protocol.json')['launcher_sha256']),
        protocol='Same exact R1000 per family, new Adam, 29k added updates; N049 real loss, topology/reset, sampler and checkpoint order unchanged.',
        seeds_scope='R1000/frontends are fixed seed42 sources. Only continuation view sampling and split RNG vary across42/43/44; paired arms share each sequence.',
        selection='Same5 disjoint validation frames, exactly100 frozen-map pose updates, min mean .8L1+.2DSSIM among1k/3k/7k/15k/30k; earliest tie.',
        test_policy='Existing22 result cells immutable, including4 from prerequisite F queue. Lock all50 new selections before any new CEF tests. No test-driven configuration/checkpoint changes.',
        scope='Part2 pure real RGB, previously inspected development scenes, Re10k9/DL3DV10/Waymo174 queries; Waymo fixed conditional reference. Only GPU4, never GPU6.')
    write(BASE/'storage.json',storage);write(BASE/'preparation_audit.json',dict(status='passed',audits=audits))
    write(BASE/'protocol.json',p);write(BASE/'status.json',dict(stage='prepared',new_cells=50,reused_cells=22,gpu=4,physical_reserved=physical))
    log('prepared',new_cells=50,reused_cells=22,physical_reserved=physical)


def assert_runtime():
    p=read(BASE/'protocol.json');assert sha(__file__)==p['launcher_sha256']
    assert all(sha(BASE/'runtime'/n)==h for n,h in p['frozen_runtime_sha256'].items())
    return p


def worker(job,phase,arm):
    assert_runtime();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='4'
    frozen().worker(job,phase,arm)


def done(path,expected='completed'):
    try:return read(path).get('status')==expected
    except (OSError,ValueError):return False


def lock_existing(p):
    if done(BASE/'reuse_lock.json','locked'):return read(BASE/'reuse_lock.json')
    assert read(P2/'status.json')['stage']=='completed'
    locked=[]
    for cell in [x for x in p['matrix'] if x['reused']]:
        q=read(cell['protocol']);folder=Path(cell['folder'])
        run=read(folder/'run.json');ev=read(folder/'evaluation.json');test=read(folder/'test.json')
        assert run['status']==ev['status']==test['status']=='completed'
        assert run['spec']==ARMS[cell['arm']] and run['source_sha256']==q['source_sha256']
        assert ev['selected_step']==test['selected_step']
        info=q['source'] if ev['selected_step']==1000 else run['checkpoints'][str(ev['selected_step'])]['path']
        assert sha(info)==test['model_sha256']
        locked.append(dict(key=cell['key'],files={n:dict(path=str(folder/n),sha256=sha(folder/n)) for n in ['run.json','evaluation.json','test.json']},selected_step=ev['selected_step'],model_sha256=test['model_sha256']))
    value=dict(status='locked',cells=locked,at_ns=time.time_ns());write(BASE/'reuse_lock.json',value);return value


def report():
    p=assert_runtime();reuse=read(BASE/'reuse_lock.json');lock=read(BASE/'selection_lock.json')
    checks={'reuse_locked':reuse['status']=='locked','new_selections_locked':lock['status']=='locked' and not lock['test_RGB_used']}
    rows=[];validation=[];views=[]
    for cell in p['matrix']:
        q=read(cell['protocol']);folder=Path(cell['folder']);run=read(folder/'run.json');ev=read(folder/'evaluation.json');test=read(folder/'test.json');tag=cell['key'];spec=ARMS[cell['arm']]
        checks[tag+'/complete']=run['status']==ev['status']==test['status']=='completed'
        checks[tag+'/budget']=run['new_updates']==29000 and run['total_updates']==30000 and run['camera_updates']==0
        checks[tag+'/source']=run['source_unchanged'] and run['source_sha256']==q['source_sha256']
        checks[tag+'/spec']=run['spec']==spec
        checks[tag+'/reset']=[x['step'] for x in run['events'] if x['kind']=='opacity_cap_reset']==([3000,6000,9000,12000] if spec['reset'] else [])
        checks[tag+'/topology']=sum(x['kind']=='topology' for x in run['events'])==(55 if spec['topology'] else 0)
        checks[tag+'/SH']=all(x['active_sh']==spec['sh'] for x in run['checkpoints'].values())
        checks[tag+'/cap']=all(x['points']<=q['topology']['cap_points'] for x in run['checkpoints'].values())
        for step in STEPS:
            v=ev['candidates'][str(step)];expected=q['source_sha256'] if step==1000 else run['checkpoints'][str(step)]['sha256']
            checks[f'{tag}/{step}/hash']=v['model_sha256']==expected
            checks[f'{tag}/{step}/frozen']=v['frozen_map'] and v['map_updates']==0 and v['pose_updates']==500
            for stage in ['before','after']:
                for k in ['psnr','ssim','lpips','photo']:checks[f'{tag}/{step}/{stage}/{k}']=abs(statistics.mean(x[stage][k] for x in v['rows'])-v['mean'][stage][k])<2e-12
                validation.append(dict(key=tag,step=step,stage=stage,selected=step==ev['selected_step'],**v['mean'][stage]))
        s=min(STEPS,key=lambda t:(ev['candidates'][str(t)]['mean']['after']['photo'],t))
        checks[tag+'/selection']=s==ev['selected_step']==test['selected_step']
        checks[tag+'/test_hash']=test['model_sha256']==ev['candidates'][str(s)]['model_sha256']
        count=174 if cell['scene'].startswith('waymo') else (10 if cell['scene'].startswith('dl3dv') else 9)
        checks[tag+'/test_frozen']=test['frozen_map'] and test['map_updates']==0 and test['pose_updates']==100*count and len(test['rows'])==count
        checks[tag+'/ate']=test['training_ate_original']==test['training_ate_current']
        if not cell['reused']:
            checks[tag+'/lock_selection']=s==lock['selected'][cell['job']][cell['stored_arm']]
            checks[tag+'/lock_time']=ev['selection_at_ns']<=lock['at_ns']
        else:
            item=next(x for x in reuse['cells'] if x['key']==tag)
            checks[tag+'/immutable']=all(sha(v['path'])==v['sha256'] for v in item['files'].values())
        for stage in ['before','after']:
            for k in ['psnr','ssim','lpips','photo']:checks[f'{tag}/test/{stage}/{k}']=abs(statistics.mean(x[stage][k] for x in test['rows'])-test['mean'][stage][k])<2e-12
            for v in test['rows']:views.append(dict(key=tag,name=v['name'],stage=stage,**v[stage]))
        rows.append(dict(key=tag,scene=cell['scene'],family=cell['family'],seed=cell['seed'],arm=cell['arm'],selected_step=s,
            reused=cell['reused'],test_views=count,mean=test['mean'],train_seconds=run['seconds'],ate=test['training_ate_original']['ate_reference_units'],model_sha256=test['model_sha256']))
    assert len(rows)==72 and all(checks.values()),{k:v for k,v in checks.items() if not v}
    lookup={(x['scene'],x['family'],x['seed'],x['arm']):x for x in rows};flat=[];aggregate=[];pairs=[];aggregate_pairs=[]
    for row in rows:
        for stage in ['before','after']:flat.append(dict(key=row['key'],scene=row['scene'],family=row['family'],seed=row['seed'],arm=row['arm'],step=row['selected_step'],stage=stage,reused=row['reused'],**row['mean'][stage]))
    for scene,family,arm,stage in itertools.product(SCENES,FAMILIES,ARMS,['before','after']):
        a=[lookup[scene,family,seed,arm] for seed in SEEDS]
        aggregate.append(dict(scene=scene,family=family,arm=arm,stage=stage,selected_steps='/'.join(str(x['selected_step']) for x in a),
            **{k+'_mean':statistics.mean(x['mean'][stage][k] for x in a) for k in ['psnr','ssim','lpips']},
            **{k+'_std':statistics.stdev(x['mean'][stage][k] for x in a) for k in ['psnr','ssim','lpips']}))
    contrasts=[('C_topology','A_control'),('E_SH3_topology_reset','A_control'),('F_SH0_topology_reset','A_control'),
               ('E_SH3_topology_reset','C_topology'),('F_SH0_topology_reset','C_topology'),('F_SH0_topology_reset','E_SH3_topology_reset')]
    for scene,family,(a,b),stage in itertools.product(SCENES,FAMILIES,contrasts,['before','after']):
        block=[]
        for seed in SEEDS:
            u=lookup[scene,family,seed,a];v=lookup[scene,family,seed,b]
            row=dict(scene=scene,family=family,seed=seed,candidate=a,control=b,stage=stage,
                candidate_step=u['selected_step'],control_step=v['selected_step'],**{k:u['mean'][stage][k]-v['mean'][stage][k] for k in ['psnr','ssim','lpips']})
            pairs.append(row);block.append(row)
        aggregate_pairs.append(dict(scene=scene,family=family,candidate=a,control=b,stage=stage,
            **{k+'_mean':statistics.mean(x[k] for x in block) for k in ['psnr','ssim','lpips']},
            **{k+'_std':statistics.stdev(x[k] for x in block) for k in ['psnr','ssim','lpips']},
            **{k+'_improved':sum(x[k]>0 if k!='lpips' else x[k]<0 for x in block) for k in ['psnr','ssim','lpips']}))
    def csv_slot(name,data):
        stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        raw=stream.getvalue().encode();path=BASE/name;assert len(raw)<=path.stat().st_size;put(path,raw+b' '*(path.stat().st_size-len(raw)))
    for name,data in [('selected_test_results.csv',flat),('validation_all_checkpoints.csv',validation),('test_per_view.csv',views),
                      ('aggregate_results.csv',aggregate),('paired_deltas.csv',pairs),('aggregate_paired_deltas.csv',aggregate_pairs)]:csv_slot(name,data)
    write(BASE/'verification.json',dict(status='passed',number=len(checks),checks=checks))
    write(BASE/'summary.json',dict(status='completed',rows=rows,aggregate=aggregate,paired_aggregate=aggregate_pairs,new_cells=50,reused_cells=22,checks=len(checks),at_ns=time.time_ns()))
    lines=['# N049 三场景原R/ΩR：A/C/E/F三种子完成表','',
        '50条补跑＋22条精确复用，72组合齐全。相同seed42 R1000，各续训seed42/43/44、同采样和29k新增预算；固定5检查点验证选点，主表为固定100步冻结地图测试定位后。',
        'Re10k9/DL3DV10/Waymo174张测试；Waymo固定条件参考。以下是每组3种子的均值±样本标准差。','',
        '| Scene | Family | Arm | Steps42/43/44 | PSNR | SSIM | LPIPS |','|---|---|---|---|---:|---:|---:|']
    for x in aggregate:
        if x['stage']=='after':lines.append(f"| {x['scene']} | {x['family']} | {x['arm']} | {x['selected_steps']} | {x['psnr_mean']:.6f}±{x['psnr_std']:.6f} | {x['ssim_mean']:.6f}±{x['ssim_std']:.6f} | {x['lpips_mean']:.6f}±{x['lpips_std']:.6f} |")
    lines+=['',f'服务器{len(checks)}项完整性/预算/公式/选点核验通过。所有方向和退化均完整保留，未根据测试回改选点。',
        '三种子只改变续训采样和分裂RNG，前端与R1000固定。既有开发场景/测试已被查看，不声称独立盲测或完整前端多种子。',
        '配对差值、均值/标准差、每指标改善种子数见aggregate_paired_deltas.csv；定位前成绩及原始ATE保留，不能归为相机精度改善。',
        '仍只用GPU4，未使用GPU6；当前F-cross为显式先决任务，完成后才接入本队列。']
    raw=('\n'.join(lines)+'\n').encode();path=BASE/'results.md';assert len(raw)<=path.stat().st_size;put(path,raw+b' '*(path.stat().st_size-len(raw)))
    return len(checks)


def queue():
    import fcntl
    p=assert_runtime()
    with (BASE/'queue.lock').open('r+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.time()+72*3600
        while read(P2/'status.json')['stage']!='completed':
            previous=read(P2/'status.json');assert previous['stage']!='failed',previous
            assert time.time()<deadline
            write(BASE/'status.json',dict(stage='waiting_prerequisite',prerequisite=str(P2),previous=previous,pid=os.getpid(),gpu=4,at_ns=time.time_ns()))
            time.sleep(15)
        assert sha(P2/'protocol.json')==p['prerequisite']['protocol_sha256']
        lock_existing(p)
        env=dict(os.environ,PROJECT_ROOT=str(ROOT),CUDA_VISIBLE_DEVICES='4',TORCH_HOME=str(ROOT/'.cache/torch'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TMPDIR='/tmp/n049_CEF16')
        Path(env['TMPDIR']).mkdir(exist_ok=True)
        def child(phase,job,arm=None):
            until=time.time()+7200
            while int(gpu()[2])>=100:
                write(BASE/'status.json',dict(stage='waiting_gpu4',phase=phase,job=job,arm=arm,pid=os.getpid()));assert time.time()<until;time.sleep(15)
            out=BASE/'jobs'/job;name={'gate':'gate.log','preflight':'preflight.log','train':'train.log','validate':'eval.log','test':'test.log'}[phase]
            target=out/name if phase=='gate' else out/'arms'/arm/name
            write(BASE/'status.json',dict(stage='running',phase=phase,job=job,arm=arm,gpu=4,pid=os.getpid(),at_ns=time.time_ns()))
            command=[str(ROOT/'.envs/n012/bin/python'),'-u',str(BASE/'runtime/CEF.py'),phase,'--job',job]
            if arm:command+=['--arm',arm]
            with target.open('r+b') as f:rc=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            if rc:
                write(BASE/'status.json',dict(stage='failed',phase=phase,job=job,arm=arm,returncode=rc));raise RuntimeError((phase,job,arm,rc))
            time.sleep(2)
        for job in p['jobs']:
            out=BASE/'jobs'/job['id']
            if not done(out/'gate.json','passed'):child('gate',job['id'])
            for arm in job['arms']:
                if not done(out/'arms'/arm/'preflight.json','passed'):child('preflight',job['id'],arm)
        for job in p['jobs']:
            for arm in job['arms']:
                out=BASE/'jobs'/job['id']/'arms'/arm
                if not done(out/'run.json'):child('train',job['id'],arm)
                if not done(out/'evaluation.json'):child('validate',job['id'],arm)
        selected={j['id']:{a:read(BASE/'jobs'/j['id']/'arms'/a/'evaluation.json')['selected_step'] for a in j['arms']} for j in p['jobs']}
        lock=dict(status='locked',selected=selected,test_RGB_used=False,at_ns=time.time_ns());write(BASE/'selection_lock.json',lock)
        for job in p['jobs']:
            out=BASE/'jobs'/job['id'];write(out/'selection_lock.json',dict(status='locked',selected=selected[job['id']],test_RGB_used=False,at_ns=lock['at_ns']))
            for arm in job['arms']:
                if not done(out/'arms'/arm/'test.json'):child('test',job['id'],arm)
        checks=report();reserve=BASE/'emergency.reserve';before=reserve.stat().st_blocks*512
        with reserve.open('r+b') as f:f.truncate(0);f.flush();os.fsync(f.fileno())
        write(BASE/'status.json',dict(stage='completed',new_cells=50,total_cells=72,gpu=4,gpu4_after=gpu(),checks=checks,emergency_released_physical_bytes=before,at_ns=time.time_ns()))
        log('completed',new_cells=50,total_cells=72,checks=checks,gpu=gpu())


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','queue','gate','preflight','train','validate','test','report']);ap.add_argument('--job');ap.add_argument('--arm',choices=list(ARMS));args=ap.parse_args()
    try:
        if args.phase=='prepare':prepare()
        elif args.phase=='queue':queue()
        elif args.phase=='report':report()
        else:worker(args.job,args.phase,args.arm)
    except Exception:
        if (BASE/'status.json').is_file():write(BASE/'status.json',dict(stage='failed',phase=args.phase,job=args.job,arm=args.arm,error=traceback.format_exc(),at_ns=time.time_ns()))
        raise
