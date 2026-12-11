"""Matched Round 2. Refresh three trajectories, restore the same Adam state, score frozen poses."""
from dl3dv_active_plan import R,A,B,S,T,IDS,read,write,sha
from pathlib import Path
import sys,os,time,subprocess,shutil,json
import numpy as np

def call(exe,args,d,stage,marker):
    if marker.is_file() and marker.stat().st_size:return
    used=int(subprocess.check_output(['nvidia-smi','-i',os.environ['SEN_PHYSICAL_GPU'],'--query-gpu=memory.used','--format=csv,noheader,nounits']))
    assert used<1500,used
    print('START',d.name,stage,time.ctime(),flush=True)
    t=time.monotonic()
    with (d/(stage+'.log')).open('ab') as f:
        subprocess.run([R/'.envs'/exe/'bin/python','-u',*map(str,args)],cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert marker.is_file() and marker.stat().st_size
    write(d/(stage+'.time.json'),dict(seconds=time.monotonic()-t))
    print('DONE',d.name,stage,time.ctime(),flush=True)

def fork(arm,plan):
    d=B/arm; folder=d/S
    folder.mkdir(exist_ok=True,parents=True)
    (d/'segments').mkdir(exist_ok=True)
    cfg=read(A/'protocol.json')
    targets={}
    for sid,i in zip(IDS,plan[arm]):
        pool=B/'pool'/str(i)
        link=d/'segments'/sid
        if not link.exists():link.symlink_to(pool,target_is_directory=True)
        assert link.resolve()==pool.resolve()
        targets[sid]=sha(pool/'targets.npz')
        assert targets[sid]==read(pool/'target_audit.json')['target_sha']
    # The original active union is fixed for both trajectories to isolate planning.
    if not (d/'active').exists():(d/'active').symlink_to(A/'active',target_is_directory=True)
    write(d/'protocol.json',dict(cfg,segments=[dict(id=sid,pair=[i,i+1],names=plan['candidates'][i]['names']) for sid,i in zip(IDS,plan[arm])]))
    write(d/'target_lock.json',targets)
    for src,dst in [(T/'design.json',d/'design.json'),(T/'score_one.py',d/'score_one.py'),(T/S/'schedule.npy',folder/'schedule.npy'),(T/S/'fixed3000.json',folder/'fixed3000.json')]:
        if not dst.exists():shutil.copyfile(src,dst)
        assert sha(src)==sha(dst)
    info=dict(source_sha=cfg['source']['model']['sha256'],schedule_sha=sha(folder/'schedule.npy'),parent=plan['source'],arm=arm,
              choices=plan[arm],plan_sha=sha(B/'plan.json'),actual_target_hashes=targets,training_program_sha=sha(T/'train.py'),
              round2_wrapper=sha(Path(__file__)),active_sha={k:sha(d/'active'/(k+'.npz')) for k in IDS},anchor='fixed3000',adam='continue')
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==info
    else:write(folder/'protocol.json',info)

def train_arm(arm,plan):
    import train
    d=B/arm
    proof=read(d/S/'protocol.json')
    assert sha(T/S/'fixed3000.pt')==plan['source']==proof['parent']
    assert sha(d/S/'schedule.npy')==plan['schedule']==proof['schedule_sha']
    assert proof['choices']==plan[arm] and proof['plan_sha']==sha(B/'plan.json')
    assert sha(T/'train.py')==read(T/S/'protocol.json')['training_program_sha']
    for sid in IDS:
        z=d/'segments'/sid
        assert sha(z/'trajectory.npz')==read(z/'input_audit.json')['pose_sha']
        assert sha(d/'active'/(sid+'.npz'))==read(R/'results/dl3dv_paper3_teacache_seed42/off'/S/'protocol.json')['segments'][sid]['mask_sha']
    original_create=train.create_model
    original_load=train.load_state
    def create(scene):
        r=original_create(scene)
        train.restore(r.model,original_load(T/S,'fixed3000'))
        assert train.model_hash(r.model)==read(T/S/'fixed3000.json')['parameter_hashes']
        return r
    train.OUT=d
    train.archive=lambda scene:d
    train.original_segment=lambda scene,sid:d/'segments'/sid
    train.prepare=lambda scene:proof
    train.create_model=create
    train.load_state=lambda folder,label:original_load(T/S if label=='fixed3000' else folder,label)
    train.train(S,'fixed',6000)
    m=read(d/S/'fixed6000.json')
    assert m['outside_unchanged'] and m['parent_sha']==plan['source'] and set(m['adam_steps'])=={6000}

def run(plan):
    assert shutil.disk_usage(B).free>8*2**30
    for pos,sid in enumerate(IDS):
        for arm in (['fixed','active'] if pos!=1 else ['active','fixed']):
            i=plan[arm][pos];d=B/'pool'/str(i)
            locks=read(d/'input_audit.json')
            assert locks['controls']==[sha(d/'whole/control'/f'{j:03d}.png') for j in range(49)]
            call('gsfixer',[d/'generate.py','whole'],d,'generate',d/'whole/inference.json')
            log=read(d/'whole/inference.json')
            assert log['controls']==locks['controls'] and log['seed']==42 and log['steps']==50 and not log['cache']
            call('n012',[d/'pack.py',S,sid],d,'pack',d/'target_audit.json')
            assert read(d/'target_audit.json')['catastrophic_gate_passed']
    for arm in ['fixed','active']:
        fork(arm,plan)
        d=B/arm
        call('n012',[Path(__file__).resolve(),arm],d,'train',d/S/'fixed6000.json')
        call('n012',[d/'score_one.py','fixed6000'],d,'score',d/'fixed6000_per_view.json')
    scores={}
    for key,d in [('no_refresh',T),('fixed',B/'fixed'),('active',B/'active')]:
        rows=read(d/'fixed6000_per_view.json')
        assert len(rows)==len({r['name'] for r in rows})==290
        scores[key]={k:{m:float(np.mean([r[k][m] for r in rows])) for m in ['psnr','ssim','lpips']} for k in ['train_only_sim3','fixed_after100']}
    write(B/'summary.json',scores)
    print('FINISHED',scores)

if __name__=='__main__':
    assert sha(B/'plan.json')==read(B/'prepared.json')['plan_sha']
    plan=read(B/'plan.json')
    if len(sys.argv)==1:run(plan)
    else:train_arm(sys.argv[1],plan)
