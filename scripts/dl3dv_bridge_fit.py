"""Replay the paper 6000-step schedule, replacing only middle targets."""
from pathlib import Path
import sys
import shutil
import numpy as np
from dl3dv_active_plan import R,T,S,IDS,read,write,sha
from dl3dv_bridge import D as SOURCE, TRAJ, call

D=R/'results/dl3dv_bridge_fit_seed42'
ROOT=D
RUN = Path(__file__).resolve()


def lock(path,obj):
    if path.exists():
        assert read(path)==obj,path
    else:
        write(path,obj)


def train_step(step):
    import train
    base=train.prepare(S)
    proof=read(D/S/'protocol.json')
    assert proof['base']==base and proof['wrapper']==sha(RUN)
    assert proof['schedule_sha']==sha(D/S/'schedule.npy')==base['schedule_sha']
    assert proof['actual_target_hashes']==read(D/'target_lock.json')
    assert proof['controls_sha']==sha(SOURCE/'complete.json')
    train.OUT=D
    train.prepare=lambda scene:proof
    train.train(S,'fixed',step)
    m=read(D/S/f'fixed{step}.json')
    ref=read(T/S/f'fixed{step}.json')
    for k in ['raw_source','initial_hashes','sample_schedule','active','outside_unchanged','adam_steps']:
        assert m[k]==ref[k],k
    assert m['outside_unchanged'] and all((m['target_hashes'][s]!=ref['target_hashes'][s])==(s=='middle') for s in IDS)
    if step==6000:
        prev=read(D/S/'fixed3000.json')
        assert m['parent_sha']==prev['sha256'] and m['fork_hashes']==prev['parameter_hashes']


def score():
    call('n012',[D/'score_one.py','fixed6000'],D,'score',D/'fixed6000_per_view.json')
    results={}
    names=None
    for key,folder in [('original',T),('bridge',D)]:
        rows=sorted(read(folder/'fixed6000_per_view.json'),key=lambda r:r['name'])
        ns=[r['name'] for r in rows]
        assert len(ns)==len(set(ns))==290 and (names is None or ns==names)
        names=ns
        idx=(np.array([int(n[6:-4]) for n in ns])-1)//30
        hit=np.isin(idx,[1,5,8])
        assert hit.sum()==87
        results[key]={}
        for name,mask in [('full',idx>=0),('covered',hit),('other',~hit),('early',idx==1),('middle',idx==5),('outside_middle',idx!=5),('late',idx==8)]:
            item=dict(n=int(mask.sum()))
            for mode in ['train_only_sim3','fixed_after100']:
                item[mode]={m:float(np.array([r[mode][m] for r in rows])[mask].mean()) for m in ['psnr','ssim','lpips']}
            results[key][name]=item
        print(key,results[key]['full'],flush=True)
    write(ROOT/'summary.json',results)



def main():
    from common import prepare
    base=prepare(S)
    (D/S).mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(D).free > 6*2**30
    meta=read(SOURCE/'complete.json')
    plan=read(SOURCE/'plan.json')
    assert meta['plan_sha']==sha(SOURCE/'plan.json') and plan['trajectory_sha']==sha(TRAJ)
    assert plan['source']==sha(T/'segments/middle/targets.npz')
    assert sha(SOURCE/'targets.npz')==meta['target_sha']
    assert sha(T/'train.py')==read(T/S/'protocol.json')['training_program_sha']
    hashes={}
    for sid in IDS:
        orig=T/'segments'/sid/'targets.npz'
        assert sha(orig)==read(T/'target_lock.json')[sid]
        src=SOURCE/'targets.npz' if sid=='middle' else orig
        link=D/'segments'/sid/'targets.npz'
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():link.symlink_to(src)
        assert link.resolve()==src.resolve()
        hashes[sid]=sha(link)
        changed=np.any(np.load(link)['tiled']!=np.load(orig)['tiled'],axis=(1,2,3))
        assert np.where(changed)[0].tolist()==([i for i in range(1,48) if i!=24] if sid=='middle' else [])
    for name in ['design.json',f'{S}/schedule.npy','score_one.py']:
        if not (D/name).exists():
            shutil.copyfile(T/name,D/name)
        assert sha(D/name)==sha(T/name)
    lock(D/'target_lock.json',hashes)
    lock(D/S/'protocol.json',dict(base=base,source_sha=base['source_sha'],schedule_sha=base['schedule_sha'],
         actual_target_hashes=hashes,wrapper=sha(RUN),controls_sha=sha(SOURCE/'complete.json')))
    for step in [3000,6000]:
        call('n012',[RUN,step],D,'train'+str(step),D/S/f'fixed{step}.json')
    score()
    print('COMPLETE',flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        train_step(int(sys.argv[1]))
