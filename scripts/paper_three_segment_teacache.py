"""Paired TeaCache timing and paper-protocol reconstruction on DL3DV-2."""
from pathlib import Path
import os, sys, json, hashlib, time, subprocess, traceback
import numpy as np
from PIL import Image

R = Path(os.environ['PROJECT_ROOT'])
OUT = R/'results/dl3dv_paper3_teacache_seed42'
PAPER = R/'results/part3_matched6000_20261122'
SCENE = 'dl3dv-2'
SOURCE = R/'results/n064_cross_multisegment_20261118'/SCENE
OLD = R/'results/dl3dv_paper6k_matched_seed42'
IDS = ['early','middle','late']
ARMS = {'off':0.0,'tea010':0.10}

def read(path):
    return json.loads(path.read_bytes().rstrip(b'\x00 \r\n'))

def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def replace_once(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)

def reserve(path,n):
    if path.exists(): return
    with path.open('xb') as file:
        os.posix_fallocate(file.fileno(),0,n)

def status(stage, **extra):
    write(OUT/'status.json',dict(stage=stage,time=time.time(),**extra))

def setup():
    for arm,threshold in ARMS.items():
        arm_dir=OUT/arm
        arm_dir.mkdir(exist_ok=True)
        scratch=Path('/tmp')/OUT.name/arm
        scratch.mkdir(parents=True,exist_ok=True)
        for name in ['segments',SCENE]:
            (scratch/name).mkdir(exist_ok=True)
            if not (arm_dir/name).exists(): (arm_dir/name).symlink_to(scratch/name)
        design=read(PAPER/'design.json')
        design.update(paper_baseline=str(PAPER),threshold=threshold)
        write(arm_dir/'design.json',design)
        train=replace_once((PAPER/'train.py').read_text(),"with np.load(z/'targets.npz') as targets:", "path=OUT/'segments'/sid/'targets.npz'\n                assert sha(path)==read(OUT/'target_lock.json')[sid]\n                with np.load(path) as targets:")
        (arm_dir/'train.py').write_text(train)
        common=replace_once((PAPER/'common.py').read_text(),"if (folder/'protocol.json').exists():","report['actual_target_hashes']=read(OUT/'target_lock.json')\n    if (folder/'protocol.json').exists():")
        (arm_dir/'common.py').write_text(common)
        (arm_dir/'refresh.py').write_bytes((PAPER/'refresh.py').read_bytes())
        (arm_dir/'score_one.py').write_bytes((OLD/'w1/score_one.py').read_bytes())
        if not (arm_dir/SCENE/'fixed6000.json').exists():
            reserve(scratch/'training.reserve',400<<20)
        for sid in IDS:
            src=SOURCE/'segments'/sid
            seg=arm_dir/'segments'/sid
            gen=seg/'whole/generated'
            gen.mkdir(parents=True,exist_ok=True)
            for rel in ['native','protocol.json','input_audit.json','whole/control']:
                if not (seg/rel).exists(): (seg/rel).symlink_to(src/rel)
            slots=read(src/'protocol.json')['slots']
            for i in range(49):
                name=f'whole/generated/{i:03d}.png'
                reserve(seg/name,slots[name])
            reserve(seg/'targets.npz',13<<20)
            reserve(seg/'preview.png',3<<20)
            code=(src/'generate.py').read_text()
            start=code.index(';B='); end=code.index(';mode=',start)
            code=code[:start]+";B=Path(__file__).resolve().parent"+code[end:]
            code=replace_once(code,"os.environ['CUDA_VISIBLE_DEVICES']=='4'","os.environ['CUDA_VISIBLE_DEVICES']==os.environ['PAPER_GPU4_UUID']")
            code=replace_once(code,'from pipeline_cogvideox_video2video_control', "sys.path.insert(0,str(R/'scripts'))\nfrom gsfixer_teacache import install,CacheState\ninstall(CogVideoXCrossTransformer3DModel)\nfrom pipeline_cogvideox_video2video_control")
            code=replace_once(code,' vae=Autoencoder',f' transformer._n005_cache=CacheState({threshold},steps=50)\n vae=Autoencoder')
            code=replace_once(code,'cache=False,',f'cache={bool(threshold)},tea=transformer._n005_cache.summary(),')
            (seg/'generate.py').write_text(code)
            pack=(R/'scripts/n064_targets.py').read_text()
            pack=replace_once(pack,"D=B/'segments'/sid","D=Path(__file__).resolve().parent")
            (seg/'pack.py').write_text(pack)
    write(OUT/'environment.json',dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],cache_source_sha=digest(R/'scripts/gsfixer_teacache.py'),paper_training_sha=digest(PAPER/'train.py'),order=[['off','tea010'],['tea010','off'],['off','tea010']],paper_schedule_sha=digest(PAPER/SCENE/'schedule.npy')))

def run(arm,label,exe,args,marker):
    record=OUT/arm/(label+'.time.json')
    if marker.exists() and record.exists(): return
    assert not marker.exists(),str(marker)
    status(label,arm=arm)
    start=time.monotonic()
    with (OUT/arm/(label+'.log')).open('ab') as log:
        subprocess.run([str(R/'.envs'/exe/'bin/python'),'-u',*map(str,args)],cwd=OUT/arm,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert marker.is_file()
    write(record,dict(seconds=time.monotonic()-start))

def main():
    OUT.mkdir(exist_ok=True)
    env=read(OLD/'env.json')
    os.environ.update(env)
    gpu=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,PROJ4_GPU=gpu,PAPER_GPU4_UUID=gpu,PROJ4_ROOT=str(R),PROJECT_ROOT=str(R))
    used=int(subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))
    assert used<1500,used
    status('reserving');setup()
    for sid,order in zip(IDS,[['off','tea010'],['tea010','off'],['off','tea010']]):
        for arm in order:
            seg=OUT/arm/'segments'/sid
            run(arm,'generate_'+sid,'gsfixer',[seg/'generate.py','whole'],seg/'whole/inference.json')
            run(arm,'pack_'+sid,'n012',[seg/'pack.py',SCENE,sid],seg/'target_audit.json')
            orig=SOURCE/'segments'/sid
            curr=read(seg/'whole/inference.json')
            old=read(orig/'whole/inference.json')
            assert curr['controls']==old['controls']
            with np.load(orig/'targets.npz') as a,np.load(seg/'targets.npz') as b:
                err=np.abs(a['tiled'].astype(np.int16)-b['tiled'].astype(np.int16))
            write(seg/'parity.json',dict(exact_pngs=sum(x['sha256']==y['sha256'] for x,y in zip(curr['outputs'],old['outputs'])),target_mae_rgb8=float(err.mean()),target_max_rgb8=int(err.max())))
    for arm in ARMS:
        base=OUT/arm
        write(base/'target_lock.json',{sid:digest(base/'segments'/sid/'targets.npz') for sid in IDS})
        reservation=(base/SCENE).resolve().parent/'training.reserve'
        if reservation.is_file():
            reservation.unlink()
        for n in [3000,6000]:
            run(arm,'train_'+str(n),'n012',[base/'train.py',SCENE,'fixed',n],base/SCENE/f'fixed{n}.json')
        assert digest(base/SCENE/'schedule.npy')==digest(PAPER/SCENE/'schedule.npy')
        run(arm,'score','n012',[base/'score_one.py','fixed6000'],base/'fixed6000_per_view.json')
    report=Path(__file__).with_name('paper_three_segment_teacache_report.py')
    subprocess.run([sys.executable,str(report),str(OUT)],check=True)
    status('completed')

if __name__=='__main__':
    try: main()
    except Exception as e:
        last=read(OUT/'status.json') if (OUT/'status.json').exists() else {}
        status('failed',previous=last,error=repr(e))
        traceback.print_exc()
        sys.exit(1)
