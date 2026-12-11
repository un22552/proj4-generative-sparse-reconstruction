"""Rebuild only the seven missing N067 intervals from the original frozen CEF."""
from dl3dv_active_plan import R,A,T,S,read,write,sha,rgb,trajectory
from dl3dv_active_round2 import call
from pathlib import Path
from PIL import Image
import numpy as np
import sys,shutil
B=R/'results/dl3dv_ten_hp025_seed42'
OLD=B/'archive'
RUN=Path(__file__).resolve()
def prep():
    import train,torch
    train.setup_gpu()
    p=read(A/'protocol.json');src=p['source']
    plan=read(OLD/'protocol.json')
    locks=read(OLD/'training_lock.json')
    assert sha(OLD/'protocol.json')==locks['protocol_sha']
    assert src['model']['sha256']==plan['source']['model']['sha256']
    assert src['names']==plan['source']['names']
    assert sha(p['source_data'])==plan['source_data_sha']
    data=np.load(p['source_data'])
    traj=[trajectory(data,i) for i in range(10)]
    model=train.create_model(S)
    assert train.model_hash(model.model)==read(T/S/'fixed6000.json')['initial_hashes']
    with torch.no_grad():
        for i,item in enumerate(plan['segments']):
            sid=item['id']
            if not sid.startswith('interval'):
                d=B/'pool'/str(i)
                d.parent.mkdir(exist_ok=True)
                if not d.exists():d.symlink_to(A/'segments'/sid,target_is_directory=True)
                assert sha(d/'targets.npz')==locks['target_sha'][sid]
                continue
            d=B/'pool'/str(i)
            for sub in ['native','whole/control','whole/generated']:(d/sub).mkdir(exist_ok=True,parents=True)
            poses,ks=traj[i]
            np.savez_compressed(d/'trajectory.npz',poses=poses,K=ks)
            controls=[]
            for j,(pose,k) in enumerate(zip(poses,ks)):
                im=rgb(model.render(pose,k,256,256))
                im.save(d/'native'/f'{j:03d}.png')
                if j in (0,48):
                    name=src['names'][i+int(j==48)]
                    f=Path(src['train_rgb'])/name;assert sha(f)==src['train_hash'][name]
                    im=Image.open(f).convert('RGB')
                a=np.array(im.resize((480,480),Image.Resampling.BICUBIC))
                f=d/'whole/control'/f'{j:03d}.png'
                Image.fromarray(np.pad(a,((0,0),(120,120),(0,0)),mode='reflect')).save(f)
                controls.append(sha(f))
                (d/'whole/generated'/f'{j:03d}.png').touch(exist_ok=True)
            for name in ('targets.npz','preview.png'):(d/name).touch(exist_ok=True)
            write(d/'input_audit.json',dict(status='passed',controls=controls,pose_sha=sha(d/'trajectory.npz')))
            shutil.copyfile(A/'segments/early/protocol.json',d/'protocol.json')
            code=(R/'recovery/generate_original.py').read_text()
            code=code[:code.index(';B=')]+';B=Path(__file__).resolve().parent'+code[code.index(';mode='):]
            code=code.replace("os.environ['CUDA_VISIBLE_DEVICES']=='4'","os.environ['CUDA_VISIBLE_DEVICES']==os.environ['PAPER_GPU4_UUID']")
            compile(code,'generate.py','exec')
            (d/'generate.py').write_text(code)
            shutil.copyfile(T/'segments/early/pack.py',d/'pack.py')

    write(B/'prepared.json',dict(source=src['model']['sha256'],script=sha(RUN)))

def run():
    assert shutil.disk_usage(B).free>8*2**30
    call('n012',[RUN,'prep'],B,'prep',B/'prepared.json')
    assert read(B/'prepared.json')['script']==sha(RUN)
    locks=read(OLD/'training_lock.json')
    matches={}
    for i,item in enumerate(read(OLD/'protocol.json')['segments']):
        sid=item['id'];d=B/'pool'/str(i)
        if sid.startswith('interval'):
            call('gsfixer',[d/'generate.py','whole'],d,'generate',d/'whole/inference.json')
            log=read(d/'whole/inference.json')
            assert log['controls']==read(d/'input_audit.json')['controls'] and log['seed']==42 and log['steps']==50 and not log['cache']
            call('n012',[d/'pack.py',S,'early'],d,'pack',d/'target_audit.json')
            audit=read(d/'target_audit.json')
            assert audit['catastrophic_gate_passed'] and sha(d/'targets.npz')==audit['target_sha']
        actual=sha(d/'targets.npz')
        matches[sid]=dict(actual=actual,original=locks['target_sha'][sid],match=actual==locks['target_sha'][sid],trajectory=sha(d/'trajectory.npz'))
        print('TARGET',sid,matches[sid]['match'],flush=True)
        write(B/'targets_progress.json',matches)
    write(B/'targets_locked.json',matches)

if __name__=='__main__':
    if len(sys.argv)>1:prep()
    else:run()
