"""One frozen long-run midpoint conditions two half-length GSFixer videos."""
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image
from dl3dv_active_plan import R,A,T,S,read,write,sha,rgb,trajectory
from dl3dv_active_round2 import call

D=R/'results/dl3dv_bridge_seed42'
MID=T/'segments/middle'
TRAJ=A/'segments/middle/trajectory.npz'
ARMS=['left','right']
SELF=Path(__file__).resolve()


def prep():
    import train
    import torch
    train.setup_gpu()
    train.prepare(S)
    model=train.create_model(S)
    frozen=train.model_hash(model.model)
    assert frozen==read(T/S/'fixed6000.json')['initial_hashes']
    assert sha(MID/'targets.npz')==read(T/'target_lock.json')['middle']
    bridge=np.load(MID/'targets.npz')['tiled'][24]
    orig=read(MID/'whole/inference.json')
    p=np.load(TRAJ)
    plan=dict(split=24,seed=42,script=sha(SELF),trajectory_sha=sha(TRAJ),
              source=sha(MID/'targets.npz'),anchor='aligned long-run frame 24, chosen by temporal midpoint',
              cef=read(A/'protocol.json')['source']['model']['sha256'],parts={})
    for half,tag in enumerate(ARMS):
        d=D/'off/segments'/tag
        for sub in ['native','whole/control','whole/generated']:
            (d/sub).mkdir(parents=True,exist_ok=True)
        for name in ['generate.py','pack.py','protocol.json']:
            shutil.copyfile(MID/name,d/name)
        a=24*half
        ix=[a,a+24]
        poses,ks=trajectory(dict(train_poses=p['poses'][ix],train_K=p['K'][ix]),0)
        for vals,key in [(poses,'poses'),(ks,'K')]:
            original=p[key][a:a+25]
            np.testing.assert_allclose(vals[::2],original,atol=1e-10,rtol=0)
            vals[::2]=original
            np.testing.assert_array_equal(vals[::2],original)
        np.savez_compressed(d/'trajectory.npz',poses=poses,K=ks)
        hashes=[]
        with torch.no_grad():
            for j,(pose,k) in enumerate(zip(poses,ks)):
                file=f'{j:03d}.png'
                native=d/'native'/file
                control=d/'whole/control'/file
                if j%2==0:
                    old=a+j//2
                    name=f'{old:03d}.png'
                    shutil.copyfile(MID/'native'/name,native)
                    if old!=24:
                        shutil.copyfile(MID/'whole/control'/name,control)
                        assert sha(control)==orig['controls'][old]
                    else:
                        im=Image.fromarray(bridge)
                else:
                    im=rgb(model.render(pose,k,256,256))
                    im.save(native)
                if j%2 or a+j//2==24:
                    square=np.array(im.resize((480,480),Image.Resampling.BICUBIC))
                    Image.fromarray(np.pad(square,((0,0),(120,120),(0,0)),mode='reflect')).save(control)
                hashes.append(sha(control))
                (d/'whole/generated'/file).touch()
        for name in ['targets.npz','preview.png']:
            (d/name).touch()
        plan['parts'][tag]=dict(status='passed',controls=hashes,pose_sha=sha(d/'trajectory.npz'))
        write(d/'input_audit.json',plan['parts'][tag])
    assert plan['parts']['left']['controls'][-1]==plan['parts']['right']['controls'][0]
    assert train.model_hash(model.model)==frozen
    write(D/'plan.json',plan)


def run():
    D.mkdir(exist_ok=True)
    assert shutil.disk_usage(D).free>4*2**30
    call('n012',[SELF,'prepare'],D,'prepare',D/'plan.json')
    plan=read(D/'plan.json')
    assert plan['script']==sha(SELF) and plan['source']==sha(MID/'targets.npz')
    assert plan['trajectory_sha']==sha(TRAJ)
    old=read(MID/'whole/inference.json')
    out=np.load(MID/'targets.npz')['tiled'].copy()
    assigned=[24]
    audit={}
    for part,tag in enumerate(ARMS):
        d=D/'off/segments'/tag
        for name in ['generate.py','pack.py','protocol.json']:
            assert sha(d/name)==sha(MID/name)
        assert plan['parts'][tag]['pose_sha']==sha(d/'trajectory.npz')
        assert plan['parts'][tag]['controls']==[sha(d/'whole/control'/f'{j:03d}.png') for j in range(49)]
        call('gsfixer',[d/'generate.py','whole'],d,'generate',d/'whole/inference.json')
        gen=read(d/'whole/inference.json')
        for k in ['steps','frames','seed','cache','script_sha','weight_config_sha']:
            assert gen[k]==old[k],k
        assert gen['controls']==plan['parts'][tag]['controls']
        assert not gen['cache'] and gen['steps']==50 and gen['seed']==42
        call('n012',[d/'pack.py',S,'middle'],d,'pack',d/'target_audit.json')
        m=read(d/'target_audit.json')
        assert m['catastrophic_gate_passed'] and m['target_sha']==sha(d/'targets.npz')
        ix=part*24+np.arange(1,24)
        out[ix]=np.load(d/'targets.npz')['tiled'][2:48:2]
        assigned.extend(ix.tolist())
        audit[tag]=dict(sha=m['target_sha'],seconds=gen['seconds_total'])
    assert sorted(assigned)==list(range(1,48))
    assert np.array_equal(out[[0,24,48]],np.load(MID/'targets.npz')['tiled'][[0,24,48]])
    np.savez_compressed(D/'targets.npz',tiled=out)
    write(D/'complete.json',dict(target_sha=sha(D/'targets.npz'),plan_sha=sha(D/'plan.json'),
                                 generated=46,retained=[24],parts=audit))
    print('BRIDGE READY',audit,flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        prep()
    else:
        run()
