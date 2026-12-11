"""DL3DV-2 second round: current-map visibility planning versus fixed interpolation."""
from pathlib import Path
import itertools, json, os, shutil, subprocess, sys, time
import numpy as np
from PIL import Image

R = Path(os.environ['PROJ4_ROOT'])
S = 'dl3dv-2'
B = R/'results/dl3dv_active_r2_seed42'
T = R/'results/dl3dv_paper3_sencache_seed42/off'
A = R/'results/n064_cross_multisegment_20261118'/S
IDS = ['early','middle','late']
sys.path.insert(0,str(T))
from common import read, write, sha

def trajectory(data,i):
    from scipy.spatial.transform import Rotation,Slerp
    a,b=data['train_poses'][i:i+2]
    ka,kb=data['train_K'][i:i+2]
    rotate=Slerp([0,1],Rotation.from_matrix(np.stack([a[:3,:3],b[:3,:3]])))
    poses=[];ks=[]
    for t in np.linspace(0,1,49):
        pose=np.eye(4)
        pose[:3,:3]=rotate(t).as_matrix()
        pose[:3,3]=(1-t)*a[:3,3]+t*b[:3,3]
        poses.append(pose);ks.append((1-t)*ka+t*kb)
    return np.array(poses),np.array(ks)

def choose(scores):
    # Three disjoint endpoint pairs, with deterministic chronological tie-breaking.
    legal=[x for x in itertools.combinations(range(len(scores)),3)
           if min(np.diff(x))>=2]
    assert np.isfinite(scores).all() and legal
    return list(max(legal,key=lambda x:sum(scores[j] for j in x)))

def plan():
    import torch,train
    train.setup_gpu()
    p=read(A/'protocol.json');src=p['source']
    assert sha(p['source_data'])==p['source_data_sha']
    with np.load(p['source_data']) as a:
        data={k:a[k] for k in ['train_names','train_poses','train_K','train_sizes']}
    assert data['train_names'].tolist()==src['names'] and np.all(data['train_sizes']==256)
    model=train.create_model(S)
    state=train.load_state(T/S,'fixed3000')
    train.restore(model.model,state)
    assert train.model_hash(model.model)==read(T/S/'fixed3000.json')['parameter_hashes']
    traj=[trajectory(data,i) for i in range(len(src['names'])-1)]
    fixed=[s['pair'][0] for s in p['segments']]
    for sid,i in zip(IDS,fixed):
        with np.load(A/'segments'/sid/'trajectory.npz') as z:
            np.testing.assert_allclose(z['poses'],traj[i][0],rtol=0,atol=1e-10)
            np.testing.assert_allclose(z['K'],traj[i][1],rtol=0,atol=1e-10)
    # Color derivative integrates T*alpha over pixels, including occlusion.
    fn=model.render_fn
    def paint(pose,k,colors):
        model.render_fn=lambda *a,**kw:fn(*a,override_color=colors,**kw)
        try:return model.render(pose,k,256,256)
        finally:model.render_fn=fn
    support=torch.zeros(len(model.model.get_xyz),device='cuda')
    for pose,k in zip(data['train_poses'],data['train_K']):
        c=torch.full((len(support),3),.5,device='cuda',requires_grad=True)
        image=paint(pose,k,c)[0]
        mass=torch.autograd.grad(image.sum(),c)[0][:,0]
        assert torch.isfinite(mass).all() and torch.allclose(mass.sum(),2*image.sum(),rtol=2e-4)
        support+=(mass>=.1).float()
    colors=torch.stack([torch.ones_like(support),1/(1+support),torch.zeros_like(support)],1)
    rows=[];panel=Image.new('RGB',(256*5,256*4))
    with torch.no_grad():
        for i,(poses,ks) in enumerate(traj):
            samples=[]
            for j in (8,16,24,32,40):
                alpha,weak,_=paint(poses[j],ks[j],colors)
                risk=1-alpha+weak
                assert risk.min()>=-1e-5 and risk.max()<=1.0001
                samples.append([float((1-alpha).mean()),float(weak.mean())])
                if j==24:
                    loc=(256*(i%5),512*(i//5))
                    panel.paste(rgb(model.render(poses[j],ks[j],256,256)),loc)
                    panel.paste(rgb(torch.stack([risk,risk.square(),torch.zeros_like(risk)])),(loc[0],loc[1]+256))
            holes,weak=np.mean(samples,axis=0)
            rows.append(dict(index=i,names=src['names'][i:i+2],holes=float(holes),weak=float(weak),score=float(holes+weak),samples=samples))
    active=choose([x['score'] for x in rows])
    lock=dict(source=sha(T/S/'fixed3000.pt'),schedule=sha(T/S/'schedule.npy'),fixed=fixed,active=active,
              candidates=rows,rule='Mean uncovered opacity plus visible opacity weighted by 1/(1+training support), mass >=0.1 pixel. Max sum over three endpoint-disjoint pairs.',
              training_mask='Identical frozen Round 1 union for both arms',seed=42)
    if (B/'plan.json').exists():assert read(B/'plan.json')==lock
    else:write(B/'plan.json',lock)
    print('PLAN',fixed,active,[(x['index'],round(x['score'],5)) for x in rows],flush=True)
    from PIL import ImageDraw
    draw=ImageDraw.Draw(panel)
    for i,row in enumerate(rows):
        x,y=256*(i%5),512*(i//5)
        draw.rectangle((x,y,x+255,y+19),fill='black')
        draw.text((x+4,y+2),f"{i}  {row['score']:.4f}  "+('Fixed ' if i in fixed else '')+('Active' if i in active else ''),fill='white')
    panel.save(B/'candidates.png')
    with torch.no_grad():
        for i in sorted(set(fixed+active)):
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
    write(B/'prepared.json',dict(plan_sha=sha(B/'plan.json')))

def rgb(t):
    return Image.fromarray((t.permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype('uint8'))

if __name__=='__main__':plan()
