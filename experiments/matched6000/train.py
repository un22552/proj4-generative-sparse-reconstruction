"""Matched CEF scene refinement. Only the auxiliary RGB targets differ between arms."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import lpips

from common import (FIELDS, OUT, archive, frame_hash, original_segment, physical_gpu,
                    png_array, prepare, read, sha, write)
from n038_pose_eval_v2 import load_renderer
from utils.loss_utils import ssim


def setup_gpu():
    physical_gpu()
    assert torch.cuda.device_count()==1
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9,0)
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(42)
    np.random.seed(42)


def create_model(scene):
    p=read(archive(scene)/'protocol.json')
    src=p['source']['model']
    assert sha(src['path'])==src['sha256']
    renderer=load_renderer(dict(model=src['path'], degree=p.get('max_sh',3),camera_unit_divisor=1.))
    renderer.model.active_sh_degree=src['active_sh']
    for field in FIELDS:
        getattr(renderer.model,field).requires_grad_(True)
    return renderer


def model_hash(m):
    return {f:frame_hash(getattr(m,f).detach().cpu().numpy()) for f in FIELDS}


def restore(model, state):
    with torch.no_grad():
        for field in FIELDS:
            getattr(model,field).copy_(state['parameters'][field])
    assert model.active_sh_degree==state['active_sh']


def checkpoint_path(folder, label):
    return folder/(label+'.pt')


def load_state(folder, label):
    file=checkpoint_path(folder,label)
    meta=read(folder/(label+'.json'))
    assert sha(file)==meta['sha256']
    state=torch.load(file,map_location='cpu',weights_only=True)
    assert state['step']==meta['step']
    assert state['protocol']==sha(folder/'protocol.json')
    return state


def photo(a,b):
    return .8*(a-b).abs().mean()+.2*(1-ssim(a,b))


def aux_loss(a,b,net):
    size=(a.shape[-2]//2,a.shape[-1]//2)
    small=lambda x:F.interpolate(x[None],size=size,mode='area')
    return .25*F.l1_loss(small(a),small(b))+.05*net(a[None]*2-1,b[None]*2-1).mean()


class Inputs:
    def __init__(self,scene,kind,renderer):
        run=archive(scene)
        cfg=read(run/'protocol.json')
        src=cfg['source']
        with np.load(cfg['source_data']) as data:
            self.poses=data['train_poses']
            self.ks=data['train_K']
            self.sizes=data['train_sizes']
        self.width,self.height=map(int,self.sizes[0])
        self.images=[]
        for n in src['names']:
            p=Path(src['train_rgb'])/n
            assert sha(p)==src['train_hash'][n]
            self.images.append(torch.from_numpy(png_array(p)).cuda().permute(2,0,1).float().div_(255))
        self.traj=[]; self.targets=[]; masks=[]; self.target_hashes={}
        for seg in cfg['segments']:
            sid=seg['id']
            d=original_segment(scene,sid)
            z=run/'segments'/sid
            with np.load(z/'trajectory.npz') as t:
                poses,ks=t['poses'],t['K']
            self.traj.append((poses,ks))
            masks.append(np.load(run/'active'/(sid+'.npz'))['active'])
            if kind=='raw':
                a=np.stack([png_array(d/'native'/f'{i:03d}.png') for i in range(49)])
            elif kind=='refresh' and sid=='middle':
                rr=OUT/scene/'round2'
                proof=read(rr/'refresh.json')
                assert sha(rr/'targets.npy')==proof['targets_sha']
                assert proof['parent_sha']==read(OUT/scene/'fixed3000.json')['sha256']
                a=np.load(rr/'targets.npy',allow_pickle=False)
            else:
                with np.load(z/'targets.npz') as targets:
                    a=targets['tiled']
            assert a.shape==(49,self.height,self.width,3) and a.dtype==np.uint8
            self.targets.append(torch.from_numpy(a).cuda().permute(0,3,1,2))
            self.target_hashes[sid]=frame_hash(a)
            # Check the archived native midpoint really is a render of this CEF.
            with torch.no_grad():
                ref=torch.from_numpy(png_array(d/'native'/'024.png')).cuda().permute(2,0,1).float()/255
                raw=renderer.render(poses[24],ks[24],self.width,self.height)
                assert (raw-ref).abs().mean().item()<.003
        self.active=torch.from_numpy(np.any(masks,axis=0)).cuda()
        assert self.active.shape==(len(renderer.model.get_xyz),)
        with torch.no_grad():
            self.anchors=torch.stack([photo(self.real(renderer,i),im) for i,im in enumerate(self.images)])

    def real(self,renderer,i):
        w,h=map(int,self.sizes[i])
        return renderer.render(self.poses[i],self.ks[i],w,h)

    def auxiliary(self,renderer,s,j):
        poses,ks=self.traj[s]
        pred=renderer.render(poses[j],ks[j],self.width,self.height)
        target=self.targets[s][j].float()/255
        return pred,target


def train(scene, branch, end):
    folder=OUT/scene
    protocol=prepare(scene)
    setup_gpu()
    design=read(OUT/'design.json')
    cut=design['round1']
    assert end in (cut,design['total'])
    assert branch in (('raw','fixed') if end==cut else ('raw','fixed','refresh'))
    label=branch+str(end)
    if (folder/(label+'.json')).is_file():
        load_state(folder,label)
        return
    cfg=read(archive(scene)/'protocol.json')
    schedule=np.load(folder/'schedule.npy')
    renderer=create_model(scene); m=renderer.model
    source_hashes=model_hash(m)
    opt=torch.optim.Adam([dict(params=[getattr(m,f)],lr=cfg['learning_rates'][n],name=n)
                          for f,n in FIELDS.items()],lr=0,eps=1e-15)
    data=Inputs(scene,branch,renderer)
    outside=~data.active
    def outside_hash():
        return {f:frame_hash(getattr(m,f).detach()[outside].cpu().numpy()) for f in FIELDS}
    original_outside=outside_hash()
    net=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    partial=folder/(label+'_resume.pt')
    start=0 if end==cut else cut
    parent=None
    if start:
        parent_label=('fixed' if branch=='refresh' else branch)+str(cut)
        parent=read(folder/(parent_label+'.json'))['sha256']
        state=load_state(folder,parent_label)
        restore(m,state)
        opt.load_state_dict(state['adam'])
        assert state['step']==start
        del state
    fork_hashes=model_hash(m)
    def clocks():
        return [int(v['step'].item()) for v in opt.state.values()]
    assert (not clocks()) if start==0 else set(clocks())=={start}
    seconds_before=0.
    if partial.is_file():
        saved=torch.load(partial,map_location='cpu',weights_only=True)
        assert saved['parent']==parent and saved['protocol']==sha(folder/'protocol.json')
        assert saved['label']==label and start<=saved['step']<=end
        restore(m,saved);opt.load_state_dict(saved['adam'])
        start=saved['step'];seconds_before=saved['seconds'];del saved
    torch.cuda.synchronize()
    start_time=time.monotonic()
    def elapsed():
        return seconds_before+time.monotonic()-start_time
    def persist(path,step,with_adam):
        snap=dict(label=label,step=step,parent=parent,protocol=sha(folder/'protocol.json'),
                  active_sh=m.active_sh_degree,parameters={f:getattr(m,f).detach().cpu() for f in FIELDS},
                  seconds=elapsed())
        if with_adam: snap['adam']=opt.state_dict()
        temp=path.with_suffix('.partial')
        torch.save(snap,temp);temp.replace(path)
    last_loss=0.
    for step in range(start+1,end+1):
        i,s,j=map(int,schedule[step-1])
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g['lr']=cfg['learning_rates'][g['name']]*min(1.,step/20)
        real=photo(data.real(renderer,i),data.images[i])
        pred,tgt=data.auxiliary(renderer,s,j)
        aux=aux_loss(pred,tgt,net)
        loss=real+torch.relu(real-data.anchors[i])+cfg['constant_weight']*aux
        loss.backward()
        with torch.no_grad():
            for f in FIELDS:
                grad=getattr(m,f).grad
                assert grad is not None
                grad[outside]=0
        opt.step()
        if step%100==0 or step==start+1:
            last_loss=float(loss.detach())
            assert np.isfinite(last_loss) and set(clocks())=={step}
            write(folder/(label+'_progress.json'),dict(label=label,step=step,seconds=elapsed(),loss=last_loss,
                  peak_MiB=round(torch.cuda.max_memory_allocated()/2**20)))
            if step%500==0: print(scene,label,step,round(elapsed(),1),round(last_loss,6),flush=True)
        if step%1000==0 and step<end:
            persist(partial,step,True)
    torch.cuda.synchronize()
    elapsed_total=elapsed()
    assert outside_hash()==original_outside
    assert len(clocks())==len(FIELDS) and set(clocks())=={end}
    final=checkpoint_path(folder,label)
    persist(final,end,end==cut)
    write(folder/(label+'.json'),dict(step=end,sha256=sha(final),parent_sha=parent,
          raw_source=protocol['source_sha'],initial_hashes=source_hashes,fork_hashes=fork_hashes,
          parameter_hashes=model_hash(m),adam_steps=clocks(),sample_schedule=protocol['schedule_sha'],
          schedule_slice=frame_hash(schedule[(0 if end==cut else cut):end]),
          target_hashes=data.target_hashes,active=int(data.active.sum()),outside_unchanged=True,
          wall_training_seconds=elapsed_total,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20)))
    if partial.is_file():partial.unlink()
    print('finished',scene,label,round(elapsed_total,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene');p.add_argument('branch');p.add_argument('step',type=int)
    args=p.parse_args()
    train(args.scene,args.branch,args.step)
