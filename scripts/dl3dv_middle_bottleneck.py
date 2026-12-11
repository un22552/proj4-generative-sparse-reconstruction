"""Frozen, evaluation-only diagnosis. No GT is written into training directories."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from dl3dv_active_plan import A,R,S,T,read,write,sha
import train
from common import png_array,SUITE

OUT=R/'results/dl3dv_middle_bottleneck'
QC=R/'results/dl3dv_input_qc_seed42/off'
ARMS={'off':T,'qc':QC}
uv=np.indices((256,256))[::-1].transpose(1,2,0).astype('f')
inside=np.all((uv>=4)&(uv<252),axis=2)


def arr(x):
    return x.detach().permute(1,2,0).cpu().numpy()


def rgb(a):
    return Image.fromarray(np.rint(a.clip(0,1)*255).astype('uint8'))


def sample(a,xy):
    return cv2.remap(a,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def project(src,dst):
    k=src['k']
    z=src['z']
    xyz=np.dstack([(uv[:,:,i]+.5-k[i,2])*z/k[i,i] for i in range(2)]+[z])
    t=(np.linalg.inv(dst['pose'])@src['pose']).astype('f')
    xyz=xyz@t[:3,:3].T+t[:3,3]
    depth=xyz[:,:,2]
    v=xyz@dst['k'].astype('f').T
    xy=v[:,:,:2]/np.maximum(depth[:,:,None],1e-6)-.5
    valid=(depth>0)&np.all((xy>=1)&(xy<254),axis=2)
    return xy,depth,valid


def regions(v,endpoints):
    z=v['z']
    ok=(v['alpha']>.85)&inside&(z>0)
    near=ok&(z<=np.quantile(z[ok],.30))
    kernel=np.ones((9,9),np.uint8)
    hi=cv2.dilate(np.where(ok,z,0),kernel)
    lo=cv2.erode(np.where(ok,z,1e5),kernel)
    edge=near&(hi>1.20*lo)
    occ=np.zeros_like(ok)
    for other in endpoints:
        xy,d,valid=project(v,other)
        occ |= valid&(sample(other['alpha'],xy)>.85)&(d>1.1*sample(other['z'],xy))
    return dict(near=near,edge=edge,occluded=near&occ,hard=edge|(near&occ),
                far=ok&~near,valid=ok)


def mae(a,b):
    return np.abs(a-b).mean(2)


def hp(x):
    return x-cv2.GaussianBlur(x,(0,0),1.5)


def measure(mask,fields):
    n=int(mask.sum())
    return dict(n=n,**{k:float(f[mask].mean(dtype=np.float64)) for k,f in fields.items() if n})


def pool(records):
    total=sum(r['n'] for r in records)
    keys=set().union(*(r.keys() for r in records))-{'n'}
    return dict(n=total,**{k:sum(r.get(k,0)*r['n'] for r in records)/total for k in keys}) if total else dict(n=0)


def ref_pair(v,queries,idx):
    # Use only camera geometry to pick the nearest two distinct query views.
    # Comparison to the two references is on the same rays for all arms.
    def distance(q):
        t=np.linalg.inv(q['pose'])@v['pose']
        return np.linalg.norm(t[:3,3])/np.median(v['z'][inside])+np.linalg.norm(t[:3,:3]-np.eye(3))/np.sqrt(2)
    ordered=sorted(queries,key=distance)
    a=ordered[0]
    b=next(q for q in ordered if abs(q['id']-a['id'])>=2)
    refs=[];coords=[];good=inside.copy()
    for q in (a,b):
        xy,d,valid=project(v,q)
        good &= valid & (sample(q['alpha'],xy)>.85) & (np.abs(sample(q['z'],xy)-d)<.05*d)
        coords.append(xy)
        refs.append(sample(q['gt'],xy))
    # Independent two-way flow on real RGB checks the geometry-induced correspondence.
    def flow(x,y):
        return cv2.calcOpticalFlowFarneback(x['gray'],y['gray'],None,.5,4,17,4,5,1.2,0)
    x,y=coords
    fwd=np.linalg.norm(x+sample(flow(a,b),x)-y,axis=2)
    bwd=np.linalg.norm(y+sample(flow(b,a),y)-x,axis=2)
    reliable=good&(mae(*refs)<.05)&(np.maximum(fwd,bwd)<1.0)
    return [a['id'],b['id']],refs,reliable,good


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    train.setup_gpu()
    renderer=train.create_model(S)
    cfg=read(A/'protocol.json')
    assert train.model_hash(renderer.model)==read(T/S/'fixed6000.json')['initial_hashes']
    traj=A/'segments/middle/trajectory.npz'
    with np.load(traj) as z:
        poses,ks=z['poses'],z['K']
    cam=R/'recovery'/S/'eval_cameras.npz'
    with np.load(cam) as z:
        cameras=dict(z)
    assert not cameras['distortion'].any()
    meta=read(SUITE/'protocol.json')['scenes'][S]
    fn=renderer.render_fn
    colors=torch.ones_like(renderer.model.get_xyz)
    def view(p,k,i):
        native=arr(renderer.render(p,k,256,256))
        store={}
        def override(*a,**kw):
            out=fn(*a,**kw,override_color=colors)
            store['inv']=out['depth'][0].cpu().numpy()
            return out
        renderer.render_fn=override
        try:
            alpha=arr(renderer.render(p,k,256,256))[:,:,0].copy()
        finally:
            renderer.render_fn=fn
        z=alpha/np.maximum(store['inv'],1e-8)
        assert np.isfinite(z).all() and (alpha>.85).mean()>.2
        return dict(id=i,pose=p,k=k,native=native,alpha=alpha,z=z)
    pseudo=[view(p,k,i) for i,(p,k) in enumerate(zip(poses,ks))]
    for v in pseudo:
        raw=png_array(A/'segments/middle/native'/('%03d.png'%v['id']))
        assert abs(v['native']-raw/255).mean()<.0011
    queries=[]
    for i,n in enumerate(cameras['names']):
        j=int(n[6:-4])
        if not (151<j<181 and cameras['is_test'][i]):
            continue
        q=view(cameras['fixed_after100_c2w'][i],cameras['K'][i],j)
        f=Path(meta['rgb'])/n
        assert sha(f)==meta['rgb_hash'][n]
        gt=png_array(f)
        q.update(gt=gt.astype('f')/255,gray=cv2.cvtColor(gt,cv2.COLOR_RGB2GRAY))
        queries.append(q)
    assert len(queries)==29 and len(pseudo)==49
    provenance=dict(model=cfg['source']['model']['sha256'],camera_sha=sha(cam),trajectory_sha=sha(traj),script=sha(Path(__file__)),arms={})
    for tag,d in ARMS.items():
        target=d/'segments/middle/targets.npz'
        assert sha(target)==read(d/'target_lock.json')['middle']
        gen=np.load(target)['tiled']
        assert gen.shape==(49,256,256,3)
        m=read(d/S/'fixed6000.json')
        assert train.frame_hash(gen)==m['target_hashes']['middle']
        train.restore(renderer.model,train.load_state(d/S,'fixed6000'))
        assert train.model_hash(renderer.model)==m['parameter_hashes']
        provenance['arms'][tag]=dict(target_sha=sha(target),checkpoint=m['sha256'],schedule=m['sample_schedule'])
        for v in pseudo[1:-1]:
            v['gen_'+tag]=gen[v['id']].astype('f')/255
        for v in pseudo[1:-1]+queries:
            v[tag]=arr(renderer.render(v['pose'],v['k'],256,256))
        assert train.model_hash(renderer.model)==m['parameter_hashes']
    assert len(set(x['schedule'] for x in provenance['arms'].values()))==1
    print('Loaded and verified frozen renders',flush=True)
    ends=[pseudo[0],pseudo[-1]]
    rows=[];real=[]
    panel=Image.new('RGB',(256*5,256*3))
    for v in pseudo[1:-1]:
        j=v['id']
        masks=regions(v,ends)
        ids,refs,reliable,geom=ref_pair(v,queries,j)
        base=v['native']
        ref=(refs[0]+refs[1])*.5
        def reference_loss(x):
            return (mae(x,refs[0])+mae(x,refs[1]))*.5
        fields={'cef':reference_loss(base),'pair_gap':mae(*refs)}
        fit={}
        for tag in ARMS:
            g=v['gen_'+tag]
            y=v[tag]
            fields[tag+'_gen']=reference_loss(g)
            fields[tag+'_final']=reference_loss(y)
            fields[tag+'_gen_win']=(fields[tag+'_gen']<fields['cef']).astype('f')
            fit[tag+'_start']=mae(base,g)
            fit[tag+'_end']=mae(y,g)
            fit[tag+'_hp_start']=mae(hp(base),hp(g))
            fit[tag+'_hp_end']=mae(hp(y),hp(g))
        row=dict(frame=j,refs=ids,regions={})
        for key,mask in masks.items():
            row['regions'][key]=dict(fit=measure(mask,fit),reliable=measure(mask&reliable,{**fields,**fit}),
                                     depth_only=measure(mask&geom,fields))
        rows.append(row)
        if j in [12,17,24]:
            overlay=base.copy()
            overlay[masks['hard']]=.5*overlay[masks['hard']]+[.5,0,0]
            overlay[masks['hard']&reliable]=.5*base[masks['hard']&reliable]+[0,.5,0]
            for col,x in enumerate([base,v['gen_off'],v['off'],np.where(reliable[:,:,None],ref,.15),overlay]):
                panel.paste(rgb(x),(col*256,[12,17,24].index(j)*256))
    panel.save(OUT/'panel.png')
    for q in queries:
        masks=regions(q,ends)
        fields={tag:mae(q[tag],q['gt']) for tag in ['native','off','qc']}
        real.append(dict(frame=q['id'],regions={k:measure(mask,fields) for k,mask in masks.items()}))
    summary={}
    for k in masks:
        val={field:pool([r['regions'][k][field] for r in rows]) for field in ['fit','reliable','depth_only']}
        val['real_gt']=pool([r['regions'][k] for r in real])
        summary[k]=val
    write(OUT/'frames.json',dict(pseudo=rows,real=real))
    write(OUT/'summary.json',dict(provenance=provenance,regions=summary))
    print('hard',summary['hard'],flush=True)

if __name__=='__main__':
    main()
