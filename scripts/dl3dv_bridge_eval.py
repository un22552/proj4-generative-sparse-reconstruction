"""Compare long vs bridged targets on unchanged, evaluation-only reference masks."""
from dl3dv_middle_bottleneck import (cv2,np,torch,Image,train,png_array,SUITE,OUT as PRIOR,
                                    regions,ref_pair,arr,rgb,mae,measure,pool,uv)
from dl3dv_bridge import R,S,T,A,D,MID,TRAJ,read,write,sha
from dl3dv_frame_filter import errors
from pathlib import Path

@torch.no_grad()
def main():
    plan=read(D/'plan.json')
    done=read(D/'complete.json')
    assert done['plan_sha']==sha(D/'plan.json') and done['target_sha']==sha(D/'targets.npz')
    assert plan['source']==sha(MID/'targets.npz')
    original=read(PRIOR/'summary.json')['provenance']
    assert original['trajectory_sha']==sha(TRAJ) and original['arms']['off']['target_sha']==plan['source']
    old=read(PRIOR/'frames.json')['pseudo']
    before=np.load(MID/'targets.npz')['tiled']
    after=np.load(D/'targets.npz')['tiled']
    assert np.array_equal(before[[0,24,48]],after[[0,24,48]])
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

    assert original['camera_sha']==sha(cam)
    assert original['model']==cfg['source']['model']['sha256']
    temporal=[errors(a) for a in [before,after]]
    ends=[pseudo[0],pseudo[-1]]
    rows=[]
    show=[12,16,17,18,23,24,25,32]
    panel=Image.new('RGB',(256*5,256*len(show)))
    for v in pseudo[1:-1]:
        j=v['id']
        masks=regions(v,ends)
        masks['lower_left']=(uv[:,:,0]<128)&(uv[:,:,1]>=128)&masks['valid']
        masks['lower_left_hard']=masks['lower_left']&masks['hard']
        ids,refs,reliable,geom=ref_pair(v,queries,j)
        prev=old[j-1]
        assert prev['frame']==j and prev['refs']==ids
        def err(x):
            return (mae(x,refs[0])+mae(x,refs[1]))*.5
        base=v['native']
        x=before[j].astype('f')/255
        y=after[j].astype('f')/255
        fields=dict(cef=err(base),long=err(x),bridge=err(y),change=mae(x,y))
        row=dict(frame=j,refs=ids,temporal_long=temporal[0][j-1],temporal_bridge=temporal[1][j-1],regions={})
        for key,mask in masks.items():
            item=dict(total=int(mask.sum()))
            for lab,gate in [('reliable',reliable),('depth_only',geom)]:
                item[lab]=measure(mask&gate,fields)
                if key in prev['regions']:
                    r=prev['regions'][key][lab]
                    assert item[lab]['n']==r['n'],(j,key,lab,'coverage')
                    if r['n']:
                        assert abs(item[lab]['long']-r['off_gen'])<1e-7
                        assert abs(item[lab]['cef']-r['cef'])<1e-7
            row['regions'][key]=item
        if j in show:
            ref=np.where(reliable[:,:,None],(refs[0]+refs[1])*.5,.15)
            overlay=base.copy()
            overlay[masks['hard']]=.5*base[masks['hard']]+[.5,0,0]
            good=masks['hard']&reliable
            overlay[good]=.5*base[good]+[0,.5,0]
            for col,img in enumerate([base,x,y,ref,overlay]):
                panel.paste(rgb(img),(col*256,show.index(j)*256))
        rows.append(row)
    assert len(rows)==47 and train.model_hash(renderer.model)==read(T/S/'fixed6000.json')['initial_hashes']
    panel.save(D/'comparison.png')
    panel.crop((0,512,1024,768)).save(D/'frame17.png')
    panel.crop((0,256,1024,1024)).save(D/'frames16_18.png')
    summary={}
    for label,indices in dict(all=range(1,48),new_only=[i for i in range(1,48) if i!=24],
                              frame17=[17],around17=[16,17,18],join=[23,24,25],
                              first=range(1,24),second=range(25,48)).items():
        part=[rows[j-1] for j in indices]
        stats={t:float(np.mean([r[t] for r in part])) for t in ['temporal_long','temporal_bridge']}
        for key in masks:
            vals=[r['regions'][key] for r in part]
            stats[key]={'total':sum(v['total'] for v in vals)}
            for lab in ['reliable','depth_only']:
                a=[v[lab] for v in vals if v[lab]['n']]
                q=pool(a)
                if q['n']:
                    q.update(delta_pct=100*(q['bridge']/q['long']-1),
                             wins=sum(z['bridge']<z['long'] for z in a),available=len(a))
                stats[key][lab]=q
        summary[label]=stats
        print(label,'time',stats['temporal_long'],stats['temporal_bridge'],'hard',stats['hard']['reliable'],'occ',stats['occluded']['reliable'],flush=True)
    write(D/'frames.json',rows)
    write(D/'evaluation.json',dict(summary=summary,original=original,plan_sha=sha(D/'plan.json'),
                                   evaluation_sha=sha(Path(__file__)),frozen=True,panel_order=show))
if __name__=='__main__':
    main()
