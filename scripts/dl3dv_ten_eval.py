"""Paired evaluation at frozen after100 poses for N068 reconstruction and HF."""
from dl3dv_ten_fit import *
from utils.loss_utils import ssim

@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    train.setup_gpu()
    renderer=model()
    cam=R/'recovery'/S/'eval_cameras.npz'
    cameras=np.load(cam)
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

    ends=[]
    for i in range(10):
        tr=np.load(B/'pool'/str(i)/'trajectory.npz')
        ends.append([view(tr['poses'][j],tr['K'][j],j) for j in [0,48]])
    net=train.lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    models={}
    for tag in arms:
        d=B/tag;info=read(d/'finished.json')
        assert info['sha']==sha(d/'selected.pt') and info['targets']==sha(B/'targets_locked.json')
        for key in (['selected'] if info['selected']==5000 else ['selected','final']):
            m=model()
            state=torch.load(d/(key+'.pt'),map_location='cpu',weights_only=True)
            train.restore(m.model,state)
            models[tag+'_'+key]=m
        if info['selected']==5000:models[tag+'_final']=models[tag+'_selected']
    test=read(OLD/'split_lock.json')['test']
    assert sorted(cameras['names'][cameras['is_test']].tolist())==sorted(test) and len(test)==290
    rows=[]
    for i in np.flatnonzero(cameras['is_test']):
        name=str(cameras['names'][i]);idx=(int(name[6:-4])-1)//30
        pose=cameras['fixed_after100_c2w'][i];k=cameras['K'][i]
        f=Path(meta['rgb'])/name
        assert sha(f)==meta['rgb_hash'][name]
        gt=torch.from_numpy(png_array(f)).cuda().permute(2,0,1).float()/255
        fields={};row=dict(name=name,interval=idx)
        for tag,m in models.items():
            y=m.render(pose,k,256,256)
            mse=(y-gt).square()
            row[tag]=dict(psnr=float(-10*torch.log10(mse.mean())),ssim=float(ssim(y,gt)),lpips=float(net(y[None]*2-1,gt[None]*2-1)))
            fields[tag]=arr((y-gt).abs()).mean(2)
            fields[tag+'_mse']=arr(mse).mean(2)
        if idx<10:
            roi=regions(view(pose,k,i),ends[idx])
            row['roi']={z:measure(roi[z],fields) for z in ['occluded','edge','hard','near']}
        rows.append(row)
    results={}
    for name,indices in [('full',range(11)),('covered',range(10)),('middle',[5]),('old',[1,5,8]),('new',[0,2,3,4,6,7,9])]:
        q=[v for v in rows if v['interval'] in indices]
        out=dict(n=len(q))
        for tag in models:
            out[tag]={z:float(np.mean([row[tag][z] for row in q])) for z in ['psnr','ssim','lpips']}
        if name!='full':
            out['roi']={}
            for z in ['occluded','edge','hard','near']:
                v=pool([row['roi'][z] for row in q])
                for tag in models:v[tag+'_psnr']=float(-10*np.log10(v[tag+'_mse']))
                out['roi'][z]=v
        results[name]=out
    assert results['covered']['n']==285 and results['middle']['n']==29
    write(B/'per_view.json',rows)
    write(B/'summary.json',results)
    print(results['full'])
if __name__=='__main__':main()
