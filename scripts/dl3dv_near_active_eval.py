"""Paired paper after100 and pooled spatial ROI metrics on fixed CEF masks."""
from dl3dv_ten_fit import model,OLD,arr,regions,png_array,SUITE,cv2,pool,measure
from dl3dv_near_active_fit import R,T,S,D,POOL,read,write,sha,train,np,torch
from utils.loss_utils import ssim,create_window
import torch.nn.functional as F
from pathlib import Path
import sys

def ssim_map(y,gt):
    window=create_window(11,3).to(y)
    def avg(t):
        return F.conv2d(t[None],window,padding=5,groups=3)[0]
    a,b=avg(y),avg(gt)
    numerator=(2*a*b+.01**2)*(2*(avg(y*gt)-a*b)+.03**2)
    denominator=(a.square()+b.square()+.01**2)*(avg(y.square())+avg(gt.square())-a.square()-b.square()+.03**2)
    return (numerator/denominator).mean(0)

@torch.no_grad()
def main(stratified=False, swap_seven=False, combined_risk=False, disjoint_only=False):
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
        tr=np.load(POOL/'pool'/str(i)/'trajectory.npz')
        ends.append([view(tr['poses'][j],tr['K'][j],j) for j in [0,48]])

    net=train.lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    models={}
    output = R/'results/dl3dv_near_stratified_seed42' if stratified else D
    folders = [('paper',T),('active',D)]
    if stratified or swap_seven or combined_risk:
        folders.append(('stratified',R/'results/dl3dv_near_stratified_seed42'))
    if swap_seven or combined_risk:
        output = R/'results/dl3dv_near_179_seed42'
        folders.append(('swap179',output))
    if combined_risk:
        output = R/'results/dl3dv_near_069_seed42'
        folders.append(('combined069',output))
    if disjoint_only:
        output = R/'results/dl3dv_near_disjoint_only_seed42'
        folders = [('paper',T), ('combined069', R/'results/dl3dv_near_069_seed42'), ('disjoint',output)]
    for label,folder in folders:
        m=model()
        train.restore(m.model,train.load_state(folder/S,'fixed6000'))
        models[label]=m
    original={r['name']:r['fixed_after100'] for r in read(T/'fixed6000_per_view.json')}
    assert len(original)==290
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

        for label,m in models.items():
            y=m.render(pose,k,256,256)
            sq=(y-gt).square().mean(0)
            sm=ssim_map(y,gt)
            assert abs(float(sm.mean()-ssim(y,gt)))<2e-5
            net.spatial=False
            lp=float(net(y[None]*2-1,gt[None]*2-1))
            row[label]=dict(psnr=float(-10*torch.log10(sq.mean())),ssim=float(ssim(y,gt)),lpips=lp)
            net.spatial=True
            fields[label+'_mse']=sq.cpu().numpy()
            fields[label+'_ssim']=sm.cpu().numpy()
            fields[label+'_lpips']=net(y[None]*2-1,gt[None]*2-1)[0,0].cpu().numpy()
        if idx<10:
            roi=regions(view(pose,k,i),ends[idx])
            row['roi']={key:measure(roi[key],fields) for key in ['occluded','edge']}
        rows.append(row)
    results={}
    for key in ['psnr','ssim','lpips']:
        diffs=[abs(r['paper'][key]-original[r['name']][key]) for r in rows]
        print('paper replay',key,max(diffs))
        assert np.mean(diffs)<(.001 if key=='psnr' else .0001)
    for name,selected in [('full',rows),('old',[r for r in rows if r['interval'] in [1,5,8]]),('new',[r for r in rows if r['interval'] in [4,7,9]]),('other',[r for r in rows if r['interval'] not in [1,4,5,7,8,9]])]:
        results[name]={label:{key:float(np.mean([r[label][key] for r in selected])) for key in ['psnr','ssim','lpips']} for label in models}
        results[name]['n']=len(selected)
    covered=[r for r in rows if 'roi' in r]
    assert len(covered)==285
    for key in ['occluded','edge']:
        values=pool([r['roi'][key] for r in covered])
        results[key]={label:dict(psnr=float(-10*np.log10(values[label+'_mse'])),ssim=values[label+'_ssim'],lpips=values[label+'_lpips']) for label in models}
        results[key].update(frames=len(covered),pixels=values['n'])
    write(output/'per_view.json',rows)
    write(output/'summary.json',results)
    print(results,flush=True)
if __name__=='__main__':main(stratified='--stratified' in sys.argv[1:], swap_seven='--swap-seven' in sys.argv[1:], combined_risk='--combined-risk' in sys.argv[1:], disjoint_only='--disjoint-only' in sys.argv[1:])
