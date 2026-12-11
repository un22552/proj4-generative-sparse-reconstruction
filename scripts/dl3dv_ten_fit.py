"""N068 ten terms per Adam step. Original camera, schedule, hinge and validation."""
from dl3dv_ten_restore import B,OLD,A,R,S,T,read,write,sha,call,run as restore
from dl3dv_middle_bottleneck import train,torch,np,Path,SUITE,png_array,regions,arr,mae,pool,measure,cv2
import sys,time
from torchvision.transforms.functional import gaussian_blur
from utils.loss_utils import ssim
RUN=Path(__file__).resolve()
FIELDS=train.FIELDS
arms={'control':0.,'hf025':.25}

def model():
    torch.manual_seed(42)
    r=train.create_model(S)
    assert train.model_hash(r.model)==read(T/S/'fixed6000.json')['initial_hashes']
    return r

def train_arm(tag):
    train.setup_gpu()
    torch.backends.cudnn.benchmark=False
    p=read(OLD/'protocol.json')
    src=p['source']
    assert sha(OLD/'protocol.json')==read(OLD/'training_lock.json')['protocol_sha']
    assert sha(B/'masks.npz')==read(B/'masks.json')['sha']
    assert p['learning_rates']==read(A/'protocol.json')['learning_rates']
    lock=read(B/'targets_locked.json')
    p['constant_weight']*=8
    masks=np.load(B/'masks.npz')
    active=torch.from_numpy(masks['active']).cuda()
    hard=torch.from_numpy(masks['hard']).cuda()
    assert int(active.sum())==124742
    trajs=[];targets=[]
    for i,seg in enumerate(p['segments']):
        f=B/'pool'/str(i)
        q=lock[seg['id']]
        assert sha(f/'targets.npz')==q['actual'] and sha(f/'trajectory.npz')==q['trajectory']
        trajs.append(dict(np.load(f/'trajectory.npz')))
        targets.append(torch.from_numpy(np.load(f/'targets.npz')['tiled']).cuda().permute(0,3,1,2).float()/255)
    net=train.lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    r=model();m=r.model
    train.OUT=T
    data=train.Inputs(S,'fixed',r)
    assert len(data.images)==11 and len(trajs)==10
    folder=B/tag
    folder.mkdir(exist_ok=True)
    anchor=data.anchors
    start={k:getattr(m,k).detach().clone() for k in FIELDS}
    opt=torch.optim.Adam([dict(params=[getattr(m,k)],name=v,lr=p['learning_rates'][v]) for k,v in FIELDS.items()],lr=0,eps=1e-15)
    cams=np.load(R/'recovery'/S/'eval_cameras.npz')
    meta=read(SUITE/'protocol.json')['scenes'][S]
    val=[]
    for n in p['validation']:
        idx=cams['names'].tolist().index(n)
        assert not cams['is_test'][idx]
        f=Path(meta['rgb'])/n
        assert sha(f)==meta['rgb_hash'][n]
        val.append((cams['fixed_after100_c2w'][idx],cams['K'][idx],torch.from_numpy(png_array(f)).cuda().permute(2,0,1).float()/255))
    def guarded_step(m,opt,active,start):
     with torch.no_grad():
      for k in FIELDS:
       t=getattr(m,k);assert t.grad is not None and torch.isfinite(t.grad).all();t.grad[~active]=0
       for v in opt.state.get(t,{}).values():
        if torch.is_tensor(v) and v.shape==t.shape:v[~active]=0
     opt.step()
     with torch.no_grad():
      for k in FIELDS:
       t=getattr(m,k);assert torch.equal(t[~active],start[k][~active]),k
       for v in opt.state.get(t,{}).values():
        if torch.is_tensor(v) and v.shape==t.shape:assert bool((v[~active]==0).all())
     assert len(m.get_xyz)==src['model']['points'] and m.active_sh_degree==p['active_sh']
    curve=[]
    best=float('inf')
    for step in range(5001):
        if step:
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:g['lr']=p['learning_rates'][g['name']]*min(step/20,1.)
            for s,z in enumerate(trajs):
                i=p['schedule_real'][s][step-1];j=p['schedule_pseudo'][s][step-1]
                real=train.photo(data.real(r,i),data.images[i])
                x=r.render(z['poses'][j],z['K'][j],256,256)
                y=targets[s][j]
                aux=train.aux_loss(x,y,net)
                if arms[tag]:
                    diff=x-y
                    high=diff-gaussian_blur(diff,[13,13],[1.5,1.5])
                    mask=hard[s,j]
                    aux=aux+arms[tag]*(high.abs()*mask).sum()/(3*mask.sum())
                loss=real+torch.relu(real-anchor[i])+p['constant_weight']*aux
                assert torch.isfinite(loss)
                loss.backward()
            guarded_step(m,opt,active,start)
        if step in p['checkpoints']:
            with torch.no_grad():
                score=float(np.mean([float(train.photo(r.render(pose,k,256,256),im)) for pose,k,im in val]))
            curve.append(dict(step=step,photo=score))
            if score<best or step==5000:
                state=dict(step=step,parameters={k:getattr(m,k).detach().cpu() for k in FIELDS},active_sh=m.active_sh_degree)
                if score<best:
                    best=score;selected=step
                    torch.save(state,folder/'selected.pt')
                if step==5000:torch.save(state,folder/'final.pt')
            print(tag,step,score,selected,flush=True)
            write(folder/'curve.json',curve)
    assert all(float(q['step'])==5000 for q in opt.state.values())
    write(folder/'finished.json',dict(selected=selected,steps=5000,exposures=50000,sha=sha(folder/'selected.pt'),final=sha(folder/'final.pt'),weight=arms[tag],script=sha(RUN),targets=sha(B/'targets_locked.json'),mask=sha(B/'masks.npz')))

def main():
    restore()
    call('n012',[RUN.with_name('dl3dv_ten_masks.py')],B,'masks',B/'masks.json')
    for tag in arms:
        call('n012',[RUN,tag],B,tag,B/tag/'finished.json')
    call('n012',[RUN.with_name('dl3dv_ten_eval.py')],B,'eval',B/'summary.json')
    print('DONE',flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:train_arm(sys.argv[1])
