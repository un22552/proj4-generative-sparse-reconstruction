"""Replay the paper schedule on the three CEF-selected intervals."""
import shutil
import sys
from pathlib import Path
import numpy as np
import torch
from dl3dv_active_plan import R,A,T,S,IDS,read,write,sha
import dl3dv_ten_masks as masks
from dl3dv_ten_masks import _C, projection
from dl3dv_ten_restore import OLD,B as REC
from dl3dv_middle_bottleneck import train
D=R/'results/dl3dv_near_active_fit_seed42'
POOL=REC/'completed_pair'
CHOICES=[4,7,9]

@torch.no_grad()
def build_active():
    train.setup_gpu()
    masks.B=D
    compute=masks.kernel()
    p=read(OLD/'protocol.json')
    src=p['source']
    renderer=train.create_model(S)
    assert train.model_hash(renderer.model)==read(T/S/'fixed6000.json')['initial_hashes']
    r=renderer;m=r.model
    xyz=m.get_xyz.detach();sc=m.get_scaling.detach();op=m.get_opacity.detach();rot=m.get_rotation.detach();features=m.get_features.detach()
    N=len(xyz);empty=torch.empty(0,device='cuda');bg=torch.zeros(3,device='cuda');assert N==src['model']['points']
    def raw(pose,K,W,H,colors=empty,sh=features):
     view=torch.as_tensor(np.linalg.inv(pose),device='cuda',dtype=torch.float32).T.contiguous();proj=projection(K,W,H,torch)
     return _C.rasterize_gaussians(bg,xyz,colors,op,sc,rot,1.,empty,view,view@proj,
      W/(2*float(K[0,0])),H/(2*float(K[1,1])),H,W,sh,p['active_sh'] if sh.numel() else 0,
      torch.as_tensor(pose[:3,3],device='cuda',dtype=torch.float32),False,False,False)
    def fields(out,W,H):
     rendered,color,radii,geom,binning,img,invdepth=out
     def parser(buf):
      off=0
      def take(count,dtype,size,shape=None):
       nonlocal off
       off=(off+127)//128*128;v=buf[off:off+count*size].view(dtype);off+=count*size
       return v.reshape(shape) if shape else v
      return take
     g=parser(geom);z=g(N,torch.float32,4);g(3*N,torch.uint8,1);g(N,torch.int32,4)
     xy=g(2*N,torch.float32,4,(N,2));g(6*N,torch.float32,4);con=g(4*N,torch.float32,4,(N,4));rgb=g(3*N,torch.float32,4,(N,3))
     ids=parser(binning)(rendered,torch.int32,4)
     im=parser(img);T=im(W*H,torch.float32,4);im(W*H,torch.int32,4);ranges=im(2*W*H,torch.int32,4,(W*H,2))
     peak,inner,med,alpha,recon=compute(xy,con,rgb,z,ids,ranges,T,W,H)
     diff=float((recon-color).abs().max());adiff=float((alpha-(1-T.reshape(H,W))).abs().max())
     assert diff<3e-5 and adiff<3e-5,(diff,adiff)
     return peak

    counts=read(OLD/'active_union.json')['counts']
    flags=[]
    for index in CHOICES:
        segment=p['segments'][index]['id']
        tr=np.load(POOL/'pool'/str(index)/'trajectory.npz')
        active=torch.zeros(N,dtype=torch.bool,device='cuda')
        for pose,k in zip(tr['poses'][1:-1],tr['K'][1:-1]):
            active |= fields(raw(pose,k,256,256),256,256)>p['active_rule']['threshold']
        assert int(active.sum())==counts[segment]
        flags.append(active.cpu().numpy())
    np.save(D/'active.npy',np.any(flags,axis=0))

class ActiveInputs(train.Inputs):
    def __init__(self,scene,branch,renderer):
        # Use the archived real images, anchors and original midpoint checks.
        saved=train.OUT
        try:
            train.OUT=T
            super().__init__(scene,branch,renderer)
        finally:
            train.OUT=saved
        self.traj=[]
        self.targets=[]
        self.active=torch.from_numpy(np.load(D/'active.npy')).cuda()
        for slot,index in zip(IDS,CHOICES):
            root=POOL/'pool'/str(index)
            traj=np.load(root/'trajectory.npz')
            self.traj.append((traj['poses'],traj['K']))
            arr=np.load(root/'targets.npz')['tiled']
            self.targets.append(torch.from_numpy(arr).cuda().permute(0,3,1,2))
            self.target_hashes[slot]=train.frame_hash(arr)

def run(stratified=False, swap_seven=False, combined_risk=False, disjoint_only=False):
    global D, CHOICES
    ranking_path = R/'results/dl3dv_near_active_seed42/ranking.json'
    ranking = read(ranking_path)
    if disjoint_only:
        previous = read(R/'results/dl3dv_near_069_seed42/selection.json')
        assert previous['ranking_sha256'] == sha(ranking_path) and previous['choices'] == [0,6,9]
        candidates = previous['candidates']
        top = sorted(candidates, key=lambda row: (-row['combined'], row['index']))[:3]
        endpoints = {frame for row in top for frame in row['endpoints']}
        # The unconstrained top three are feasible, hence optimal under endpoint disjointness.
        assert len(endpoints) == 6
        CHOICES = sorted(row['index'] for row in top)
        selection = dict(previous, choices=CHOICES,
                         rule='Maximize sum of locked combined scores over three endpoint-disjoint intervals.')
        D = R/'results/dl3dv_near_disjoint_only_seed42'
    elif combined_risk:
        from dl3dv_score_thirds import select_intervals
        selection = select_intervals(ranking['rows'])
        selection['ranking_sha256'] = sha(ranking_path)
        CHOICES = selection['choices']
        assert CHOICES == [0,6,9]
        D = R/'results/dl3dv_near_069_seed42'
    elif swap_seven:
        previous = read(R/'results/dl3dv_near_stratified_seed42/selection.json')
        assert previous['choices'] == [1,6,9]
        D = R/'results/dl3dv_near_179_seed42'
        CHOICES = [1,7,9]
    elif stratified:
        D = R/'results/dl3dv_near_stratified_seed42'
        candidates = ranking['rows']
        assert [row['index'] for row in candidates] == list(range(10))
        groups = [[row for row in candidates if (3 * (2 * row['index'] + 1)) // 20 == third]
                  for third in range(3)]
        CHOICES = [max(group, key=lambda row: row['score'])['index'] for group in groups]
        assert CHOICES == [1,6,9]
    else:
        assert CHOICES == ranking['rankings']['score']['disjoint']
    folder=D/S
    folder.mkdir(parents=True,exist_ok=True)
    if combined_risk or disjoint_only:
        write(D/'selection.json',selection)
    if swap_seven:
        write(D/'selection.json',dict(choices=CHOICES, previous=previous['choices'],
              ranking_sha=sha(ranking_path), rule='User-specified post hoc swap of interval 6 for 7.'))
    if stratified:
        write(D/'selection.json',dict(groups=[[r['index'] for r in g] for g in groups],
              choices=CHOICES, ranking_sha=sha(ranking_path), rule='Highest occlusion-risk score per trajectory midpoint third.'))
    train.load_state(T/S,'fixed6000')
    protocol=train.prepare(S)
    assert sha(T/'train.py')==protocol['training_program_sha']
    build_active()
    hashes=read(POOL/'targets_locked.json')
    plan=read(OLD/'protocol.json')
    for index in CHOICES:
        row=hashes[plan['segments'][index]['id']]
        root=POOL/'pool'/str(index)
        assert row['actual']==row['original']==sha(root/'targets.npz')
        assert row['trajectory']==sha(root/'trajectory.npz')
    for path in [Path('design.json'),Path(S)/'schedule.npy']:
        shutil.copyfile(T/path,D/path)
    protocol=dict(protocol,choices=CHOICES,active_sha=sha(D/'active.npy'),training_wrapper=sha(Path(__file__)))
    write(folder/'protocol.json',protocol)
    train.prepare=lambda scene:protocol
    train.OUT=D
    train.Inputs=ActiveInputs
    for step in [3000,6000]:
        train.train(S,'fixed',step)
        got=read(folder/f'fixed{step}.json')
        old=read(T/S/f'fixed{step}.json')
        for k in ['initial_hashes','sample_schedule','schedule_slice','adam_steps','raw_source','outside_unchanged']:
            assert got[k]==old[k],k
        assert got['outside_unchanged']
    print('TRAIN COMPLETE',flush=True)

if __name__=='__main__':run(stratified='--stratified' in sys.argv[1:], swap_seven='--swap-seven' in sys.argv[1:], combined_risk='--combined-risk' in sys.argv[1:], disjoint_only='--disjoint-only' in sys.argv[1:])
