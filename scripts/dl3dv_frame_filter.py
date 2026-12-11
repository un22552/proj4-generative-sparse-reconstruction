"""Matched fixed-target filtering on DL3DV-2, without training on evaluation RGB."""
import inspect
import os
from pathlib import Path
import shutil
import sys
import numpy as np
import cv2

from dl3dv_active_plan import R, T, S, IDS, read, write, sha
from dl3dv_active_round2 import call

D = R/'results/dl3dv_frame_filter_seed42'
SELF = Path(__file__).resolve()
ARMS = ['quality', 'random', 'soft']


def errors(frames):
    """Flow from center to each neighbor. Ignore eight pixels around the border."""
    assert frames.shape == (49, 256, 256, 3) and frames.dtype == np.uint8
    g = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in frames])
    grid = np.indices(g.shape[1:])[::-1].transpose(1,2,0).astype('f')
    y = g.astype('f') / 255
    def diff(i,j):
        f = cv2.calcOpticalFlowFarneback(g[i],g[j],None,.5,3,15,3,5,1.2,0)
        z = cv2.remap(y[j],grid+f,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        return np.abs(y[i]-z)[8:-8,8:-8]
    return [float(np.minimum(diff(i,i-1),diff(i,i+1)).mean()) for i in range(1,48)]


def save_array(path,arr):
    if not path.exists():
        np.save(path,arr)
    np.testing.assert_array_equal(np.load(path),arr)
    return sha(path)


def lock(path,obj):
    if path.exists():
        assert read(path) == obj, path
    else:
        write(path,obj)


def prepare():
    from common import prepare as original_check
    cv2.setNumThreads(1)
    base = original_check(S)
    assert base == read(T/S/'protocol.json')
    schedule = np.load(T/S/'schedule.npy')
    assert schedule.shape == (6000,3)
    vals = []
    for sid in IDS:
        f = T/'segments'/sid/'targets.npz'
        assert sha(f) == base['actual_target_hashes'][sid]
        with np.load(f) as pack:
            vals.append(errors(pack['tiled']))
    e = np.array(vals)
    assert np.isfinite(e).all() and e.min() > 0
    bad = np.zeros(e.shape,bool)
    bad.flat[np.argsort(-e.ravel(),kind='stable')[:14]] = True
    rng = np.random.default_rng(42)
    rand = np.zeros_like(bad)
    for s in range(3):
        rand[s,rng.choice(47,int(bad[s].sum()),replace=False)] = True
    assert bad.sum() == rand.sum() == 14
    plan = dict(scene=S,seed=42,segments=IDS,frame_indices=list(range(1,48)),
                rule='global top 14 mean min bidirectional neighbor photometric errors, crop 8px. Generated endpoints for scoring only',
                soft='min(1,segment median / error), mean one per segment per 3000-step block',
                errors=vals,opencv=cv2.__version__,source=base,script=sha(SELF),arms={})
    for arm,drop in [('quality',bad),('random',rand),('soft',np.zeros_like(bad))]:
        d = D/arm
        (d/S).mkdir(exist_ok=True,parents=True)
        for name in ['segments','target_lock.json','design.json']:
            if not (d/name).exists():
                (d/name).symlink_to(T/name)
            assert (d/name).resolve() == (T/name).resolve()
        if not (d/'score_one.py').exists():
            shutil.copyfile(T/'score_one.py',d/'score_one.py')
        assert sha(d/'score_one.py') == sha(T/'score_one.py')
        sc = schedule.copy()
        weights = np.ones(len(sc))
        rng = np.random.default_rng(20261208)
        for s in range(3):
            kept = np.flatnonzero(~drop[s])+1
            for start in [0,3000]:
                idx = np.flatnonzero(sc[start:start+3000,1] == s)+start
                j = sc[idx,2]-1
                if arm == 'soft':
                    w = np.minimum(1.,np.median(e[s])/e[s,j])
                    weights[idx] = w/w.mean()
                else:
                    replace = idx[drop[s,j]]
                    # Keep every non-dropped step intact and balance total exposure.
                    count = np.bincount(j+1,minlength=48)
                    # The split at step 3000 cuts through a balanced 141-row block.
                    original_span = np.ptp(count[kept])
                    for t in replace:
                        pick = rng.choice(kept[count[kept] == count[kept].min()])
                        sc[t,2] = pick
                        count[pick] += 1
                    assert np.ptp(count[kept]) <= max(1,original_span)
                assert np.isclose(weights[idx].sum(),len(idx))
        assert np.array_equal(sc[:,:2],schedule[:,:2])
        assert not drop[sc[:,1],sc[:,2]-1].any()
        assert np.all((sc[:,2]>=1)&(sc[:,2]<=47))
        assert np.isclose(weights.sum(),6000)
        info = dict(dropped={sid:(np.flatnonzero(drop[i])+1).tolist() for i,sid in enumerate(IDS)},
                    replaced=int((sc[:,2]!=schedule[:,2]).sum()),weight_range=[weights.min().item(),weights.max().item()],
                    schedule_sha=save_array(d/S/'schedule.npy',sc),weights_sha=save_array(d/S/'weights.npy',weights))
        plan['arms'][arm] = info
        print(arm,info,flush=True)
    lock(D/'plan.json',plan)
    for arm in ARMS:
        lock(D/arm/S/'protocol.json',dict(base,**plan['arms'][arm],arm=arm,plan_sha=sha(D/'plan.json')))


def fit(arm,step):
    import train
    assert arm in ARMS and step in [3000,6000]
    proof = train.prepare(S)
    plan = read(D/'plan.json')
    d = D/arm
    p = read(d/S/'protocol.json')
    assert plan['script'] == sha(SELF) and proof == plan['source']
    assert p == dict(proof,**plan['arms'][arm],arm=arm,plan_sha=sha(D/'plan.json'))
    assert sha(d/S/'schedule.npy') == p['schedule_sha'] and sha(d/S/'weights.npy') == p['weights_sha']
    train.OUT = d
    train.prepare = lambda scene:p
    if arm == 'soft':
        code = inspect.getsource(train.train)
        key = "cfg['constant_weight']*aux"
        assert code.count(key) == 1
        train.frame_weights = np.load(d/S/'weights.npy').tolist()
        exec(compile(code.replace(key,"(cfg['constant_weight']*frame_weights[step-1])*aux"),
                     '<frame-weight-only>','exec'),train.__dict__)
    train.train(S,'fixed',step)
    m = read(d/S/f'fixed{step}.json')
    ref = read(T/S/f'fixed{step}.json')
    for k in ['raw_source','initial_hashes','target_hashes','active','outside_unchanged','adam_steps']:
        assert m[k] == ref[k],k
    assert m['outside_unchanged'] and m['sample_schedule'] == p['schedule_sha']
    if step == 6000:
        prev = read(d/S/'fixed3000.json')
        assert m['parent_sha'] == prev['sha256'] and m['fork_hashes'] == prev['parameter_hashes']


def report():
    out = {}
    names = None
    for arm in ['all']+ARMS:
        d = T if arm == 'all' else D/arm
        rows = sorted(read(d/'fixed6000_per_view.json'),key=lambda r:r['name'])
        ns = [r['name'] for r in rows]
        assert len(ns) == len(set(ns)) == 290 and (names is None or ns == names)
        names = ns
        seg = (np.array([int(n[6:-4]) for n in ns])-1)//30
        covered = np.isin(seg,[1,5,8])
        assert covered.sum() == 87
        out[arm] = {}
        for name,mask in [('full',seg>=0),('covered',covered),('other',~covered)]+list(zip(IDS,[seg==s for s in [1,5,8]])):
            record = dict(n=int(mask.sum()))
            for mode in ['train_only_sim3','fixed_after100']:
                record[mode] = {m:float(np.mean(np.array([r[mode][m] for r in rows])[mask]))
                                for m in ['psnr','ssim','lpips']}
            out[arm][name] = record
        print(arm,out[arm]['full'],flush=True)
    write(D/'summary.json',out)


if __name__ == '__main__':
    if len(sys.argv)>1:
        fit(sys.argv[1],int(sys.argv[2]))
    else:
        D.mkdir(exist_ok=True)
        assert shutil.disk_usage(D).free > 6*2**30
        prepare()
        for arm in ARMS:
            d = D/arm
            for step in [3000,6000]:
                call('n012',[SELF,arm,step],d,'train'+str(step),d/S/f'fixed{step}.json')
            call('n012',[d/'score_one.py','fixed6000'],d,'score',d/'fixed6000_per_view.json')
        report()
