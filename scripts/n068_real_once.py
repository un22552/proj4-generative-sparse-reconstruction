"""Probe the joint generated-view update using the exact N068 trainer setup."""
from pathlib import Path
import hashlib
import json
import os
import statistics
import time


def joint_generated_backward(r, segments, step, anchor, protocol, names, pred, gt,
                             photo, perceptual, trajectories, targets):
    import torch
    uids = [protocol['schedule_real'][s][step - 1] for s in segments]
    assert len(set(uids)) == 1
    name = names[uids[0]]
    real = photo(pred(r, name, True), gt(name, True))
    hinge = torch.relu(real - anchor[uids[0]])
    (len(segments) * (real + hinge)).backward()
    real_value, hinge_value = float(real.detach()), float(hinge.detach())
    rows = []
    weight = protocol['constant_weight']
    for s in segments:
        pid = protocol['schedule_pseudo'][s][step - 1]
        z = trajectories[s]
        image = r.render(z['poses'][pid], z['K'][pid], protocol['width'], protocol['height'])
        aux = perceptual(image, targets[s][pid])
        (weight * aux).backward()
        value = float(aux.detach())
        rows.append(dict(segment=s, step=step, uid=uids[0], pid=pid, extra_real=None,
                         real=real_value, hinge=hinge_value, aux=value, aux_hinge=0.,
                         weight=weight, total=real_value+hinge_value+weight*value))
    return rows


def probe(context):
    import torch
    c = context
    renderer, model = c['new']()
    params = dict((k, getattr(model, k)) for k in c['hashes'](model))
    start = {k: v.detach().clone() for k, v in params.items()}
    anchor = c['anchors'](renderer)
    segs = list(range(10))
    def one(merged, step, compare):
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(start[k])
        opt = c['optimizer'](model)
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g['lr'] *= min(step / 20, 1.)
        torch.cuda.synchronize()
        t = time.perf_counter()
        if merged:
            rows = joint_generated_backward(renderer, segs, step, anchor, c['p'], c['src']['names'],
                                            c['pred'], c['gt'], c['photo'], c['perceptual'], c['trajs'], c['targets'])
        else:
            rows = [c['segment_backward'](renderer,s,step,True,anchor) for s in segs]
        grads = {k:v.grad.detach().clone() for k,v in params.items()} if compare else {}
        c['guarded_step'](model,opt,c['union'],start)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        changes = {k:(v.detach()-start[k]).clone() for k,v in params.items()} if compare else {}
        return elapsed, grads, changes, sum(row['total'] for row in rows)
    def errors(a,b):
        return {k:dict(relative=float((a[k]-b[k]).norm() / a[k].norm().clamp_min(1e-20)),
                       max_abs=float((a[k]-b[k]).abs().max())) for k in a}
    evidence = []
    for step in [1,30,100]:
        a,b = one(False,step,True),one(True,step,True)
        evidence.append(dict(step=step,loss_abs=abs(a[3]-b[3]),gradient=errors(a[1],b[1]),adam_delta=errors(a[2],b[2])))
    samples={False:[],True:[]}
    for idx in range(22):
        for merged in ([False,True] if idx%2==0 else [True,False]):
            seconds=one(merged,idx+1,False)[0]
            if idx>=2:
                samples[merged].append(seconds)
    orig,merged=[statistics.median(samples[key]) for key in [False,True]]
    result=dict(gradient_checks=evidence,seconds_original=orig,seconds_merged=merged,
                speedup=orig/merged,samples={str(k):v for k,v in samples.items()},
                scope='shared initial CEF, identical batches, fresh Adam for each measured step; excludes validation and IO')
    dest=Path(os.environ['PROJECT_ROOT'])/'results/n068_weight58_20261119/benchmark.json'
    dest.write_text(json.dumps(result,indent=2))
    print('benchmark',orig,merged,orig/merged,flush=True)

if __name__=='__main__':
    root=Path(os.environ['PROJECT_ROOT'])
    source=root/'results/n068_weight58_20261119/weight5/train.py'
    text=source.read_text()
    lock=json.loads((source.parent/'training_lock.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==lock['training_script_sha']
    marker=' initial=None;results={};baseline=None'
    assert text.count(marker)==1
    setup=text.split(marker)[0]+' probe(locals())\nrun()\n'
    exec(compile(setup,str(source),'exec'),{'__file__':str(source),'probe':probe})
