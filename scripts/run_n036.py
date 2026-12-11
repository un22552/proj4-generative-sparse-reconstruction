"""N036 single-GPU queue: corrected affine frontend, matched R, val-only selection."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
from n036_common import *


def affine_gate():
    import tempfile
    def load(p,n):
        s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
    old=load(OLD/'runtime/official/utils/waymo_intervention_trials.py','legacy_affine')
    fixed=load(FIX/'runtime/official/utils/waymo_intervention_trials.py','fixed_affine')
    os.environ['WAYMO_TRIAL_ARM']='affine';os.environ['WAYMO_TRIAL_PRIOR']=str(FIX/'waymo-405841/sparse_omega_prior.npz')
    names=read(BASE/'protocol.json')['split']['waymo-405841']['train']
    records=[json.loads(x) for x in (OLD/'waymo-405841/scale_only/frontend/interventions.jsonl').read_text().splitlines()]
    rows=[]
    with tempfile.TemporaryDirectory(dir=BASE,prefix='affine_gate_') as tmp:
        a=SimpleNamespace(config=dict(names=names),save_dir=tmp,_omega_scale=records[0]['omega_to_native'])
        b=SimpleNamespace(config=dict(names=names),save_dir=tmp,_omega_scale=records[0]['omega_to_native'])
        for uid in range(1,20):
            with np.load(OLD/f'waymo-405841/baseline/frontend/depth_{uid:03d}.npz') as z:x=z['mono'].copy()
            y=old.calibrate(a,uid,x);z=fixed.calibrate(b,uid,x);valid=np.isfinite(x)&(x>0)
            assert np.array_equal(y[valid],z[valid]) and np.all(z[~valid]==0) and np.isfinite(z).all()
            rows.append(dict(uid=uid,valid_pixels_exact=True,invalid_zero=True,invalid_fraction=float((~valid).mean())))
        x=np.ones((24,32),dtype='f4');x[:2]=0
        c=SimpleNamespace(config=dict(names=names),save_dir=tmp);d=SimpleNamespace(config=dict(names=names),save_dir=tmp)
        assert old.calibrate(c,0,x) is x and fixed.calibrate(d,0,x) is x and c._omega_scale==d._omega_scale
    write(BASE/'affine_gate.json',dict(status='passed',rows=rows,unchanged_uid0=True,fixed_helper_sha256=sha(FIX/'runtime/official/utils/waymo_intervention_trials.py')))
    print(json.dumps(dict(status='passed',affine_frames=len(rows),uid0_unchanged=True)))


def export_and_prepare_sources():
    p=BASE/'sources/waymo-405841/omega/frontend'
    records=[json.loads(x) for x in (p/'interventions.jsonl').read_text().splitlines()]
    common=read(p/'common_init_audit.json');meta=read(FIX/'waymo-405841/common_initialization.json')
    assert common['loaded_state_sha256']==meta['state_sha256'] and len(records)==20 and records[0]['unchanged_common_initialization']
    for r in records[1:]:
        assert r['a']>0 and r['invalid_output_zero'] and r['positive_on_invalid']==0
        uid=r['uid']
        with np.load(OLD/f'waymo-405841/baseline/frontend/depth_{uid:03d}.npz') as z:raw=z['mono']
        with np.load(p/f'depth_{uid:03d}.npz') as z:actual=z['mono']
        assert np.isfinite(actual).all() and np.all(actual[~np.isfinite(raw)|(raw<=0)]==0)
    import types
    path=ROOT/'scripts/export_n029_scene.py';raw=path.read_text();needle="choices=['baseline','scale_only']"
    assert raw.count(needle)==1;raw=raw.replace(needle,"choices=['raw','omega']")
    m=types.ModuleType('n036_export');m.__file__=str(path);exec(compile(raw,str(path),'exec'),m.__dict__)
    m.BASE=BASE/'sources';sys.argv=[str(path),'waymo-405841','omega'];m.main()
    update_sources()
    write(BASE/'frontend_audit.json',dict(status='passed',common_state=meta['state_sha256'],frames=20,actual_invalid_zero=True,coefficients=[dict(uid=r['uid'],a=r.get('a'),b=r.get('b')) for r in records]))


def renderer(path):
    import torch
    from evaluate_part12 import StandardRenderer
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from utils.loss_utils import ssim
    r=StandardRenderer.__new__(StandardRenderer);r.torch=torch;r.model=GaussianModel(0);r.model.load_ply(str(path));r.render_fn=render
    r.pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    return r,ssim


def evaluate(scene,arm,phase):
    import torch,cv2
    from PIL import Image
    from evaluate_part12 import distortion_map
    from course_storage import write_json,BoundedFile
    torch.set_grad_enabled(False)
    if phase=='validation':steps=STEPS;policies=['validation'];network=None
    else:
        import lpips
        selected=read(BASE/'evaluation'/scene/arm/'selection.json');assert selected['test_rgb_used_for_selection'] is False
        assert selected['selected_step']==min(STEPS,key=lambda s:(selected['scores'][str(s)],s))
        steps=[selected['selected_step']];policies=['test_packaged']+(['test_conditional'] if scene.startswith('waymo') else [])
        network=lpips.LPIPS(net='vgg').cuda().eval()
    rgb=BASE/'evaluation_rgb'/scene/('validation' if phase=='validation' else 'test');manifest=read(rgb/'manifest.json')
    assert all(sha(rgb/'images'/n)==manifest['sha256'][n] for n in manifest['names'])
    scores={}
    for step in steps:
        model=BASE/'runs'/arm/scene/'R'/(str(step)+'.ply');model_hash=sha(model);r,ssim=renderer(model)
        for policy in policies:
            camfile=BASE/'cameras'/scene/arm/(policy+'.npz')
            with np.load(camfile) as z:ev={k:z[k] for k in z.files}
            assert ev['names'].tolist()==manifest['names'];rows=[]
            out=BASE/'evaluation'/scene/arm/('validation/'+str(step) if phase=='validation' else 'test/'+policy.removeprefix('test_'))
            chosen=[0,len(manifest['names'])//2,len(manifest['names'])-1]
            for i,name in enumerate(manifest['names']):
                k,w,h,mapping=distortion_map(ev['K'][i],ev['distortion'][i],int(ev['width']),int(ev['height']));pred=r.render(ev['poses'][i],k,w,h)
                if mapping is not None:
                    ar=cv2.remap(pred.permute(1,2,0).cpu().numpy(),mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
                    pred=torch.tensor(ar,device='cuda').permute(2,0,1)
                with Image.open(rgb/'images'/name) as im:gt=torch.tensor(np.array(im.convert('RGB')),device='cuda').permute(2,0,1).float()/255
                assert gt.shape==pred.shape and torch.isfinite(pred).all()
                l1=float((pred-gt).abs().mean());ss=float(ssim(pred,gt));row=dict(name=name,l1=l1,ssim=ss,photo=.8*l1+.2*(1-ss))
                if phase!='validation':
                    row.update(psnr=float(-10*torch.log10((pred-gt).square().mean().clamp_min(1e-12))),lpips=float(network(pred[None]*2-1,gt[None]*2-1)))
                    if i in chosen:
                        slot=out/f'sample{chosen.index(i)}.png';ar=(torch.cat([gt,pred],2).permute(1,2,0).cpu().numpy()*255).round().astype('u1')
                        with slot.open('r+b') as f:Image.fromarray(ar).save(BoundedFile(f,slot.stat().st_size),format='PNG');length=f.tell();f.flush();os.fsync(f.fileno());f.truncate(length)
                rows.append(row)
            means={k:float(np.mean([x[k] for x in rows])) for k in rows[0] if k!='name'}
            summary=dict(status='completed',scene=scene,arm=arm,step=step,phase=phase,policy=policy,rows=rows,mean=means,model_sha256=model_hash,camera_sha256=sha(camfile),rgb_sha256=manifest['sha256'])
            assert sha(model)==model_hash;write_json(out/'summary.json',summary);print(json.dumps(dict(scene=scene,arm=arm,step=step,phase=phase,policy=policy,mean=means)),flush=True)
            if phase=='validation':scores[str(step)]=means['photo']
    if phase=='validation':
        selected=min(STEPS,key=lambda s:(scores[str(s)],s));source=BASE/'runs'/arm/scene/'R'/(str(selected)+'.ply')
        selection=dict(selected_step=selected,scores=scores,validation_names=manifest['names'],rule='minimum mean .8L1+.2(1-SSIM), earliest exact tie',test_rgb_used_for_selection=False,model_sha256=sha(source))
        write(BASE/'evaluation'/scene/arm/'selection.json',selection)
        dest=BASE/'selected'/scene/arm;dest.mkdir(parents=True)
        (dest/'gaussians.ply').symlink_to(source);(dest/'scene').symlink_to(BASE/'sources'/scene/arm/'scene',target_is_directory=True);write(dest/'selection.json',selection)


def aggregate():
    import csv,tarfile
    proto=read(BASE/'protocol.json');sources=read(BASE/'prepared_sources.json');checks={};results={};validation_rows=[];test_rows=[]
    checks['affine_gate']=read(BASE/'affine_gate.json')['status']=='passed';checks['frontend']=read(BASE/'frontend_audit.json')['status']=='passed'
    checks['scripts']=all(sha(ROOT/'scripts'/n)==h for n,h in proto['scripts'].items())
    checks['upstream']=all(sha(ROOT/'vendor/gaussian-splatting'/p)==h for p,h in proto['upstream_sha256'].items())
    for scene in SCENES:
        results[scene]={};curve_pair=[]
        for arm in ARMS:
            tag=scene+'/'+arm;p=BASE/'runs'/arm/scene/'R';run=read(p/'run.json')
            curve=[json.loads(x) for x in (p/'curve.jsonl').read_text().splitlines()];curve_pair.append([x['uid'] for x in curve])
            checks[tag+'/budget']=run['status']=='completed' and run['optimizer_updates']==30000 and [x['step'] for x in curve]==list(range(1,30001))
            checks[tag+'/fixed_points']=all(x['points']==sources[tag]['points'] for x in curve)
            checks[tag+'/source']=sha(BASE/'sources'/scene/arm/'frontend/gaussians.ply')==sources[tag]['native_model_sha256']
            checks[tag+'/XYZ_DC_initial']=all(run['initial_hashes'][k]==run['original_hashes'][k] for k in ['_xyz','_features_dc'])
            checks[tag+'/no_extra_updates']=run['reset_events']==run['topology_events']==run['camera_updates']==run['exposure_updates']==0
            checks[tag+'/all_models']=all(sha(p/(s+'.ply'))==h for s,h in run['checkpoints'].items())
            selection=read(BASE/'evaluation'/scene/arm/'selection.json');scores={}
            for step in STEPS:
                v=read(BASE/'evaluation'/scene/arm/'validation'/str(step)/'summary.json')
                checks[tag+'/'+str(step)+'/val_mean']=abs(np.mean([x['photo'] for x in v['rows']])-v['mean']['photo'])<1e-12
                checks[tag+'/'+str(step)+'/val_identity']=v['phase']=='validation' and [x['name'] for x in v['rows']]==proto['split'][scene]['validation'] and v['model_sha256']==run['checkpoints'][str(step)]
                scores[str(step)]=v['mean']['photo'];validation_rows.append(dict(scene=scene,arm=arm,step=step,photo=v['mean']['photo'],selected=step==selection['selected_step']))
            checks[tag+'/selection']=selection['scores']==scores and selection['selected_step']==min(STEPS,key=lambda s:(scores[str(s)],s)) and selection['test_rgb_used_for_selection'] is False
            results[scene][arm]=dict(selection=selection,test={})
            for ref in ['packaged']+(['conditional'] if scene.startswith('waymo') else []):
                e=read(BASE/'evaluation'/scene/arm/'test'/ref/'summary.json')
                checks[tag+'/'+ref+'/test']=e['step']==selection['selected_step'] and e['model_sha256']==selection['model_sha256'] and [x['name'] for x in e['rows']]==proto['split'][scene]['test']
                checks[tag+'/'+ref+'/test_means']=all(abs(np.mean([x[k] for x in e['rows']])-e['mean'][k])<1e-12 for k in ['psnr','ssim','lpips'])
                results[scene][arm]['test'][ref]=e['mean'];test_rows.append(dict(scene=scene,arm=arm,reference=ref,selected_step=selection['selected_step'],psnr=e['mean']['psnr'],ssim=e['mean']['ssim'],lpips=e['mean']['lpips']))
        checks[scene+'/same_sampling']=curve_pair[0]==curve_pair[1]
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    checks={k:bool(v) for k,v in checks.items()}
    write(REPORT/'comparison.json',dict(status='completed',results=results,checks=checks,scope=proto['training_policy'],selection=proto['validation_policy']))
    write(REPORT/'completion_audit.json',dict(status='passed',checks=checks))
    for name,rows in [('validation_checkpoints.csv',validation_rows),('selected_test_metrics.csv',test_rows)]:
        with (REPORT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text='# N036 Ω修复＋R：独立验证选点\n\n六组seed42同配方30k完成。只用预定5张非训练/非原测试帧的验证photo loss选择1k/3k/7k/15k/30k，测试只评价选定点；Waymo原包用于选点，条件另列诊断。训练统一SH0固定拓扑R，无辅助深度/生成/增密/剪枝/reset/曝光/相机更新。Waymo仿射包含原无效区保持0修复，DL/Re纯尺度有效域修复来源复用；两类前端公式差异明确保留，非宣称完全同公式。\n\n| Scene | Group | Reference | Val-selected step | PSNR ↑ | SSIM ↑ | LPIPS ↓ |\n|---|---|---|---:|---:|---:|---:|\n'
    for x in test_rows:text+=f"| {x['scene']} | {x['arm']} | {x['reference']} | {x['selected_step']} | {x['psnr']:.5f} | {x['ssim']:.6f} | {x['lpips']:.6f} |\n"
    text+=f'\n{len(checks)}项审计通过。单seed42方案验证，不等同多种子稳定性、独立未开发测试场景或正式论文协议复现。未预设22.6/22.67dB，旧SH3/动态拓扑成绩不是同配方对照。完整validation_checkpoints.csv保留全部候选分数。模型见results/omega_R_validation_20261113/selected，各点为独有模型，无重复Adam。\n'
    (REPORT/'README.md').write_text(text,encoding='utf-8');write(REPORT/'protocol.json',proto)
    with tarfile.open(REPORT/'evidence.tar.gz','w:gz') as t:
        files=[BASE/'protocol.json',BASE/'prepared_sources.json',BASE/'affine_gate.json',BASE/'frontend_audit.json']+list(BASE.glob('evaluation/*/*/selection.json'))+list(BASE.glob('evaluation/*/*/validation/*/summary.json'))+list(BASE.glob('evaluation/*/*/test/*/summary.json'))+list(BASE.glob('runs/*/*/R/run.json'))+list(BASE.glob('runs/*/*/R/camera_audit.json'))
        for p in files:t.add(p,arcname=str(p.relative_to(BASE)))
    print(json.dumps(dict(status='passed',checks=len(checks),test_rows=test_rows)))


def queue():
    os.chdir(ROOT);proto=read(BASE/'protocol.json');state=read(BASE/'status.json');assert state['status']=='prepared'
    state=dict(status='running',pid=os.getpid(),gpu=4,current=None,jobs=[]);write(BASE/'status.json',state)
    def job(label,args,env='part12',gpu=True,extra=None):
        assert all(sha(ROOT/'scripts'/n)==h for n,h in proto['scripts'].items())
        if gpu:
            start=time.monotonic()
            while True:
                row=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',');assert row[0].strip()==UUID
                if int(row[1].strip())<100:break
                state.update(status='waiting_gpu',current=dict(label=label,pid=None,memory_MiB=int(row[1].strip())));write(BASE/'status.json',state)
                if time.monotonic()-start>7200:raise TimeoutError('GPU4 busy; no process stopped')
                time.sleep(15)
        log=BASE/'logs'/(label+'.log');cap=log.stat().st_size;assert log.stat().st_blocks*512>=cap
        cmd='export PROJ4_ROOT='+shlex.quote(str(ROOT))+' PROJ4_GPU=4; source scripts/part12_server_env.sh; '
        if not gpu:cmd+="export CUDA_VISIBLE_DEVICES=''; "
        if extra:cmd+='export '+' '.join(k+'='+shlex.quote(str(v)) for k,v in extra.items())+'; '
        cmd+='exec '+shlex.join([str(ROOT/'.envs'/env/'bin/python')]+[str(x) for x in args]);start=time.monotonic()
        with log.open('r+b',buffering=0) as f:
            p=subprocess.Popen(['bash','-lc',cmd],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(status='running',current=dict(label=label,pid=p.pid,started=time.time()));write(BASE/'status.json',state)
            try:
                while p.poll() is None:
                    time.sleep(3)
                    if f.tell()>cap-65536:raise RuntimeError('Log capacity exceeded')
                    if time.monotonic()-start>7200:raise TimeoutError(label)
                if p.returncode:raise RuntimeError(f'{label}: exit {p.returncode}; see {log}')
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                f.truncate(f.tell());os.fsync(f.fileno())
        state['jobs'].append(dict(label=label,seconds=time.monotonic()-start));state['current']=None;write(BASE/'status.json',state)
    try:
        job('affine_gate',['scripts/run_n036.py','affine_gate'],env='n012',gpu=False)
        assert read(BASE/'affine_gate.json')['status']=='passed'
        inp=ROOT/'inputs/foundation_v1/rectified/waymo-405841';front=BASE/'sources/waymo-405841/omega/frontend'
        job('waymo_front',['scripts/run_waymo_prune_camera_clear.py','--inputs',inp,'--runtime',FIX/'runtime','--runtime-lock',FIX/'runtime/runtime_lock.json','--output',front,'--common-init',FIX/'waymo-405841/common_initialization.pt','--seed','42','--execute'],env='n012',extra=dict(WAYMO_SCALE_POLICY='no_cutoff',WAYMO_TRIAL_ARM='affine',WAYMO_TRIAL_PRIOR=FIX/'waymo-405841/sparse_omega_prior.npz',PROJ4_TRACE_DIR=front))
        job('export',['scripts/run_n036.py','export'],gpu=False)
        for scene in SCENES:
            for arm in ARMS:
                for phase,log in [('train','train'),('validation','val'),('test','test')]:
                    job(scene+'_'+arm+'_'+log,['scripts/run_n036.py',phase,'--scene',scene,'--arm',arm])
        job('aggregate',['scripts/run_n036.py','aggregate'],gpu=False)
        state.update(status='completed',current=None,report=str(REPORT),completed=time.time(),archive_sha256=sha(REPORT/'evidence.tar.gz'));write(BASE/'status.json',state);write(REPORT/'status.json',state)
    except BaseException as e:
        state.update(status='failed',error=repr(e),traceback=traceback.format_exc());write(BASE/'status.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['queue','affine_gate','export','train','validation','test','aggregate']);p.add_argument('--scene',choices=SCENES);p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    if a.action=='queue':queue()
    elif a.action=='affine_gate':affine_gate()
    elif a.action=='export':export_and_prepare_sources()
    elif a.action=='aggregate':aggregate()
    elif a.action=='train':implementation(a.arm).train(a.scene,'R')
    else:evaluate(a.scene,a.arm,a.action)
