"""Pair a per-view, relative quadratic penalty with the locked DL3DV GPU6 arms."""
import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

from n070_weight12 import PARENT, PHASE, PYTHON, ROOT, RUN as LINEAR12, digest, read, write
from n071_dl3dv_controls import reserve, summarize, wait_gpu
from n072_dl3dv_no_hinge import OUT as OFF12


OUT = ROOT / 'results/n074_dl3dv_relative_quadratic'
MARGIN = 0.05
RAMP = 0.05


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def prepare_arm(weight, parent):
    folder = OUT / str(weight)
    folder.mkdir()
    config = read(parent / 'protocol.json')
    lock = read(parent / 'training_lock.json')
    assert config['training_seed'] == 42 and config['weight_multiplier'] == weight
    assert config['steps'] == 8000 and config['arms'] == ['joint_gen']
    assert len(config['source']['names']) == 11 and config['extra_hinge']
    assert digest(parent/'train.py') == lock['training_script_sha']
    assert digest(parent/'protocol.json') == lock['protocol_sha']
    assert digest(parent/'split_lock.json') == lock['split_sha']
    assert read(parent/'completion_audit.json')['passed']
    config.update(node='N074',parent=str(parent),parent_protocol_sha=lock['protocol_sha'],
                  margin=MARGIN,ramp=RAMP,comparison='fixed CEF anchors, relative squared hinge vs linear and off')
    slots = dict(config['slots'])
    slots['working.reserve'] = 256 << 20
    slots['emergency.reserve'] = 128 << 20
    used = {n:reserve(folder/n,size) for n,size in slots.items()}
    write(folder/'storage.json',dict(physical_bytes=sum(used.values()),slots=used))
    for n in ('segments','active'):
        (folder/n).symlink_to((parent/n).resolve(),target_is_directory=True)
    shutil.copyfile(parent/'split_lock.json',folder/'split_lock.json')
    write(folder/'protocol.json',config)
    for n in ('train.py','cpu_loss_gate.py','base_audit.py'):
        code = replace_once((parent/n).read_text(),str(parent.relative_to(ROOT)),str(folder.relative_to(ROOT)))
        if n == 'train.py':
            code = replace_once(code,' def segment_backward(',''' def penalty(real, anchor):
  excess = torch.relu(real - (1+p['margin'])*anchor)
  return excess.square() / (2*p['ramp']*anchor.clamp_min(1e-12))
 def segment_backward(''')
            code = replace_once(code,'hinge=torch.relu(real-anchor[uid])','hinge=penalty(real,anchor[uid])')
            code = replace_once(code,'anchor=anchors(r);opt=',"anchor=anchors(r);assert (anchor>1e-12).all();wr('real_anchors.json',dict(zip(src['names'],anchor.cpu().tolist())));opt=")
            code = code.replace("node='N069'","node='N074'").replace("node='N070'","node='N074'")
        if n == 'cpu_loss_gate.py':
            code = replace_once(code,"'perceptual','segment_backward'","'perceptual','penalty','segment_backward'")
            code = replace_once(code,'anchors=torch.zeros(20)','anchors=torch.full((20,),0.5)')
        compile(code,n,'exec')
        (folder/n).write_text(code)
    lock.update(protocol_sha=digest(folder/'protocol.json'),training_script_sha=digest(folder/'train.py'))
    write(folder/'training_lock.json',lock)
    with (folder/'cpu.log').open('wb') as log:
        subprocess.run([PYTHON,folder/'cpu_loss_gate.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Differentiate the actual runtime expression and compare both to finite differences
    # and to the designed per-view coefficient across two absolute loss scales.
    import torch
    tree = ast.parse((folder/'train.py').read_text())
    fn, = [f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name=='penalty']
    namespace = dict(p=config,torch=torch)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'penalty','exec'),namespace)
    fn = namespace['penalty']
    checks = []
    for baseline in (.012,.12):
        a = torch.tensor(baseline,dtype=torch.double)
        for relative in (0,.049,.05,.051,.10,.20):
            x = (a*(1+relative)).requires_grad_()
            grad, = torch.autograd.grad(fn(x,a),x)
            eps = baseline*1e-7
            fd = float((fn(x.detach()+eps,a)-fn(x.detach()-eps,a))/(2*eps))
            expected = max(0,relative-MARGIN)/RAMP
            assert abs(fd-expected)<1e-6 and abs(grad.item()-expected)<1e-10
            checks.append([baseline,relative,grad.item(),fd])
    write(folder/'gradient_check.json',dict(passed=True,checks=checks))


def report(weight, folder, linear, off):
    scores = {k:summarize(d,'joint_gen') for k,d in [('quadratic',folder),('linear',linear),('off',off)]}
    anchors = read(folder/'real_anchors.json')
    config = read(folder/'protocol.json')
    rows = read(folder/PHASE/'progress.json')['curve']
    import numpy as np
    stats = {}
    for label,start,end in [('all',0,8000),('4k_to_5k',4000,5000),('7k_to_8k',7000,8000)]:
        excesses = []
        for step in rows[start:end]:
            q = step['terms'][0]
            assert all(t['uid']==q['uid'] and t['real']==q['real'] for t in step['terms'])
            a = anchors[config['source']['names'][q['uid']]]
            excess = q['real']/a-1
            expected = a*max(excess-MARGIN,0)**2/(2*RAMP)
            assert abs(q['hinge']-expected)<1e-6
            excesses.append(excess)
        e = np.array(excesses)
        stats[label] = dict(active=float(np.mean(e>MARGIN)),above_10pct=float(np.mean(e>.1)),
                            relative_p95=float(np.quantile(e,.95)),relative_max=float(e.max()),
                            mean_extra_coefficient=float(np.maximum(e-MARGIN,0).mean()/RAMP))
    write(folder/'comparison.json',dict(weight=weight,scores=scores,training=stats))


def run():
    for weight,linear,off in [(8,PARENT,PARENT.parent/'no_hinge'),(12,LINEAR12,OFF12)]:
        folder=OUT/str(weight)
        write(OUT/'status.json',dict(stage='waiting_gpu6',weight=weight))
        wait_gpu()
        (folder/'working.reserve').unlink()
        for script in ('train','base_audit'):
            write(OUT/'status.json',dict(stage=script,weight=weight))
            with (folder/(script+'.log')).open('wb') as log:
                subprocess.run([PYTHON,'-u',folder/(script+'.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        report(weight,folder,linear,off)
        (folder/'emergency.reserve').unlink()
    write(OUT/'status.json',dict(stage='completed'))


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6'
    if sys.argv[1:]==['worker']:
        try:
            run()
        except Exception as err:
            write(OUT/'error.json',dict(error=repr(err),last_stage=read(OUT/'status.json')))
            raise
    else:
        OUT.mkdir()
        for weight,parent in [(8,PARENT),(12,LINEAR12)]:
            prepare_arm(weight,parent)
        with (OUT/'runner.log').open('ab') as log:
            job=subprocess.Popen([PYTHON,'-u',Path(__file__).resolve(),'worker'],cwd=ROOT,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(OUT/'launcher.json',dict(pid=job.pid,gpu=6))
        print('started',job.pid,flush=True)
