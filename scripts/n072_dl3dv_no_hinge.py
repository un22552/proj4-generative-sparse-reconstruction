"""Queue the weight-only 12x vs 8x no-Hinge ablation after both N071 controls."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from n070_weight12 import ROOT, PYTHON, PHASE, PARENT, RUN as HINGE12, digest, read, write
from n071_dl3dv_controls import BASE as CONTROLS, reserve, summarize, wait_gpu


EIGHT = PARENT.parent / 'no_hinge'
OUT = ROOT / 'results/n072_dl3dv_12x_no_hinge'


def prepare():
    lock = read(EIGHT / 'training_lock.json')
    config = read(EIGHT / 'protocol.json')
    assert read(EIGHT / 'completion_audit.json')['passed']
    assert digest(EIGHT / 'protocol.json') == lock['protocol_sha']
    assert digest(EIGHT / 'train.py') == lock['training_script_sha']
    assert digest(EIGHT / 'split_lock.json') == lock['split_sha']
    assert config['extra_hinge'] is False and config['weight_multiplier'] == 8
    assert config['steps'] == 8000 and config['fixed_snapshots'] == [5000, 8000]
    assert len(config['segments']) == 10 and config['training_seed'] == 42
    paired = read(HINGE12 / 'protocol.json')
    for key in ('source', 'segments', 'learning_rates', 'schedule_real', 'schedule_pseudo',
                'validation', 'checkpoints', 'active_sh', 'max_sh'):
        assert config[key] == paired[key], key
    for key in ('target_sha', 'active_sha', 'split_sha'):
        assert lock[key] == read(HINGE12 / 'training_lock.json')[key]
    config.update(node='N072', parent=str(EIGHT), parent_protocol_sha=lock['protocol_sha'],
                  gpu=6, weight_multiplier=12, constant_weight=paired['constant_weight'],
                  comparison='Same GPU6 CEF, fixed ten targets, no extra Hinge; 12x minus 8x')
    assert config['constant_weight'] == 12 * config['base_constant_weight']
    assert digest(Path(config['source']['model']['path'])) == config['source']['model']['sha256']
    source = (EIGHT / 'train.py').read_text()
    assert 'hinge=torch.zeros_like(real)' in source and 'loss=real+hinge+' in source
    OUT.mkdir()
    allocations = dict(config['slots'], **{'working.reserve': 256 << 20, 'emergency.reserve': 256 << 20})
    used = {name: reserve(OUT / name, size) for name, size in allocations.items()}
    write(OUT / 'storage.json', dict(physical_reserved=sum(used.values()), slots=used))
    for name in ('segments', 'active'):
        (OUT / name).symlink_to((EIGHT / name).resolve(), target_is_directory=True)
    shutil.copyfile(EIGHT / 'split_lock.json', OUT / 'split_lock.json')
    write(OUT / 'protocol.json', config)
    for name in ('train.py', 'cpu_loss_gate.py', 'base_audit.py'):
        source = (EIGHT / name).read_text()
        old = str(EIGHT.relative_to(ROOT))
        assert source.count(old) == 1
        code = source.replace(old, str(OUT.relative_to(ROOT))).replace("node='N069'", "node='N072'")
        compile(code, name, 'exec')
        (OUT / name).write_text(code)
    lock.update(training_script_sha=digest(OUT / 'train.py'), protocol_sha=digest(OUT / 'protocol.json'))
    write(OUT / 'training_lock.json', lock)
    with (OUT / 'cpu.log').open('w') as log:
        subprocess.run([PYTHON, OUT / 'cpu_loss_gate.py'], check=True, stdout=log, stderr=subprocess.STDOUT)
    assert read(OUT / 'cpu_loss_gate.json')['passed']
    write(OUT / 'status.json', dict(stage='waiting_for_both_N071_controls'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='6', TORCH_HOME=str(ROOT / '.cache/torch'),
               HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4')
    with (OUT / 'run.log').open('ab') as log:
        job = subprocess.Popen([PYTHON, '-u', Path(__file__).resolve(), 'run'], cwd=ROOT,
                               env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    write(OUT / 'launcher.json', dict(pid=job.pid, gpu=6, after=str(CONTROLS)))


def run():
    while read(CONTROLS / 'status.json')['stage'] != 'completed':
        time.sleep(20)
    for arm in ('real', 'self'):
        assert read(CONTROLS / arm / 'completion_audit.json')['passed']
    write(OUT / 'status.json', dict(stage='waiting_gpu6'))
    wait_gpu()
    (OUT / 'working.reserve').unlink()
    for script in ('train', 'base_audit'):
        write(OUT / 'status.json', dict(stage=script))
        with (OUT / (script + '.log')).open('wb') as log:
            subprocess.run([PYTHON, '-u', OUT / (script + '.py')], cwd=ROOT, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    curve = read(OUT / PHASE / 'progress.json')['curve']
    assert len(curve) == 8000
    assert all(term['hinge'] == 0 for step in curve for term in step['terms'])
    eight, twelve = (summarize(folder, 'joint_gen') for folder in (EIGHT, OUT))
    delta = {}
    for cap in (5000, 8000):
        delta[cap] = {}
        for mode in ('selected', 'fixed'):
            a, b = twelve[cap][mode], eight[cap][mode]
            delta[cap][mode] = {g: {m: a[g][m]-b[g][m] for m in a[g]} for g in a}
    write(OUT / 'comparison.json', dict(no_hinge_8x=eight, no_hinge_12x=twelve,
                                        delta_12x_minus_8x=delta))
    write(OUT / 'status.json', dict(stage='completed'))
    (OUT / 'emergency.reserve').unlink()


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        try:
            run()
        except Exception as error:
            write(OUT / 'status.json', dict(stage='failed', error=repr(error)))
            raise
    else:
        prepare()
