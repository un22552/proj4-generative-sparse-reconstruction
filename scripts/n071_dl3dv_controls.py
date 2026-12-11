"""Budget-matched DL3DV real-only and frozen-CEF controls on GPU 6."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from n070_weight12 import ROOT, PARENT, PYTHON, RUN as TWELVE, digest, read, write

BASE = ROOT / 'results/n071_dl3dv_controls'
REAL_PARENT = ROOT / 'results/n067_dl3dv_all_intervals_20261118'
ARMS = {'real': 'joint_real', 'self': 'joint_gen'}
METRICS = ('psnr', 'ssim', 'lpips')


def reserve(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        os.posix_fallocate(file.fileno(), 0, size)
        os.fsync(file.fileno())
    physical = path.stat().st_blocks * 512
    assert physical >= size
    return physical


def prepare():
    config = read(PARENT / 'protocol.json')
    lock = read(PARENT / 'training_lock.json')
    assert read(PARENT / 'completion_audit.json')['passed']
    assert digest(PARENT / 'train.py') == lock['training_script_sha']
    assert digest(PARENT / 'protocol.json') == lock['protocol_sha']
    assert config['steps'] == 8000 and config['segment_count'] == 10
    BASE.mkdir()
    allocated = {}
    for mode, arm in ARMS.items():
        for name, size in config['slots'].items():
            key = mode + '/' + name.replace('joint_gen', arm)
            allocated[key] = reserve(BASE / key, size)
        key = mode + '/working.reserve'
        allocated[key] = reserve(BASE / key, 256 << 20)
    allocated['emergency.reserve'] = reserve(BASE / 'emergency.reserve', 256 << 20)
    provenance = {}
    for segment in config['segments']:
        sid = segment['id']
        source = PARENT / 'segments' / sid
        folder = BASE / 'segments' / sid
        folder.mkdir(parents=True)
        audit = read(source / 'input_audit.json')
        assert audit['source_sha_unchanged'] and audit['trajectory_sha'] == digest(source / 'trajectory.npz')
        (folder / 'trajectory.npz').symlink_to((source / 'trajectory.npz').resolve())
        frames = []
        for j in range(49):
            with Image.open(source / 'native' / f'{j:03d}.png') as image:
                assert image.mode == 'RGB' and image.size == (256, 256)
                frames.append(np.array(image))
        target = folder / 'targets.npz'
        np.savez_compressed(target, tiled=np.stack(frames))
        with np.load(target) as packed:
            assert np.array_equal(packed['tiled'], frames)
        provenance[sid] = dict(source=str((source / 'native').resolve()), target_sha=digest(target),
                               trajectory_sha=audit['trajectory_sha'], frames=49)
        write(folder / 'target_audit.json', dict(catastrophic_gate_passed=True, **provenance[sid]))
    write(BASE / 'target_provenance.json', provenance)
    write(BASE / 'storage.json', dict(allocated=allocated, physical_reserved=sum(allocated.values()),
                                      target_bytes=sum(p.stat().st_size for p in BASE.glob('segments/*/targets.npz'))))
    write(BASE / 'selection_rule.json', dict(candidates=[8, 12], budget=8000,
          criterion='minimum locked validation mean photo; ties choose smaller multiplier',
          real_coefficient=config['base_constant_weight'], training_seed=42))
    write(BASE / 'status.json', dict(stage='waiting_for_gpu6_after_12x'))
    prepare_arm('real', 1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='6', TORCH_HOME=str(ROOT / '.cache/torch'),
               HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4')
    with (BASE / 'run.log').open('ab') as log:
        job = subprocess.Popen([PYTHON, '-u', Path(__file__).resolve(), 'run'], env=env, cwd=ROOT,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    write(BASE / 'launcher.json', dict(pid=job.pid, gpu=6))


def prepare_arm(mode, multiplier):
    folder = BASE / mode
    arm = ARMS[mode]
    parent = REAL_PARENT if mode == 'real' else (PARENT if multiplier == 8 else TWELVE)
    config = read(PARENT / 'protocol.json')
    if mode == 'real':
        old = read(REAL_PARENT / 'protocol.json')
        for field in ('schedule_extra_real', 'schedule_real'):
            assert [s[:5000] for s in config[field]] == old[field]
    config.update(node='N071', parent=str(parent), parent_protocol_sha=digest(parent / 'protocol.json'),
                  arms=[arm], gpu=6, weight_multiplier=multiplier,
                  constant_weight=config['base_constant_weight'] * multiplier,
                  comparison=mode, auxiliary_source='real training RGB' if mode == 'real' else 'frozen CEF native RGB',
                  budget=dict(adam_steps=8000, primary_real=80000, auxiliary=80000, caps=[5000,8000]))
    config['slots'] = {k.replace('joint_gen', arm): v for k, v in config['slots'].items()}
    (folder / 'segments').symlink_to(BASE / 'segments', target_is_directory=True)
    (folder / 'active').symlink_to((PARENT / 'active').resolve(), target_is_directory=True)
    shutil.copyfile(PARENT / 'split_lock.json', folder / 'split_lock.json')
    write(folder / 'protocol.json', config)
    for name in ('train.py', 'cpu_loss_gate.py', 'base_audit.py'):
        src = (PARENT / name).read_text()
        old_path = str(PARENT.relative_to(ROOT))
        assert src.count(old_path) == 1
        code = src.replace(old_path, str(folder.relative_to(ROOT))).replace("node='N069'", "node='N071'")
        compile(code, name, 'exec')
        (folder / name).write_text(code)
    lock = read(PARENT / 'training_lock.json')
    lock.update(protocol_sha=digest(folder / 'protocol.json'), training_script_sha=digest(folder / 'train.py'),
                target_sha={s: a['target_sha'] for s, a in read(BASE / 'target_provenance.json').items()})
    write(folder / 'training_lock.json', lock)
    with (folder / 'cpu.log').open('w') as log:
        subprocess.run([PYTHON, folder / 'cpu_loss_gate.py'], check=True, stdout=log, stderr=subprocess.STDOUT)


def wait_gpu():
    while int(subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=memory.used',
                                       '--format=csv,noheader,nounits'], text=True)) >= 100:
        time.sleep(15)


def train(mode):
    folder = BASE / mode
    wait_gpu()
    (folder / 'working.reserve').unlink()
    for script in ('train', 'base_audit'):
        write(BASE / 'status.json', dict(stage=script, arm=mode))
        with (folder / (script + '.log')).open('wb') as log:
            subprocess.run([PYTHON, '-u', folder / (script + '.py')], check=True, cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT)


def summarize(folder, arm):
    assert read(folder / 'completion_audit.json')['passed']
    result = read(folder / 'train_result.json')
    phase = folder / 'train' / arm / 'joint'
    candidates = read(phase / 'progress.json')['candidates']
    split = read(PARENT / 'split_lock.json')
    assert result['splits'] == split
    table = {}
    for cap in (5000, 8000):
        assert read(phase / f'step{cap}.lock.json')['adam_clocks'] == [cap]*6
        best = min((x for x in candidates if x['step'] <= cap), key=lambda x: (x['validation']['mean']['photo'], x['step']))
        picked = read(phase / 'budget5000.lock.json')['selected_step'] if cap == 5000 else read(phase / 'selection.json')['step']
        assert picked == best['step']
        block = dict(selected_step=picked, validation_photo=best['validation']['mean']['photo'])
        for label, data in [('fixed', result['fixed_tests'][arm][str(cap)]),
                            ('selected', result['budget5000' if cap == 5000 else 'test'][arm])]:
            rows = {r['name']: r for r in data['rows']}
            assert len(rows) == len(data['rows']) == 290 and set(rows) == set(split['test'])
            block[label] = {g: {m: statistics.mean(rows[n][m] for n in split[g]) for m in METRICS}
                            for g in ('old_three_covered', 'newly_covered', 'test')}
        table[cap] = block
    return table


def run():
    while read(TWELVE / 'status.json')['stage'] not in ('completed', 'failed'):
        time.sleep(20)
    train('real')
    real = summarize(BASE / 'real', ARMS['real'])
    write(BASE / 'real_summary.json', real)
    scores = {}
    for multiplier, folder in ((8, PARENT), (12, TWELVE)):
        assert read(folder / 'completion_audit.json')['passed']
        scores[multiplier] = read(folder / 'train/joint_gen/joint/selection.json')['score']
    winner = min(scores, key=lambda w: (scores[w], w))
    write(BASE / 'weight_lock.json', dict(selected=winner, validation_photo=scores))
    prepare_arm('self', winner)
    train('self')
    generated = summarize(PARENT if winner == 8 else TWELVE, 'joint_gen')
    teacher = summarize(BASE / 'self', 'joint_gen')
    contrasts = {}
    for label, control in [('generated_minus_real', real), ('generated_minus_self', teacher)]:
        contrasts[label] = {cap: {mode: {g: {m: generated[cap][mode][g][m]-control[cap][mode][g][m]
                                          for m in METRICS} for g in generated[cap][mode]}
                                 for mode in ('fixed', 'selected')} for cap in (5000, 8000)}
    write(BASE / 'comparison.json', dict(weight=winner, real=real, self_render=teacher,
                                         generated=generated, contrasts=contrasts))
    write(BASE / 'status.json', dict(stage='completed'))
    (BASE / 'emergency.reserve').unlink()


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        try:
            run()
        except Exception as exc:
            write(BASE / 'status.json', dict(stage='failed', error=repr(exc)))
            raise
    else:
        prepare()
