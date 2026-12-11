"""Run the 12x DL3DV arm from the locked GPU 6 N069 recipe, then pair both budgets."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time


ROOT = Path(os.environ['PROJECT_ROOT'])
PARENT = ROOT / 'results/n069_dl3dv_8x_8000/hinge'
RUN = ROOT / 'results/n070_dl3dv_12x_8000'
PYTHON = ROOT / '.envs/n012/bin/python'
PHASE = Path('train/joint_gen/joint')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    assert read(PARENT / 'completion_audit.json')['passed']
    lock = read(PARENT / 'training_lock.json')
    assert digest(PARENT / 'protocol.json') == lock['protocol_sha']
    assert digest(PARENT / 'train.py') == lock['training_script_sha']
    config = read(PARENT / 'protocol.json')
    assert config['weight_multiplier'] == 8 and config['extra_hinge']
    assert config['steps'] == 8000 and len(config['segments']) == 10
    RUN.mkdir()
    config.update(node='N070', parent=str(PARENT), parent_protocol_sha=lock['protocol_sha'],
                  comparison='12x vs N069 GPU6 8x with extra Hinge; caps 5000/8000',
                  gpu=6, weight_multiplier=12, constant_weight=12 * config['base_constant_weight'])
    slots = dict(config['slots'])
    slots.update({'working.reserve': 256 << 20, 'emergency.reserve': 256 << 20})
    free = shutil.disk_usage(RUN).free
    if free < sum(slots.values()):
        raise OSError('Insufficient filesystem space for output and working reserve')
    allocated = {}
    for name, size in slots.items():
        path = RUN / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            os.posix_fallocate(stream.fileno(), 0, size)
            os.fsync(stream.fileno())
        allocated[name] = path.stat().st_blocks * 512
        assert allocated[name] >= size
    write(RUN / 'storage.json', dict(available_before=free, allocated=allocated,
                                     physical_bytes=sum(allocated.values())))
    for name in ('segments', 'active'):
        (RUN / name).symlink_to((PARENT / name).resolve(), target_is_directory=True)
    shutil.copyfile(PARENT / 'split_lock.json', RUN / 'split_lock.json')
    write(RUN / 'protocol.json', config)
    for name in ('train.py', 'base_audit.py', 'cpu_loss_gate.py'):
        source = (PARENT / name).read_text()
        old = str(PARENT.relative_to(ROOT))
        assert source.count(old) == 1
        code = source.replace(old, str(RUN.relative_to(ROOT))).replace("node='N069'", "node='N070'")
        compile(code, name, 'exec')
        (RUN / name).write_text(code)
    lock.update(training_script_sha=digest(RUN / 'train.py'), protocol_sha=digest(RUN / 'protocol.json'))
    write(RUN / 'training_lock.json', lock)
    subprocess.run([PYTHON, RUN / 'cpu_loss_gate.py'], cwd=ROOT, check=True)
    write(RUN / 'status.json', {'stage': 'waiting_gpu6'})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='6', TORCH_HOME=str(ROOT / '.cache/torch'),
               HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4')
    with (RUN / 'run.log').open('ab') as log:
        job = subprocess.Popen([PYTHON, '-u', Path(__file__).resolve(), 'run'], cwd=ROOT,
                               env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    write(RUN / 'launcher.json', {'pid': job.pid, 'gpu': 6})


def compare():
    metrics = ('psnr', 'ssim', 'lpips')
    report = {}
    for folder, arm in ((PARENT, '8x'), (RUN, '12x')):
        assert read(folder / 'completion_audit.json')['passed']
        result = read(folder / 'train_result.json')
        candidates = read(folder / PHASE / 'progress.json')['candidates']
        splits = result['splits']
        report[arm] = {}
        for cap in (5000, 8000):
            best = min((v for v in candidates if v['step'] <= cap),
                       key=lambda v: (v['validation']['mean']['photo'], v['step']))
            if cap == 5000:
                picked = read(folder / PHASE / 'budget5000.lock.json')['selected_step']
                selected = result['budget5000']['joint_gen']
            else:
                picked = read(folder / PHASE / 'selection.json')['step']
                selected = result['test']['joint_gen']
            assert picked == best['step']
            assert read(folder / PHASE / f'step{cap}.lock.json')['adam_clocks'] == [cap] * 6
            block = {'selected_step': picked, 'validation_photo': best['validation']['mean']['photo']}
            fixed = result['fixed_tests']['joint_gen'][str(cap)]
            for mode, data in (('selected', selected), ('fixed', fixed)):
                rows = {row['name']: row for row in data['rows']}
                assert len(rows) == len(data['rows']) == 290 and set(rows) == set(splits['test'])
                block[mode] = {}
                for name, count in (('old_three_covered', 87), ('newly_covered', 198), ('test', 290)):
                    frames = splits[name]
                    assert len(set(frames)) == len(frames) == count
                    block[mode][name] = {m: statistics.mean(rows[f][m] for f in frames) for m in metrics}
            report[arm][cap] = block
        assert digest(folder / 'split_lock.json') == digest(PARENT / 'split_lock.json')
    delta = {}
    for cap in (5000, 8000):
        delta[cap] = {}
        for mode in ('fixed', 'selected'):
            a, b = (report[arm][cap][mode] for arm in ('12x', '8x'))
            delta[cap][mode] = {g: {m: a[g][m]-b[g][m] for m in metrics} for g in a}
    write(RUN / 'comparison.json', dict(arms=report, difference_12x_minus_8x=delta))


def run():
    while True:
        try:
            state = read(PARENT.parent / 'status.json')['stage']
        except json.JSONDecodeError:
            time.sleep(2)
            continue
        used = int(subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=memory.used',
                                            '--format=csv,noheader,nounits'], text=True))
        if state in ('completed', 'failed') and used < 100:
            break
        time.sleep(20)
    (RUN / 'working.reserve').unlink()
    for script in ('train', 'base_audit'):
        write(RUN / 'status.json', {'stage': script})
        with (RUN / (script + '.log')).open('wb') as log:
            subprocess.run([PYTHON, '-u', RUN / (script + '.py')], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    compare()
    write(RUN / 'status.json', {'stage': 'completed'})
    (RUN / 'emergency.reserve').unlink()


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        try:
            run()
        except Exception as error:
            write(RUN / 'status.json', {'stage': 'failed', 'error': repr(error)})
            raise
    else:
        prepare()
