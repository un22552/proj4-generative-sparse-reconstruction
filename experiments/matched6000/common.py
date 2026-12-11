"""Shared fixed-budget protocol and integrity checks, independent of evaluation."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = Path(os.environ['PROJ4_ROOT'])
ARCHIVE = ROOT / 'results'
SUITE = ARCHIVE / 'n050_CEF_full_eval_20261116'
GUARDED = ARCHIVE / 'part3_guarded_20261122'
PREVIOUS = ARCHIVE / 'dl3dv_brpo_v1_20261122'
sys.path[:0] = [str(GUARDED), str(SUITE / 'runtime'), str(ROOT / 'scripts'),
                str(ROOT / 'vendor/gaussian-splatting')]
FIELDS = {'_xyz':'xyz', '_features_dc':'f_dc', '_features_rest':'f_rest',
          '_opacity':'opacity', '_scaling':'scaling', '_rotation':'rotation'}


def read(path):
    return json.loads(Path(path).read_bytes().rstrip(b'\0\r\n '))


def write(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def frame_hash(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def physical_gpu():
    gpu = subprocess.check_output(['nvidia-smi', '-i', '4', '--query-gpu=uuid',
                                   '--format=csv,noheader'], text=True).strip()
    assert gpu == os.environ['CUDA_VISIBLE_DEVICES']
    return gpu


def archive(scene):
    if scene == 'waymo-405841':
        return ARCHIVE / 'n063_multisegment_20261118'
    return ARCHIVE / 'n064_cross_multisegment_20261118' / scene


def original_segment(scene, segment):
    return (archive(scene) / 'segments' / segment / 'targets.npz').resolve().parent


def generate_schedule(n, design):
    rng = np.random.default_rng(design['seed'])
    steps = design['total']
    def balanced(count):
        return np.concatenate([rng.permutation(count) for _ in range((steps+count-1)//count)])[:steps]
    real, pairs = balanced(n), balanced(47 * len(design['segments']))
    return np.stack([real, pairs//47, 1 + pairs%47], axis=1).astype('<i4')


def prepare(scene):
    folder = OUT / scene
    folder.mkdir(exist_ok=True)
    run = archive(scene)
    design = read(OUT / 'design.json')
    protocol = read(run / 'protocol.json')
    lock = read(run / 'training_lock.json')
    assert sha(run/'protocol.json') == lock['protocol_sha']
    assert sha(run/'split_lock.json') == lock['split_sha']
    assert sha(protocol['source_data']) == protocol['source_data_sha']
    source = protocol['source']
    assert sha(source['model']['path']) == source['model']['sha256']
    with np.load(protocol['source_data']) as a:
        assert a['train_names'].tolist() == source['names']
    assert not set(source['names']).intersection(read(run/'split_lock.json')['test'])
    segments = {}
    for seg in protocol['segments']:
        sid = seg['id']
        z = run/'segments'/sid
        original = original_segment(scene,sid)
        controls = {}
        for mode in (['left','right'] if scene=='waymo-405841' else ['whole']):
            log = read(original/mode/'inference.json')
            assert log['steps']==50 and log['seed']==42 and log['frames']==49
            controls[mode] = dict(file_sha=sha(original/mode/'inference.json'),
                                  seconds=log['seconds_total'],inference_seconds=log['seconds_inference'])
        audit=read(original/'input_audit.json')
        pose_hash=sha(z/'trajectory.npz')
        if 'trajectory_sha' in audit:
            assert pose_hash==audit['trajectory_sha']
        assert sha(z/'targets.npz')==lock['target_sha'][sid]
        assert sha(run/'active'/(sid+'.npz'))==lock['active_sha'][sid]
        segments[sid]=dict(endpoints=seg.get('names', [source['names'][i] for i in seg['pair']]),
                           pose_sha=pose_hash,targets_sha=lock['target_sha'][sid],
                           mask_sha=lock['active_sha'][sid],generator=controls)
    assert list(segments)==design['segments']
    schedule=generate_schedule(len(source['names']),design)
    path=folder/'schedule.npy'
    if not path.exists():
        np.save(path,schedule,allow_pickle=False)
    assert np.array_equal(np.load(path),schedule)
    report=dict(design_sha=sha(OUT/'design.json'), source_sha=source['model']['sha256'],
                archive_training_lock=sha(run/'training_lock.json'),protocol_sha=lock['protocol_sha'],
                split_sha=lock['split_sha'], train_cameras_sha=protocol['source_data_sha'],
                training_rgb=source['train_hash'], segments=segments,schedule_sha=sha(path),
                active_sh=source['model']['active_sh'],learning_rates=protocol['learning_rates'],
                auxiliary_weight=protocol['constant_weight'],training_program_sha=sha(OUT/'train.py'),
                shared_program_sha=sha(Path(__file__)),refresh_program_sha=sha(OUT/'refresh.py'))
    if (folder/'protocol.json').exists():
        assert read(folder/'protocol.json')==report
    else:
        write(folder/'protocol.json',report)
    return report


def png_array(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))
