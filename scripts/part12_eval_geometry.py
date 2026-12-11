"""Evaluation-only camera geometry. Reconstruction never imports GT through this file."""
import json
import re
import sys
from pathlib import Path

import numpy as np

from evaluate_poses import align_centers

ROOT = Path(__file__).resolve().parents[1]
SCENES = ['dl3dv-2', 're10k-1', 'waymo-405841']
ROLES = ['colmap', 'vggt', 'i3dgs_dense', 'i3dgs_sparse']


def read_estimate(role, scene):
    sys.path.insert(0, str(ROOT / 'vendor/i3dgs/dataloaders'))
    from read_write_model import read_model, qvec2rotmat
    experiment = 'part12_omega_20261104' if role == 'vggt_omega' else 'part12_20261103'
    folder = ROOT / 'results' / experiment / role / scene
    if role.startswith('i3dgs') and scene == 'waymo-405841':
        folder = folder.with_name(scene + '_megaloc_retry')
    sparse = folder / ('initialization/scene/sparse/0' if role in ['colmap', 'vggt', 'vggt_omega'] else 'sparse/0')
    cameras, images, _ = read_model(str(sparse))
    poses = {}
    for image in sorted(images.values(), key=lambda x: x.name):
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(image.qvec)
        w2c[:3, 3] = image.tvec
        assert image.name not in poses
        poses[image.name] = np.linalg.inv(w2c)
    return folder, cameras, poses


def load_gt(scene, direction='c2w', layout='xyzw'):
    """All returned poses are OpenCV c2w; intrinsics are raw-image pixel units."""
    from PIL import Image
    raw = ROOT / 'data/part12_raw_20261103' / {
        'dl3dv-2': 'DL3DV-2', 're10k-1': 'Re10k-1', 'waymo-405841': '405841/FRONT'}[scene]
    image_dir = raw / ('rgb' if scene != 're10k-1' else 'images')
    poses, intrinsics, distortion, sizes = {}, {}, {}, {}
    if scene == 'waymo-405841':
        for path in sorted((raw / 'gt').glob('*.txt')):
            name = path.stem + '.png'
            poses[name] = np.loadtxt(path)
            text = (raw / 'calib' / path.name).read_text()
            values = {k: float(v) for k, v in re.findall(r'\b(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+\deE.]+)', text)}
            intrinsics[name] = np.array([[values['fx'], 0, values['cx']], [0, values['fy'], values['cy']], [0, 0, 1.]])
            distortion[name] = np.array([values[k] for k in ['k1', 'k2', 'p1', 'p2', 'k3']])
            with Image.open(image_dir / name) as image:
                sizes[name] = image.size
    else:
        sys.path.insert(0, str(ROOT / 'vendor/i3dgs/dataloaders'))
        from read_write_model import qvec2rotmat
        for row in json.loads((raw / 'cameras.json').read_text()):
            name = row['image_name']
            q = np.array(row['cam_quat'], dtype=np.float64)
            if layout == 'xyzw':
                q = q[[3, 0, 1, 2]]
            q /= np.linalg.norm(q)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = qvec2rotmat(q), row['cam_trans']
            poses[name] = pose
            with Image.open(image_dir / name) as image:
                w, h = sizes[name] = image.size
            intrinsics[name] = np.array([[row['fx']*w, 0, row['cx']*w], [0, row['fy']*h, row['cy']*h], [0, 0, 1.]])
            distortion[name] = np.zeros(5)
    if direction == 'w2c':
        poses = {name: np.linalg.inv(pose) for name, pose in poses.items()}
    for pose in poses.values():
        assert np.isfinite(pose).all() and np.allclose(pose[3], [0, 0, 0, 1])
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        assert np.linalg.det(pose[:3, :3]) > .999
    return poses, intrinsics, distortion, sizes, image_dir


def fit_poses(estimated, reference):
    x, y = np.asarray(estimated), np.asarray(reference)
    aligned, scale, rotation, translation = align_centers(x[:, :3, 3], y[:, :3, 3])
    if scale <= 0:
        raise ValueError('Non-positive similarity scale')
    errors = np.linalg.norm(aligned - y[:, :3, 3], axis=1)
    residual = (rotation @ x[:, :3, :3]).transpose(0, 2, 1) @ y[:, :3, :3]
    angles = np.rad2deg(np.arccos(np.clip((np.trace(residual, axis1=1, axis2=2)-1)/2, -1, 1)))
    return dict(scale=scale, rotation=rotation.tolist(), translation=translation.tolist(),
                ate_rmse=float(np.sqrt(np.mean(errors**2))), ate_median=float(np.median(errors)),
                rotation_mean_deg=float(angles.mean()), rotation_median_deg=float(np.median(angles)),
                per_frame_center_error=errors.tolist(), per_frame_rotation_deg=angles.tolist(),
                centered_trajectory_singular_values=np.linalg.svd(x[:, :3, 3]-x[:, :3, 3].mean(0), compute_uv=False).tolist())


def gt_to_estimated(pose, fit):
    """Invert the train-only estimate->GT similarity; preserve camera rotation scale."""
    r, t, s = np.array(fit['rotation']), np.array(fit['translation']), fit['scale']
    out = np.eye(4)
    out[:3, :3] = r.T @ pose[:3, :3]
    out[:3, 3] = r.T @ (pose[:3, 3] - t) / s
    return out


def validate_split(split, estimated_names, setting):
    dense, sparse, test = map(set, [split['dense_train'], split['sparse_train'], split['test']])
    expected = dense if setting == 'dense' else sparse
    if dense & test or not sparse <= dense or len(test) != len(split['test']):
        raise ValueError('Invalid train/test partition')
    if not set(estimated_names) <= expected or set(estimated_names) & test:
        raise ValueError('Estimated cameras include frames outside the training partition')
    if len(estimated_names) < 3:
        raise ValueError('At least three registered cameras required')
    return expected


def prepare(output, roles=None, scenes=None, exist_ok=False):
    """Lock dataset conventions against COLMAP TRAIN poses, then prepare all methods."""
    output.mkdir(parents=True, exist_ok=exist_ok)
    for scene in (scenes or SCENES):
        split_path = ROOT / 'configs/splits' / (scene + '.json')
        split = json.loads(split_path.read_text())
        _, _, colmap = read_estimate('colmap', scene)
        names = sorted(colmap)
        validate_split(split, names, 'dense')
        candidates = []
        for direction in ['c2w', 'w2c']:
            for layout in (['xyzw', 'wxyz'] if scene != 'waymo-405841' else ['matrix']):
                gt, _, _, _, _ = load_gt(scene, direction, layout)
                fit = fit_poses([colmap[n] for n in names], [gt[n] for n in names])
                candidates.append(dict(direction=direction, layout=layout, **fit))
        selected = min(candidates, key=lambda c: c['rotation_mean_deg'])
        if selected['rotation_mean_deg'] > 10:
            raise RuntimeError('Course GT convention unresolved against COLMAP training cameras')
        gt, ks, ds, sizes, image_dir = load_gt(scene, selected['direction'], selected['layout'])
        audit = dict(scene=scene, selected_direction=selected['direction'], selected_quaternion_layout=selected['layout'],
                     selection_uses='COLMAP registered TRAIN frames only; frozen for all methods',
                     fit_names=names, candidates=candidates)
        (output / (scene + '_convention.json')).write_text(json.dumps(audit, indent=2)+'\n')
        for role in (roles or ROLES):
            folder, cameras, estimated = read_estimate(role, scene)
            names = sorted(estimated)
            setting = 'sparse' if role == 'i3dgs_sparse' else 'dense'
            expected = validate_split(split, names, setting)
            fit = fit_poses([estimated[n] for n in names], [gt[n] for n in names])
            dest = output / role / scene
            dest.mkdir(parents=True)
            w, h = sizes[split['test'][0]]
            factor = min(1., 1024 / max(w, h))
            width, height = round(w*factor), round(h*factor)
            poses = np.array([gt_to_estimated(gt[n], fit) for n in split['test']])
            k_test = []
            for name in split['test']:
                assert sizes[name] == (w, h)
                k = ks[name].copy()
                k[0] *= width / w
                k[1] *= height / h
                k_test.append(k)
            np.savez(dest / 'evaluation_cameras.npz', names=split['test'], poses=poses, K=np.array(k_test),
                     distortion=np.array([ds[n] for n in split['test']]), width=width, height=height)
            record = dict(role=role, scene=scene, reconstruction=str(folder), image_dir=str(image_dir),
                          split_file=str(split_path), setting=setting, test_names=split['test'],
                          resolution=[width, height], registered=len(names), input_frames=len(expected),
                          registration_coverage=len(names)/len(expected), registered_names=names,
                          omitted_input_names=sorted(expected-set(names)), alignment_fit_names=names,
                          alignment='estimate to GT: Umeyama Sim3 on registered TRAIN centers; inverse applied to heldout cameras',
                          gt_units='supplied course GT translation units; no cross-dataset averaging of ATE',
                          pose_metric_scope='registered training cameras only; no heldout pose estimates exist',
                          gt_convention_audit='../../'+scene+'_convention.json', pose_metrics=fit,
                          evaluation='frozen final model; all fixed midpoint heldout frames; GT intrinsics; no test pose/exposure fitting',
                          limitations=['i3dgs serialized checkpoint does not preserve learned exposure matrices; evaluation uses identity exposure',
                                       'PSNR includes estimated geometry/calibration and global alignment errors',
                                       'ATE on registered subset does not measure missing frames'],
                          status='prepared')
            (dest / 'protocol.json').write_text(json.dumps(record, indent=2)+'\n')
            print('PREPARED',role,scene,'registered',len(names),'/',len(expected),'ATE',fit['ate_rmse'],flush=True)
