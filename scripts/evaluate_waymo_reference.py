"""Compare frozen optical-camera trajectories under two explicit references.

Evaluation only: no training-camera export, no pose optimization, no reference
selection by ATE. The calibration-aware reference remains conditional on the
unavailable S3PO package exporter convention and timestamp provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_poses import align_centers, camera_centers


WAYMO_TO_OPENCV = np.array([[0., -1, 0, 0], [0, 0, -1, 0],
                            [1, 0, 0, 0], [0, 0, 0, 1]])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_composition(path):
    line = next(x for x in Path(path).read_text().splitlines()
                if x.startswith('Tr_velo_to_cam:'))
    e = np.eye(4)
    e[:3] = np.fromstring(line.split(':', 1)[1], sep=' ').reshape(3, 4)
    validate_poses(e[None])
    # Assumptions: E=T_cameraWaymo_vehicle, G=T_world_vehicle @ B^-1.
    # Then C=T_world_vehicle @ E^-1 @ B^-1 = G @ B @ E^-1 @ B^-1.
    return WAYMO_TO_OPENCV @ np.linalg.inv(e) @ WAYMO_TO_OPENCV.T


def validate_poses(poses):
    p = np.asarray(poses, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (4, 4) or not np.isfinite(p).all():
        raise ValueError('Expected finite Nx4x4 poses')
    if not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous bottom row')
    camera_centers(np.linalg.inv(p)[:, :3])


def audit_package(root):
    files = sorted((root/'gt').glob('*.txt'))
    expected = [f'{i:06d}.txt' for i in range(199)]
    if [p.name for p in files] != expected:
        raise ValueError('Expected original 199-frame package, without silent truncation')
    g = np.array([np.loadtxt(p) for p in files])
    old = np.array([np.loadtxt(root/'gt_old'/p.name) for p in files])
    validate_poses(g); validate_poses(old)
    delta = old[:, :3, 3] - g[:, :3, 3]
    calibration_hashes = [sha(root/'calib'/p.name) for p in files]
    if len(set(calibration_hashes)) != 1:
        raise ValueError('Per-frame calibration differs: fixed-extrinsic protocol invalid')
    return dict(frames=len(files), first=files[0].name, last=files[-1].name,
                gt_old_rotation_max_abs_difference=float(np.max(np.abs(g[:, :3, :3]-old[:, :3, :3]))),
                gt_old_minus_gt_translation=delta[0].tolist(),
                translation_constant_max_abs_residual=float(np.max(np.abs(delta-delta[0]))),
                calibration_unique_contents=len(set(calibration_hashes)),
                rotation_orthogonality_max=float(np.max(np.abs(g[:, :3, :3].transpose(0,2,1)@g[:, :3, :3]-np.eye(3)))),
                bottom_row_max_abs_difference=float(np.max(np.abs(g[:, 3]-[0,0,0,1]))),
                file_sha256={str(Path(folder)/p.name):sha(root/folder/p.name)
                             for folder in ['gt', 'gt_old', 'calib'] for p in files})


def load_trajectory(path, names):
    with np.load(path, allow_pickle=False) as d:
        supplied = d['names'].astype(str).tolist()
        if len(supplied) != len(set(supplied)) or set(supplied) != set(names):
            raise ValueError(f'Exact frame set required: {path}')
        p = d['poses'].astype(float)
    if len(p) != len(supplied):
        raise ValueError('Pose count does not match names')
    validate_poses(p)
    return p[[supplied.index(n) for n in names]]


def angles(rotations):
    return np.degrees(np.arccos(np.clip(
        (np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def metrics(estimated, reference, names):
    validate_poses(estimated)
    validate_poses(reference)
    if len(estimated) != len(reference) or len(names) != len(reference):
        raise ValueError('Mismatched frame count')
    xyz, s, r, t = align_centers(estimated[:, :3, 3], reference[:, :3, 3])
    if s <= 0:
        raise ValueError('Nonpositive similarity scale')
    aligned = estimated.copy()
    aligned[:, :3, :3] = r @ estimated[:, :3, :3]
    aligned[:, :3, 3] = xyz
    center = np.linalg.norm(xyz - reference[:, :3, 3], axis=1)
    rot = angles(aligned[:, :3, :3].transpose(0, 2, 1) @ reference[:, :3, :3])
    er = np.linalg.inv(aligned[:-1]) @ aligned[1:]
    gr = np.linalg.inv(reference[:-1]) @ reference[1:]
    delta = np.linalg.inv(gr) @ er
    rpe_t = np.linalg.norm(delta[:, :3, 3], axis=1)
    rpe_r = angles(delta[:, :3, :3])
    lengths_e = np.linalg.norm(er[:, :3, 3], axis=1)
    lengths_g = np.linalg.norm(gr[:, :3, 3], axis=1)
    return dict(ate_rmse_m=float(np.sqrt(np.mean(center**2))),
                rotation_mean_deg=float(rot.mean()),
                adjacent_rpe_translation_rmse_m=float(np.sqrt(np.mean(rpe_t**2))),
                adjacent_rpe_rotation_mean_deg=float(rpe_r.mean()),
                scale=s, alignment_rotation=r.tolist(), alignment_translation=t.tolist(),
                per_frame=[dict(name=n, center_error_m=float(c), rotation_deg=float(a))
                           for n, c, a in zip(names, center, rot)],
                per_pair=[dict(a=names[i], b=names[i+1], rpe_translation_m=float(rpe_t[i]),
                               rpe_rotation_deg=float(rpe_r[i]),
                               reference_baseline_m=float(lengths_g[i]),
                               aligned_estimated_baseline_m=float(lengths_e[i]),
                               baseline_ratio=float(lengths_e[i]/lengths_g[i]) if lengths_g[i]>1e-9 else None)
                          for i in range(len(names)-1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', type=Path, default=Path('configs/waymo_reference_audit_v2.json'))
    ap.add_argument('--raw', type=Path, default=Path('data/raw/405841/FRONT'))
    ap.add_argument('--output', type=Path, default=Path('reports/waymo_reference_20261111/comparison.json'))
    a = ap.parse_args()
    package_audit = audit_package(a.raw)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    names = protocol['names']
    raw = np.array([np.loadtxt(a.raw/'gt'/Path(n).with_suffix('.txt')) for n in names])
    validate_poses(raw)
    d = calibration_composition(a.raw/'calib/000000.txt')
    refs = dict(packaged_compatibility=raw, calibration_aware_conditional=raw @ d)
    result = dict(protocol=protocol, protocol_sha256=sha(a.protocol),
                  train_reference_matrix_sha256=hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest(),
                  calibration_sha256=sha(a.raw/'calib/000000.txt'),
                  gt_sha256={n:sha(a.raw/'gt'/Path(n).with_suffix('.txt')) for n in names},
                  reference_composition=d.tolist(), training_started=False,
                  official_gt_replaced=False, training_cameras_exported=False, methods={})
    for label, path in protocol['trajectories'].items():
        est = load_trajectory(path, names)
        result['methods'][label] = dict(trajectory=path, trajectory_sha256=sha(path),
                                       references={k:metrics(est, ref, names) for k, ref in refs.items()})
    a.output.parent.mkdir(exist_ok=True, parents=True)
    (a.output.parent/'package_audit.json').write_text(json.dumps(package_audit, indent=2)+'\n', encoding='utf-8')
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for label, item in result['methods'].items():
        print(label, [(k, round(v['ate_rmse_m'], 6), round(v['rotation_mean_deg'], 4))
                      for k, v in item['references'].items()])


if __name__ == '__main__':
    main()
