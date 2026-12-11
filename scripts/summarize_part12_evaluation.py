"""Require all twelve evaluations, validate frames, and export scores without GPU work."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--roles', nargs='+', default=['colmap', 'vggt', 'i3dgs_dense', 'i3dgs_sparse'])
    a = ap.parse_args()
    records, rows, sources = [], [], []
    for role in a.roles:
        for scene in ['dl3dv-2', 're10k-1', 'waymo-405841']:
            path = a.output/role/scene/'summary.json'
            record = json.loads(path.read_text())
            assert record['status'] == 'success', str(path)
            protocol, frames = record['protocol'], record['rows']
            assert [r['name'] for r in frames] == protocol['test_names']
            assert not set(protocol['test_names']) & set(protocol['alignment_fit_names'])
            for metric in ['psnr', 'ssim', 'lpips']:
                assert abs(mean(r[metric] for r in frames)-record['mean'][metric]) < 1e-10
            pose = protocol['pose_metrics']
            rows.append(dict(role=role, scene=scene, test_frames=len(frames), **record['mean'],
                             ate_rmse=pose['ate_rmse'], rotation_mean_deg=pose['rotation_mean_deg'],
                             registered=protocol['registered'], input_frames=protocol['input_frames'],
                             registration_coverage=protocol['registration_coverage'], gt_units=protocol['gt_units']))
            records.append(record)
            sources.append(dict(path=path.relative_to(a.output).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    scope = ('3 Omega416 reproduction scenes; earlier four arms archived separately' if a.roles==['vggt_omega']
             else '12 completed reconstruction arms; VGGT-Omega still outstanding')
    report = dict(status='all_%d_success'%len(rows), scope=scope,
                  rows=rows, source_summaries=sources,
                  protocol='fixed midpoint holdout v1, train-only Sim3, GT test intrinsics, full-frame float RGB, frozen final model',
                  limitations=['ATE is on each method registered training subset; compare with coverage',
                               'Course GT translation units differ between datasets; do not average ATE across scenes',
                               'i3dgs checkpoint omits learned exposure; identity exposure used',
                               'Only final 30000-step standard 3DGS checkpoint available; no heldout convergence curve',
                               *(['Earlier four arms are archived in reports/part12_evaluation_20261104'] if a.roles==['vggt_omega']
                                 else ['Omega required arm has not run; this is not completion of every Part 1 requirement'])])
    (a.output/'aggregate.json').write_bytes((json.dumps(report, indent=2)+'\n').encode('utf-8'))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    (a.output/'summary.csv').write_bytes(stream.getvalue().encode('utf-8'))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
