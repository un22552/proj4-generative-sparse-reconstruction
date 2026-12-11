"""Unposed i3dgs runner. No test RGB or supplied cameras enter reconstruction."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--downsampling', type=float, default=1)
    a = p.parse_args()
    source, output = a.source.resolve(), a.output.resolve()
    if not (source / 'images').is_dir():
        p.error('source/images is required')
    if (source / 'sparse').exists():
        p.error('Use an RGB-only source directory without supplied camera poses')
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    import torch
    import numpy as np
    import random
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    record = {'source': str(source), 'ground_truth_used': False,
              'test_rgb_used': False, 'status': 'running', 'seed': 42,
              'note': 'Source must be a prepared training split or explicitly labeled smoke subset.'}
    vendor = ROOT / 'vendor/i3dgs'
    old_cwd = Path.cwd()
    sys.path.insert(0, str(vendor))
    sys.argv = [str(vendor/'train.py'), '-s', str(source), '-m', str(output),
                '--viewer_mode', 'none', '--test_hold', '-1',
                '--downsampling', str(a.downsampling),
                '--da3_model_dir', str(ROOT/'.cache/weights/da3-base')]
    record['argv'] = sys.argv
    try:
        os.chdir(vendor)
        runpy.run_path(str(vendor/'train.py'), run_name='__main__')
        metadata_path = output / 'metadata.json'
        if not metadata_path.exists():
            raise RuntimeError('i3dgs returned without a saved reconstruction')
        metadata = json.loads(metadata_path.read_text())
        record['num_keyframes'] = metadata.get('num keyframes', 0)
        if not record['num_keyframes'] or not (output/'hierarchy.ply').exists():
            raise RuntimeError('No keyframes or no saved Gaussian hierarchy')
        record['status'] = 'success'
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        os.chdir(old_cwd)
        record.update(wall_seconds=time.perf_counter()-start,
                      peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                      peak_torch_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
        (output/'run_summary.json').write_text(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
