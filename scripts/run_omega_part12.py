"""Frozen VGGT-Omega416 camera/depth initialization -> standard COLMAP scene."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

from prepare_part12_server import digest

ROOT = Path(__file__).resolve().parents[1]


def unproject_selected(depth, extrinsics, intrinsics, flat_indices):
    """Unproject pixel-center depth along OpenCV camera Z, returning world XYZ."""
    if depth.ndim == 4:
        depth = depth[..., 0]
    _, height, width = depth.shape
    frame = flat_indices // (height*width)
    pixel = flat_indices % (height*width)
    u, v = pixel % width, pixel // width
    z = depth.reshape(-1)[flat_indices]
    k = intrinsics[frame]
    camera = np.stack([(u-k[:, 0, 2])*z/k[:, 0, 0], (v-k[:, 1, 2])*z/k[:, 1, 1], z], axis=-1)
    e = extrinsics[frame]
    return np.einsum('nji,nj->ni', e[:, :3, :3], camera-e[:, :3, 3])


def main():
    from scipy.spatial.transform import Rotation
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=ROOT/'.cache/weights/vggt-omega-modelscope416/vggt_omega_1b_416_reproduce.pt')
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    names = sorted((a.source/'images').glob('*.png'))
    if len(names) < 3 or (a.source/'sparse').exists():
        raise ValueError('Require RGB-only dense training images')
    sizes = []
    for p in names:
        with Image.open(p) as image:
            sizes.append(image.size)
    if len(set(sizes))!=1 or not .5 <= sizes[0][1]/sizes[0][0] <= 2:
        raise ValueError('Uniform sizes and no aspect crop required for calibrated export')
    weight_hash = digest(a.weights)
    if weight_hash!='e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896':
        raise ValueError('Omega416 reproduction checkpoint SHA256 mismatch')
    import torch
    sys.path.insert(0, str(ROOT/'vendor/vggt-omega'))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = VGGTOmega().eval().cuda()
    state = torch.load(a.weights, map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    images = load_and_preprocess_images([str(p) for p in names], mode='balanced', image_resolution=416).cuda()
    start = time.perf_counter()
    with torch.inference_mode():
        prediction = model(images)
        extrinsics, intrinsics = encoding_to_camera(prediction['pose_enc'], prediction['images'].shape[-2:])
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter()-start
    extrinsics, intrinsics = extrinsics[0].float().cpu().numpy(), intrinsics[0].float().cpu().numpy()
    depth = prediction['depth'][0].float().cpu().numpy().squeeze(-1)
    confidence = prediction['depth_conf'][0].float().cpu().numpy()
    if confidence.ndim==4:
        confidence = confidence.squeeze(-1)
    rgb = (images.permute(0, 2, 3, 1).cpu().numpy()*255).round().clip(0, 255).astype('uint8')
    assert depth.shape==confidence.shape==rgb.shape[:-1]
    assert np.isfinite(extrinsics).all() and np.isfinite(intrinsics).all()
    valid = np.isfinite(depth) & (depth>0) & np.isfinite(confidence)
    if not valid.any():
        raise RuntimeError('No valid Omega depth')
    threshold = float(np.percentile(confidence[valid], 50))
    indices = np.flatnonzero(valid & (confidence>=threshold))
    if len(indices)>100000:
        indices = np.random.default_rng(42).choice(indices, 100000, replace=False)
    xyz = unproject_selected(depth, extrinsics, intrinsics, indices)
    colors = rgb.reshape(-1, 3)[indices]
    assert np.isfinite(xyz).all()
    scene = a.output/'scene'
    sparse = scene/'sparse/0'
    sparse.mkdir(parents=True)
    (scene/'images').mkdir()
    height, width = depth.shape[1:]
    with (sparse/'cameras.txt').open('w') as camera_file, (sparse/'images.txt').open('w') as pose_file:
        camera_file.write('# CAMERA_ID MODEL WIDTH HEIGHT PARAMS\n')
        pose_file.write('# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n')
        for index, (name, e, k) in enumerate(zip(names, extrinsics, intrinsics), 1):
            outw, outh = sizes[index-1]
            output_k = k.copy()
            output_k[0] *= outw/width
            output_k[1] *= outh/height
            camera_file.write(f'{index} PINHOLE {outw} {outh} {output_k[0,0]} {output_k[1,1]} {output_k[0,2]} {output_k[1,2]}\n')
            q = Rotation.from_matrix(e[:3, :3]).as_quat(scalar_first=True)
            values = ' '.join(str(float(x)) for x in np.r_[q, e[:3, 3]])
            pose_file.write(f'{index} {values} {index} {name.name}\n\n')
            shutil.copy2(name, scene/'images'/name.name)
    with (sparse/'points3D.txt').open('w') as stream:
        stream.write('# POINT3D_ID X Y Z R G B ERROR; predicted depth, no BA or tracks\n')
        for index, (p, color) in enumerate(zip(xyz, colors), 1):
            stream.write(f'{index} {p[0]} {p[1]} {p[2]} {color[0]} {color[1]} {color[2]} 0\n')
    np.savez_compressed(a.output/'predictions.npz', extrinsics=extrinsics, intrinsics=intrinsics,
                        depth=depth, confidence=confidence, names=[p.name for p in names])
    record = dict(status='success', method='VGGT-Omega416-Reproduction camera+depth, no BA', input_images=len(names),
        inference_image_size=[width, height], loader_mode='balanced', image_resolution=416,
        export_image_size=list(sizes[0]), initial_points=len(xyz), confidence_percentile=50,
        confidence_threshold=threshold, model_load_seconds=load_seconds, inference_seconds=inference_seconds,
        weights_sha256=weight_hash, ground_truth_used=False, test_rgb_used=False, seed=42,
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        peak_torch_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        peak_torch_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    (a.output/'summary.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__=='__main__':
    main()
