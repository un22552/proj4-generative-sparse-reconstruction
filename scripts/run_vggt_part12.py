"""VGGT camera/depth initialization with COLMAP-text export for standard 3DGS.

Runs only the camera and depth heads, as in upstream's no-BA initialization.
Intrinsics are rescaled from inference coordinates back to original image sizes.
This course wrapper supports uniform-size landscape/square inputs only, avoiding
the upstream loader's portrait crop and heterogeneous-image padding cases.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from prepare_part12_server import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/vggt"))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / ".cache/weights/vggt-1b.pt")
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--confidence-percentile", type=float, default=50)
    parser.add_argument("--inference-width", type=int, default=336,
                        help="Fixed across all dense scenes; divisible by patch size 14")
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(f"Refusing to overwrite {a.output}")
    if not 0 <= a.confidence_percentile < 100 or a.max_points < 1:
        parser.error("invalid point filter")
    if a.inference_width < 112 or a.inference_width % 14:
        parser.error("inference width must be a multiple of 14 and at least 112")
    names = sorted(p for p in (a.source / "images").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not names:
        raise ValueError("No input images")
    source_sizes = []
    for source in names:
        with Image.open(source) as im:
            source_sizes.append(im.size)
    if len(set(source_sizes)) != 1 or source_sizes[0][1] > source_sizes[0][0]:
        raise ValueError("Use uniform landscape/square images; portrait crop needs an explicit inverse transform")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this local experiment")
    weights_spec = json.loads((ROOT / "configs/sources.json").read_text())["vggt_weights"]
    weights_hash = digest(a.weights)
    if weights_hash != weights_spec["sha256"]:
        raise ValueError("Checkpoint SHA256 does not match pinned official VGGT weights")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # Move model to GPU before mapping the checkpoint to avoid two CPU copies.
    model = VGGT(enable_point=False, enable_track=False).eval().cuda()
    state = torch.load(a.weights, map_location="cpu", mmap=True, weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith(("point_head.", "track_head."))}
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    images = load_and_preprocess_images([str(p) for p in names], mode="crop").cuda()
    target_height = max(14, round(images.shape[-2] * a.inference_width / images.shape[-1] / 14) * 14)
    images = torch.nn.functional.interpolate(images, size=(target_height,a.inference_width), mode='bilinear', align_corners=False)
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = model(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    torch.cuda.synchronize()
    infer_seconds = time.perf_counter()-start
    extrinsics = extrinsics[0].float().cpu().numpy()
    intrinsics = intrinsics[0].float().cpu().numpy()
    depth = predictions["depth"][0].float().cpu().numpy()
    confidence = predictions["depth_conf"][0].float().cpu().numpy()
    rgb = (images.permute(0, 2, 3, 1).cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
    xyz = unproject_depth_map_to_point_map(depth, extrinsics, intrinsics)
    valid = np.isfinite(xyz).all(-1) & np.isfinite(confidence) & (depth[...,0] > 0)
    if not valid.any():
        raise RuntimeError("No finite positive-depth predictions")
    threshold = float(np.percentile(confidence[valid], a.confidence_percentile))
    keep = np.flatnonzero(valid & (confidence >= threshold))
    if len(keep) > a.max_points:
        keep = np.random.default_rng(42).choice(keep, a.max_points, replace=False)
    points, colors = xyz.reshape(-1,3)[keep], rgb.reshape(-1,3)[keep]
    scene = a.output / "scene"
    sparse = scene / "sparse/0"
    sparse.mkdir(parents=True)
    (scene / "images").mkdir()
    height, width = rgb.shape[1:3]
    with (sparse / "cameras.txt").open("w") as cameras, (sparse / "images.txt").open("w") as poses:
        cameras.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS\n")
        poses.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for idx, (source, k, e, color) in enumerate(zip(names, intrinsics, extrinsics, rgb), start=1):
            output_name = source.stem + ".png"
            with Image.open(source) as original:
                out_width,out_height = original.size
                original.convert("RGB").save(scene / "images" / output_name)
            output_k = k.copy()
            output_k[0,:] *= out_width/width
            output_k[1,:] *= out_height/height
            cameras.write(f"{idx} PINHOLE {out_width} {out_height} {output_k[0,0]} {output_k[1,1]} {output_k[0,2]} {output_k[1,2]}\n")
            q = Rotation.from_matrix(e[:3,:3]).as_quat(scalar_first=True)
            values = " ".join(str(float(x)) for x in np.r_[q,e[:3,3]])
            poses.write(f"{idx} {values} {idx} {output_name}\n\n")
    with (sparse / "points3D.txt").open("w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR (depth initialization; no multi-view tracks)\n")
        for idx, (point, color) in enumerate(zip(points, colors), start=1):
            f.write(f"{idx} {point[0]} {point[1]} {point[2]} {color[0]} {color[1]} {color[2]} 0\n")
    np.savez_compressed(a.output / "predictions.npz", extrinsics=extrinsics, intrinsics=intrinsics,
                        depth=depth, confidence=confidence, names=np.array([p.name for p in names]))
    record = {"method":"VGGT-1B camera+depth, no BA", "input_images":len(names),
              "ground_truth_used":False, "inference_image_size":[width,height],
              "export_image_size":list(source_sizes[0]), "initial_points":len(points),
              "confidence_percentile":a.confidence_percentile, "confidence_threshold":threshold,
              "model_load_seconds":load_seconds, "inference_seconds":infer_seconds,
              "peak_torch_allocated_GiB":torch.cuda.max_memory_allocated()/2**30,
              "peak_torch_reserved_GiB":torch.cuda.max_memory_reserved()/2**30,
              "torch":torch.__version__, "cuda":torch.version.cuda,
              "gpu":torch.cuda.get_device_name(), "seed":42,
              "weights_sha256":weights_hash,
              "scope":"dense training initialization; held-out rendering evaluation pending"}
    (a.output / "summary.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record,indent=2))

if __name__ == "__main__":
    main()
