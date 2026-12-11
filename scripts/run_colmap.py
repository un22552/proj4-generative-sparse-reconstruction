"""CPU COLMAP initialization without reading any provided camera/pose metadata."""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pycolmap

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(f"Refusing to overwrite {a.output}")
    images = a.source / "images"
    names = sorted(x.name for x in images.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(names) < 3:
        raise ValueError("Need at least 3 input images")
    a.output.mkdir(parents=True)
    database = a.output / "database.db"
    timings = {}
    start = time.perf_counter()
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = a.threads
    extraction.sift.max_num_features = 8192
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    pycolmap.extract_features(database, images, image_names=names,
        camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
        extraction_options=extraction, device=pycolmap.Device.cpu)
    timings["feature_seconds"] = time.perf_counter()-start
    start = time.perf_counter()
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = a.threads
    pycolmap.match_exhaustive(database, matching_options=matching, device=pycolmap.Device.cpu)
    timings["matching_seconds"] = time.perf_counter()-start
    start = time.perf_counter()
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = a.threads
    options.random_seed = 42
    maps = pycolmap.incremental_mapping(database, images, a.output / "maps", options=options)
    timings["mapping_seconds"] = time.perf_counter()-start
    if not maps:
        (a.output / "summary.json").write_text(json.dumps({"status":"failed_no_model", **timings}, indent=2))
        raise RuntimeError("COLMAP did not reconstruct a model; retain logs as failure evidence")
    best = max(maps.values(), key=lambda r: r.num_reg_images())
    scene = a.output / "scene"
    sparse = scene / "sparse/0"
    sparse.mkdir(parents=True)
    best.write(sparse)
    # Keep only images with estimated cameras; never silently claim 100% registration.
    (scene / "images").mkdir()
    registered = sorted(im.name for im in best.images.values() if im.has_pose)
    pose_by_name = {im.name: im.cam_from_world().matrix() for im in best.images.values() if im.has_pose}
    np.savez_compressed(a.output / "poses.npz", names=np.array(registered),
                        extrinsics=np.stack([pose_by_name[name] for name in registered]))
    for name in registered:
        shutil.copy2(images / name, scene / "images" / name)
    summary = {"status": "success", "pycolmap_version": pycolmap.__version__,
               "device": "cpu", "input_images": len(names), "registered_images": len(registered),
               "registered_names": registered, "unregistered_names": sorted(set(names)-set(registered)),
               "points3D": best.num_points3D(), "mean_reprojection_error": best.compute_mean_reprojection_error(),
               "camera_model": "PINHOLE", "shared_camera": True,
               "ground_truth_used": False, "timings": timings}
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
