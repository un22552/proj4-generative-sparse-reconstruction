"""Recompute selected paper scores from the archived per-image records."""

import csv
import json
import math
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results" / "part3"
METRICS = ("psnr", "ssim", "lpips")
POSES = ("train_only_sim3", "fixed_after100")
CACHE_ARMS = ("off", "tea010", "tea015", "tea020")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_frames(rows, key, count):
    names = {row[key] for row in rows}
    if len(rows) != count or len(names) != count:
        raise ValueError(f"Expected {count} distinct frames, found {len(names)} in {len(rows)} rows")
    return names


def verify_waymo():
    with (RESULTS / "waymo_round1.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    validate_frames(rows, "frame", 174)
    print("Waymo Table 4, round 1, 174 views (PSNR / SSIM / LPIPS)")
    for pose, reported in (("direct", ("19.354", "0.6585", "0.4493")),
                           ("after100", ("26.412", "0.8490", "0.3309"))):
        scores = [mean(float(row[f"{pose}_{metric}"]) for row in rows) for metric in METRICS]
        rounded = tuple(f"{x:.{decimals}f}" for x, decimals in zip(scores, (3, 4, 4)))
        if rounded != reported:
            raise ValueError(f"Waymo {pose}: {rounded} differs from Table 4 {reported}")
        print(f"  {pose}: {' / '.join(rounded)}")


def verify_cache():
    summary = read_json(RESULTS / "teacache.json")
    reference = None
    print("DL3DV-2 Appendix C, 290 views per TeaCache arm (PSNR / SSIM / LPIPS)")
    for arm in CACHE_ARMS:
        rows = read_json(RESULTS / "cache" / f"{arm}.json")
        names = validate_frames(rows, "name", 290)
        if reference is None:
            reference = names
        if names != reference:
            raise ValueError(f"Frame IDs differ for {arm}")
        for pose in POSES:
            scores = [mean(row[pose][metric] for row in rows) for metric in METRICS]
            for metric, value in zip(METRICS, scores):
                expected = summary[arm]["means"][pose][metric]
                if not math.isclose(value, expected, abs_tol=1e-7, rel_tol=0):
                    raise ValueError(f"{arm} {pose} {metric}: {value} differs from recorded {expected}")
            print(f"  {arm} {pose}: {' / '.join(f'{x:.6f}' for x in scores)}")


def verify_kitti():
    record = read_json(RESULTS / "kitti07_local.json")
    if record["views"] != 180:
        raise ValueError("KITTI-07 Table 5 expects 180 test views")
    print("KITTI-07 Table 5, shared local poses (PSNR / SSIM / LPIPS)")
    expected = {
        "BRPO_7000": ("17.449", "0.6674", "0.4194"),
        "fixed_camera": ("17.513", "0.6366", "0.3549"),
        "joint_fixed": ("17.581", "0.6450", "0.3510"),
    }
    for arm, reported in expected.items():
        rounded = tuple(f"{record[arm][m]:.{d}f}" for m, d in zip(METRICS, (3, 4, 4)))
        if rounded != reported:
            raise ValueError(f"KITTI-07 {arm}: {rounded} differs from Table 5 {reported}")
        print(f"  {arm}: {' / '.join(rounded)}")


if __name__ == "__main__":
    verify_waymo()
    verify_cache()
    verify_kitti()
