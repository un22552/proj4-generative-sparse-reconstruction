"""Matched-frame ATE with explicit monocular Sim(3) alignment.

Input NPZ: names [N] and extrinsics [N,3,4] (OpenCV world-to-camera).
The caller must validate the dataset's GT convention before converting to NPZ.
Ground truth is used only here, never for reconstruction initialization.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def camera_centers(extrinsics):
    e = np.asarray(extrinsics, dtype=np.float64)
    if e.ndim != 3 or e.shape[1:] != (3,4) or not np.isfinite(e).all():
        raise ValueError("extrinsics must be finite Nx3x4 world-to-camera matrices")
    r = e[:,:,:3]
    if not np.allclose(r @ r.transpose(0,2,1), np.eye(3), atol=1e-3):
        raise ValueError("camera rotations are not orthonormal")
    if not np.allclose(np.linalg.det(r), 1, atol=1e-3):
        raise ValueError("camera rotations must have determinant +1")
    return -np.einsum("nji,nj->ni",r,e[:,:,3])

def align_centers(estimated, reference, with_scale=True):
    x, y = np.asarray(estimated,dtype=np.float64), np.asarray(reference,dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError("alignment requires at least three matched 3D centers")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite centers")
    xc, yc = x-x.mean(0), y-y.mean(0)
    variance = np.sum(xc*xc)/len(x)
    if variance < 1e-12 or np.sum(yc*yc) < 1e-12:
        raise ValueError("zero-baseline trajectory cannot be aligned")
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    correction = np.ones(3)
    correction[-1] = 1 if np.linalg.det(u @ vt) >= 0 else -1
    rotation = u @ np.diag(correction) @ vt
    scale = float(np.sum(singular*correction)/variance) if with_scale else 1.0
    translation = y.mean(0)-scale*rotation @ x.mean(0)
    aligned = scale*(x @ rotation.T)+translation
    return aligned, scale, rotation, translation

def load(path):
    with np.load(path,allow_pickle=False) as d:
        names = d["names"].astype(str).tolist()
        centers = camera_centers(d["extrinsics"])
    if len(set(names)) != len(names) or len(names) != len(centers):
        raise ValueError("names must be unique and match pose count")
    return dict(zip(names,centers))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--estimated",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--alignment",choices=["sim3","se3"],default="sim3")
    p.add_argument("--gt-units",default="unspecified")
    a=p.parse_args()
    estimate,reference=load(a.estimated),load(a.reference)
    names=sorted(estimate.keys() & reference.keys())
    x,y=np.array([estimate[k] for k in names]),np.array([reference[k] for k in names])
    aligned,scale,rotation,translation=align_centers(x,y,a.alignment=="sim3")
    errors=np.linalg.norm(aligned-y,axis=1)
    record={"alignment":a.alignment,"ate_rmse":float(np.sqrt(np.mean(errors**2))),
            "ate_median":float(np.median(errors)),"gt_units":a.gt_units,
            "matched_frames":len(names),"estimated_frames":len(estimate),
            "reference_frames":len(reference),"reference_coverage":len(names)/len(reference),
            "scale":scale,"rotation":rotation.tolist(),"translation":translation.tolist(),
            "per_frame_errors":dict(zip(names,errors.tolist()))}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in record.items() if k!="per_frame_errors"},indent=2))

if __name__=="__main__":
    main()
