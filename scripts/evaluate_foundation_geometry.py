"""Evaluation-only train-fitted Sim(3), ATE and held-out camera export.

Never imported by the two reconstruction runners. Reads GT only after a bundle
has been frozen, and never writes GT into its training input folder.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from evaluate_poses import align_centers, camera_centers
from reconstruction_foundation import read, save, digest, calibration


def fit_and_export(estimated,reference,test):
    for poses in (estimated,reference,test):camera_centers(np.linalg.inv(poses)[:,:3,:])
    aligned,s,r,t=align_centers(estimated[:,:3,3],reference[:,:3,3])
    if s<=0:raise ValueError('Invalid similarity scale')
    out=np.repeat(np.eye(4)[None],len(test),axis=0)
    out[:,:3,:3]=r.T@test[:,:3,:3]
    out[:,:3,3]=(test[:,:3,3]-t)@r/s
    errors=np.linalg.norm(aligned-reference[:,:3,3],axis=1)
    rr=(r@estimated[:,:3,:3]).transpose(0,2,1)@reference[:,:3,:3]
    angles=np.rad2deg(np.arccos(np.clip((np.trace(rr,axis1=1,axis2=2)-1)/2,-1,1)))
    return out,dict(scale=s,rotation=r.tolist(),translation=t.tolist(),
                    ate_reference_units=float(np.sqrt(np.mean(errors**2))),
                    rotation_mean_deg=float(angles.mean()),per_frame_center_error=errors.tolist(),
                    per_frame_rotation_deg=angles.tolist(),
                    trajectory_singular_values=np.linalg.svd(estimated[:,:3,3]-estimated[:,:3,3].mean(0),compute_uv=False).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',type=Path,required=True)
    ap.add_argument('--raw-root',type=Path,required=True)
    ap.add_argument('--conventions',type=Path,default=Path(__file__).resolve().parents[1]/'configs/foundation_eval_conventions_v1.json')
    ap.add_argument('--scope',choices=['shared','part2_all'],default='shared')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();m=read(a.bundle/'manifest.json')
    if a.output.resolve()==a.bundle.resolve() or a.bundle.resolve() in a.output.resolve().parents:
        raise ValueError('Evaluation output must be separate from the training bundle')
    if a.output.exists():raise FileExistsError(a.output)
    if a.scope=='part2_all' and m['part']!='option_b':raise ValueError('Dense Part1 has seen additional Part2 holdouts')
    if digest(a.bundle/'geometry.npz')!=m['geometry_sha256']:raise ValueError('Geometry changed')
    with np.load(a.bundle/'geometry.npz',allow_pickle=False) as f:
        names=f['names'].tolist();estimated=f['c2w'];sizes=f['sizes']
    if names!=m['names']:raise ValueError('Bundle frame mismatch')
    tests=m['evaluation_protocol']['shared_midpoint_test' if a.scope=='shared' else 'part2_all_holdout']
    if set(names)&set(tests):raise ValueError('Evaluation overlaps training')
    scene=m['scene'];conv=read(a.conventions)[scene]
    folder=a.raw_root/{'waymo-405841':'405841/FRONT','dl3dv-2':'DL3DV-2','re10k-1':'Re10k-1'}[scene]
    ref={}
    if scene=='waymo-405841':
        for n in names+tests:ref[n]=np.loadtxt(folder/'gt'/Path(n).with_suffix('.txt'))
    else:
        rows={row['image_name']:row for row in read(folder/'cameras.json')}
        for n in names+tests:
            row=rows[n];q=np.asarray(row['cam_quat'],dtype=float)
            if conv['selected_quaternion_layout']=='wxyz':q=np.roll(q,-1)
            elif conv['selected_quaternion_layout']!='xyzw':raise ValueError('Unknown quaternion layout')
            p=np.eye(4);p[:3,:3]=Rotation.from_quat(q).as_matrix();p[:3,3]=row['cam_trans'];ref[n]=p
    if conv['selected_direction']=='w2c':ref={n:np.linalg.inv(p) for n,p in ref.items()}
    elif conv['selected_direction']!='c2w':raise ValueError('Unknown camera direction')
    poses,fit=fit_and_export(estimated,np.array([ref[n] for n in names]),np.array([ref[n] for n in tests]))
    image_dir=folder/('images' if scene=='re10k-1' else 'rgb')
    raw_sizes=[]
    for n in tests:
        with Image.open(image_dir/n) as im:raw_sizes.append(im.size)
    ks,ds=calibration(a.raw_root,scene,tests,raw_sizes)
    if not np.all(sizes==sizes[0]):raise ValueError('Variable image sizes need an explicit evaluation policy')
    w,h=sizes[0]
    for i,(rw,rh) in enumerate(raw_sizes):ks[i,0]*=w/rw;ks[i,1]*=h/rh
    a.output.mkdir(parents=True)
    np.savez(a.output/'evaluation_cameras.npz',names=np.array(tests),poses=poses,K=ks,distortion=ds,width=w,height=h)
    save(a.output/'alignment.json',dict(scene=scene,part=m['part'],scope=a.scope,train_frames=len(names),
         test_frames=len(tests),fit_uses='training poses only',test_rgb_fitted=False,local_gt_correction=False,
         reference_convention=conv,geometry_sha256=m['geometry_sha256'],
         eval_pixel_domain='resized original RGB; renderer must apply recorded distortion',
         units='GT coordinate units; Waymo is metric, other scenes retain supplied scale',**fit))
    print(scene,m['part'],fit['ate_reference_units'],fit['rotation_mean_deg'])


if __name__=='__main__':main()
