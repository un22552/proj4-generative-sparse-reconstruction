"""CPU preparation and validation for Part 1 Omega / Part 2 S3PO.

No torch imports, GT extrinsic export, diffusion or automatic training.
Run from any directory; --root resolves all project-relative paths.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image

SCENES = ('waymo-405841', 'dl3dv-2', 're10k-1')
OMEGA_SHA = 'e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def link_or_copy(source,target):
    try:
        os.link(source,target)
    except OSError as e:
        if isinstance(e,FileExistsError):raise
        # Windows sandbox and cross-device exports may disallow hard links.
        shutil.copyfile(source,target)


def check_names(names):
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate frame list')
    if any(Path(n).name != n or '/' in n or '\\' in n or n in ('.', '..') for n in names):
        raise ValueError('Unsafe frame name')


def split_protocol(root, scene):
    p = root/'configs/splits'/f'{scene}.json'
    d = read(p)
    for key in ('dense_train', 'sparse_train', 'test'):
        check_names(d[key])
    dense, sparse, test = (set(d[k]) for k in ('dense_train','sparse_train','test'))
    if dense & test or not sparse <= dense:
        raise ValueError('Train/test contamination in split')
    return d, {'split_sha256': digest(p), 'protocol': d['protocol'],
               'shared_midpoint_test': d['test'],
               'part2_all_holdout': sorted((dense | test)-sparse),
               'note': 'Project split, not BRPO official protocol. Dense Part1 sees some Part2 holdouts; compare parts only on shared_midpoint_test.'}


def calibration(raw, scene, names, sizes):
    """Extract only training intrinsics. Never copy cam_trans/cam_quat to inputs."""
    matrices, distortions = [], []
    folder = raw / {'waymo-405841':'405841/FRONT','dl3dv-2':'DL3DV-2','re10k-1':'Re10k-1'}[scene]
    if scene != 'waymo-405841':
        rows = read(folder/'cameras.json')
        lookup = {r['image_name']: r for r in rows}
    for n, (w,h) in zip(names, sizes):
        if scene == 'waymo-405841':
            text = (folder/'calib'/Path(n).with_suffix('.txt')).read_text()
            v = {k: float(x) for k,x in re.findall(r'\b(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+\deE.]+)', text)}
            matrices.append([[v['fx'],0,v['cx']],[0,v['fy'],v['cy']],[0,0,1]])
            distortions.append([v[k] for k in ('k1','k2','p1','p2','k3')])
        else:
            v = lookup[n]
            matrices.append([[v['fx']*w,0,v['cx']*w],[0,v['fy']*h,v['cy']*h],[0,0,1]])
            distortions.append([0]*5)
    return np.asarray(matrices), np.asarray(distortions)


def prepare(root, scene, raw, output, defer_rectification=False):
    split, protocol = split_protocol(root, scene)
    if output.exists():
        raise FileExistsError(output)
    source = raw / Path(split['image_dir']).relative_to('data/raw')
    names = split['dense_train']
    if not all((source/n).is_file() for n in names):
        raise ValueError(f'Missing dense training images: {source}')
    sizes = []
    for n in names:
        with Image.open(source/n) as im:
            sizes.append(im.size)
    if len(set(sizes)) != 1:
        raise ValueError('This version requires a uniform source image size')
    w,h = sizes[0]
    factor = min(1,1024/max(w,h)); size = (round(w*factor),round(h*factor))
    sparse_names = split['sparse_train']
    ks, ds = calibration(raw, scene, sparse_names, [sizes[0]]*len(sparse_names))
    ks[:,0] *= size[0]/w; ks[:,1] *= size[1]/h
    if not np.allclose(ks,ks[0],rtol=1e-6,atol=1e-4) or not np.allclose(ds,ds[0]):
        raise ValueError('Per-frame intrinsics vary: explicit rectification design required')
    for part in ('omega','option_b'):
        (output/part/'images').mkdir(parents=True)
    records = []
    needs_remap=bool(np.any(ds[0]))
    if needs_remap and not defer_rectification:
        import cv2
        mapx,mapy = cv2.initUndistortRectifyMap(ks[0],ds[0],np.eye(3),ks[0],size,cv2.CV_32FC1)
    for n in names:
        target = output/'omega/images'/n
        with Image.open(source/n) as im:
            rgb = im.convert('RGB').resize(size,Image.Resampling.LANCZOS)
            rgb.save(target)
            if n in sparse_names:
                dest = output/'option_b/images'/n
                if needs_remap and not defer_rectification:
                    Image.fromarray(cv2.remap(np.asarray(rgb),mapx,mapy,cv2.INTER_LINEAR)).save(dest)
                else:
                    link_or_copy(target,dest)
        records.append({'name':n,'raw_sha256':digest(source/n),'prepared_sha256':digest(target)})
    for part, frame_names in [('omega',names),('option_b',sparse_names)]:
        item = dict(schema=1,scene=scene,part=part,names=frame_names,width=size[0],height=size[1],
                    training_rgb_only=True,gt_extrinsics_used=False,
                    input_domain='resized_source_rgb' if part=='omega' or (needs_remap and defer_rectification) else 'rectified_pinhole_rgb',
                    image_sha256={n:digest(output/part/'images'/n) for n in frame_names})
        if part=='option_b':
            item.update(K=ks[0].tolist(),distortion=ds[0].tolist() if needs_remap and defer_rectification else [0]*5,
                        source_distortion=ds[0].tolist(),rectified_once=not(needs_remap and defer_rectification))
        save(output/part/'manifest.json',item)
    save(output/'protocol.json',protocol)
    save(output/'provenance.json',dict(raw_source=str(source),files=records,
         transform='RGB -> PIL LANCZOS max_side1024. Omega preserves historical raw RGB domain.',
         option_b_rectification_deferred=needs_remap and defer_rectification))
    print(json.dumps({'prepared':scene,'dense':len(names),'sparse':len(sparse_names),'size':size}))


def rectify(inputs,output):
    """Create a distinct rectified bundle; never modify hard-linked Omega RGB."""
    import cv2
    m=verify_inputs(inputs)
    if m['part']!='option_b' or m.get('rectified_once'):
        raise ValueError('Only unrectified OptionB inputs may be rectified')
    if output.exists():raise FileExistsError(output)
    size=(m['width'],m['height']);k=np.asarray(m['K']);d=np.asarray(m['distortion'])
    mapx,mapy=cv2.initUndistortRectifyMap(k,d,np.eye(3),k,size,cv2.CV_32FC1)
    (output/'images').mkdir(parents=True)
    for n in m['names']:
        with Image.open(inputs/'images'/n) as im:
            Image.fromarray(cv2.remap(np.asarray(im.convert('RGB')),mapx,mapy,cv2.INTER_LINEAR)).save(output/'images'/n)
    m.update(input_domain='rectified_pinhole_rgb',distortion=[0]*5,rectified_once=True,
             unrectified_manifest_sha256=digest(inputs/'manifest.json'),
             image_sha256={n:digest(output/'images'/n) for n in m['names']})
    save(output/'manifest.json',m)


def verify_inputs(folder):
    m = read(folder/'manifest.json'); check_names(m['names'])
    if m.get('gt_extrinsics_used') is not False or m.get('training_rgb_only') is not True:
        raise ValueError('Input provenance missing or permits GT extrinsics')
    if {p.name for p in (folder/'images').iterdir()} != set(m['names']):
        raise ValueError('Unexpected/missing input image, possibly held-out RGB')
    if m.get('part')=='option_b':
        k=np.asarray(m['K']);d=np.asarray(m['distortion'])
        if k.shape!=(3,3) or d.shape!=(5,) or not np.isfinite(k).all() or not np.isfinite(d).all():
            raise ValueError('Invalid input calibration shapes/values')
        if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1]):
            raise ValueError('Invalid input focal lengths or homogeneous K')
    for n in m['names']:
        p = folder/'images'/n
        if digest(p) != m['image_sha256'][n]:
            raise ValueError(f'Image changed: {n}')
        with Image.open(p) as im:
            if im.size != (m['width'],m['height']):
                raise ValueError(f'Image size mismatch: {n}')
    return m


def check_geometry(g, expected):
    names = g['names'].tolist(); check_names(names)
    if names != expected:
        raise ValueError('Registered frame order/set differs from exact training split')
    n=len(names); poses=g['c2w']; ks=g['K']; sizes=g['sizes']; xyz=g['xyz']; colors=g['rgb']
    if poses.shape!=(n,4,4) or ks.shape!=(n,3,3) or sizes.shape!=(n,2):
        raise ValueError('Invalid camera shapes')
    if any(not np.isfinite(a).all() for a in (poses,ks,sizes,xyz,colors)):
        raise ValueError('Nonfinite geometry')
    if not np.allclose(poses[:,3,:],[0,0,0,1],atol=1e-7):
        raise ValueError('Invalid homogeneous camera')
    rot=poses[:,:3,:3]
    if not np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=2e-4) or not np.allclose(np.linalg.det(rot),1,atol=2e-4):
        raise ValueError('Camera rotation is not proper SO(3)')
    if np.any(ks[:,[0,1],[0,1]]<=0) or np.any(sizes<=0) or not np.allclose(ks[:,2,:],[0,0,1]):
        raise ValueError('Invalid intrinsics/image size')
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<100 or colors.shape!=xyz.shape:
        raise ValueError('Invalid/empty point cloud')
    if np.any(colors<0) or np.any(colors>255):
        raise ValueError('RGB must be in [0,255]')
    sample=xyz[np.linspace(0,len(xyz)-1,min(20000,len(xyz)),dtype=int)]
    visibility=[]
    for pose,k,size in zip(poses,ks,sizes):
        cam=(sample-pose[:3,3])@pose[:3,:3]
        pos=cam[:,2]>1e-6
        uv=cam[pos]@k.T; uv=uv[:,:2]/uv[:,2:]
        inside=(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<size[0])&(uv[:,1]<size[1])
        visibility.append(int(inside.sum()))
    if min(visibility)==0:
        raise ValueError('A camera sees no sampled points: check c2w/w2c and point coordinate systems')
    return dict(frames=n,points=len(xyz),sampled_visible_points=visibility,
                structural_checks='passed',accuracy='not established by structural checks',
                point_observations='no feature tracks inferred from projected visibility')


def write_bundle(root, scene, part, inputs, output, g, provenance):
    m=verify_inputs(inputs)
    split,protocol=split_protocol(root,scene)
    expected=split['dense_train' if part=='omega' else 'sparse_train']
    if m['names']!=expected or m['scene']!=scene or m['part']!=part:
        raise ValueError('Input protocol differs from requested part/scene')
    report=check_geometry(g,expected)
    if not np.all(g['sizes']==[m['width'],m['height']]):
        raise ValueError('Geometry sizes differ from input RGB')
    if output.exists():raise FileExistsError(output)
    (output/'images').mkdir(parents=True)
    for n in expected:
        link_or_copy(inputs/'images'/n,output/'images'/n)
    np.savez_compressed(output/'geometry.npz',**g)
    save(output/'manifest.json',dict(m,geometry_sha256=digest(output/'geometry.npz'),
         camera_convention='OpenCV c2w; +x right,+y down,+z forward; world units remain frontend scale',
         provenance=provenance,evaluation_protocol=protocol))
    save(output/'audit.json',report)
    return report


def import_omega(root,scene,inputs,source,output):
    m=verify_inputs(inputs); summary=read(source/'summary.json')
    if summary.get('weights_sha256')!=OMEGA_SHA or summary.get('ground_truth_used') is not False:
        raise ValueError('Unknown Omega checkpoint/input provenance')
    spec=importlib.util.spec_from_file_location('foundation_colmap',root/'vendor/i3dgs/dataloaders/read_write_model.py')
    rw=importlib.util.module_from_spec(spec);spec.loader.exec_module(rw)
    cams,ims,pts=rw.read_model(str(source/'scene/sparse/0'),'.txt')
    byname={v.name:v for v in ims.values()}
    if set(byname)!=set(m['names']):raise ValueError('Omega camera membership differs')
    poses=[];ks=[];sizes=[]
    for n in m['names']:
        im=byname[n];cam=cams[im.camera_id]
        if cam.model!='PINHOLE':raise ValueError('Expected Omega PINHOLE export')
        fx,fy,cx,cy=cam.params;w2c=np.eye(4)
        w2c[:3,:3]=rw.qvec2rotmat(im.qvec);w2c[:3,3]=im.tvec
        poses.append(np.linalg.inv(w2c));ks.append([[fx,0,cx],[0,fy,cy],[0,0,1]]);sizes.append([cam.width,cam.height])
    g=dict(names=np.asarray(m['names']),c2w=np.asarray(poses),K=np.asarray(ks),sizes=np.asarray(sizes),
           xyz=np.array([p.xyz for p in pts.values()]),rgb=np.array([p.rgb for p in pts.values()],dtype=np.uint8))
    return write_bundle(root,scene,'omega',inputs,output,g,dict(source=str(source),summary=summary,
          source_geometry_sha256={n:digest(source/'scene/sparse/0'/n) for n in ('cameras.txt','images.txt','points3D.txt')},
          restored_input_note='Rebuilt from original RGB using original preprocessing recipe; historical input hashes were not retained.'))


def import_option_b(root,scene,inputs,source,output):
    from plyfile import PlyData
    m=verify_inputs(inputs); complete=read(source/'complete.json')
    with np.load(source/'trajectory.npz',allow_pickle=False) as f: traj={k:f[k] for k in f.files}
    if traj['names'].tolist()!=m['names'] or complete['names']!=m['names']:
        raise ValueError('OptionB training frames differ')
    if not np.allclose(traj['K'],m['K'],rtol=1e-6,atol=1e-4):
        raise ValueError('OptionB K differs from prepared pinhole images')
    v=PlyData.read(source/'gaussians.ply')['vertex']
    xyz=np.stack([v[k] for k in ('x','y','z')],1)
    if not np.isfinite(xyz).all():raise ValueError('OptionB has nonfinite map points')
    ids=np.sort(np.random.default_rng(42).choice(len(xyz),min(len(xyz),100000),replace=False))
    rgb=np.clip((.5+.28209479177387814*np.stack([v[f'f_dc_{j}'] for j in range(3)],1))*255,0,255).round().astype(np.uint8)
    g=dict(names=np.asarray(m['names']),c2w=traj['poses'],K=np.repeat(traj['K'][None],len(m['names']),0),
           sizes=np.tile([m['width'],m['height']],(len(m['names']),1)),xyz=xyz[ids],rgb=rgb[ids])
    return write_bundle(root,scene,'option_b',inputs,output,g,dict(source=str(source),
          source_sha256={n:digest(source/n) for n in ('complete.json','trajectory.npz','gaussians.ply')},
          complete=complete,original_gaussians=len(xyz),sampling_seed=42,
          note='Derived XYZ/DC-color initialization only. Full SH/opacity/scales remain in source gaussians.ply; no GSFixer training.'))


def audit(folder):
    m=verify_inputs(folder)
    if digest(folder/'geometry.npz')!=m['geometry_sha256']:raise ValueError('Geometry changed')
    with np.load(folder/'geometry.npz',allow_pickle=False) as f:g={k:f[k] for k in f.files}
    return check_geometry(g,m['names'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--scene',choices=SCENES,required=True);p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--defer-rectification',action='store_true')
    p=sub.add_parser('rectify');p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    for name in ('import-omega','import-option-b'):
        p=sub.add_parser(name);p.add_argument('--scene',choices=SCENES,required=True)
        for arg in ('inputs','source','output'):p.add_argument('--'+arg,type=Path,required=True)
    p=sub.add_parser('audit');p.add_argument('bundle',type=Path)
    a=ap.parse_args();root=a.root.resolve()
    if a.command=='prepare':prepare(root,a.scene,a.raw_root,a.output,a.defer_rectification)
    elif a.command=='rectify':rectify(a.inputs,a.output)
    elif a.command=='audit':print(json.dumps(audit(a.bundle)))
    else:
        fn=import_omega if a.command=='import-omega' else import_option_b
        print(json.dumps(fn(root,a.scene,a.inputs,a.source,a.output)))


if __name__=='__main__':main()
