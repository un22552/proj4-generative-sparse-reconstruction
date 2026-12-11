from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from evaluate_waymo_reference import calibration_composition
R=Path.cwd();N=R/'results/n051_full_sparse_20261116';O=R/'reports/part2_ready_20261116';O.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_bytes().rstrip(b'\0 \n'))
p=read(N/'protocol.json');fits=read(N/'pose_metrics.json');rows=[]
for s,v in p['scenes'].items():
 raw=R/'results/adags_full_20261112/eval_raw'/({'dl3dv-2':'DL3DV-2','re10k-1':'Re10k-1','waymo-405841':'405841/FRONT'}[s]);refs={}
 if s.startswith('waymo'):
  c=calibration_composition(raw/'calib/000000.txt')
  for n in v['names']:refs[n]=np.loadtxt(raw/'gt'/Path(n).with_suffix('.txt'))@c
 else:
  data={a['image_name']:a for a in read(raw/'cameras.json')};conv=read(R/'configs/foundation_eval_conventions_v1.json')[s]
  for n in v['names']:
   a=data[n];q=np.array(a['cam_quat']);q=np.roll(q,-1) if conv['selected_quaternion_layout']=='wxyz' else q
   t=np.eye(4);t[:3,:3]=Rotation.from_quat(q).as_matrix();t[:3,3]=a['cam_trans'];refs[n]=np.linalg.inv(t) if conv['selected_direction']=='w2c' else t
 gt=np.array([refs[n][:3,3] for n in v['names']]);fig=plt.figure(figsize=(12,5),layout='constrained');ax=fig.add_subplot(121,projection='3d');ax.plot(*gt.T,color='black',label='reference',linewidth=2);er=fig.add_subplot(122)
 for mode in ['sparse','full']:
  t=np.load(N/'jobs'/s/('sparse_repeat' if mode=='sparse' else mode)/'trajectory.npz');names=t['names'].tolist();f=fits[s][mode+'_shared_anchors'];xyz=f['scale']*t['poses'][:,:3,3]@np.array(f['rotation']).T+np.array(f['translation']);ax.plot(*xyz.T,label=mode,marker='.',markersize=3)
  idx=[names.index(n) for n in v['sparse_names']];err=np.linalg.norm(xyz[idx]-np.array([refs[n][:3,3] for n in v['sparse_names']]),axis=1)
  assert abs(float(np.sqrt(np.mean(err**2)))-f['ate_reference_units'])<1e-7
  er.plot(range(len(idx)),err,marker='.',label=mode)
  rows.extend(dict(scene=s,mode=mode,name=n,center_error=float(e)) for n,e in zip(v['sparse_names'],err))
 ax.set_xlabel('X');ax.set_ylabel('Y');ax.set_zlabel('Z');ax.legend();ax.set_title('One global Sim(3); fixed training cameras')
 er.set_xlabel('Shared sparse-anchor index');er.set_ylabel('Position error ('+('m' if s.startswith('waymo') else 'reference units')+')');er.legend();er.grid(alpha=.2)
 fig.suptitle(s+(' | conditional calibration-aware reference' if s.startswith('waymo') else ' | packaged reference'))
 fig.savefig(O/(s+'_trajectory.png'),dpi=140);plt.close(fig);print('TRAJECTORY_VERIFIED',s,flush=True)
with (O/'trajectory_errors.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
