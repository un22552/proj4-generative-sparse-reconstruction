"""Evaluate frozen N052 checkpoints against the unmodified supplied Waymo GT."""
from pathlib import Path
import os,sys,json,time,hashlib,importlib.util,copy,csv,subprocess
import numpy as np
import io
R=Path.cwd(); N=R/'results/n051_full_sparse_20261116'; B=R/'results/n052_full_sparse_R_20261116'
O=R/'reports/part2_packaged_reference_20261116';O.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_bytes().rstrip(b'\0 \r\n'))
def write(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def run():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
 while int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())>20:time.sleep(10)
 sys.path[:0]=[str(N/'evaluator/runtime'),str(R/'vendor/gaussian-splatting')]
 from evaluate_foundation_geometry import fit_and_export
 s=read(N/'protocol.json')['scenes']['waymo-405841'];raw=R/'results/adags_full_20261112/eval_raw/405841/FRONT/gt'
 def ref(names):return np.array([np.loadtxt(raw/Path(n).with_suffix('.txt')) for n in names])
 z=dict(np.load(N/'jobs/waymo-405841/test_reference.npz'));z['poses']=ref(z['names']);np.savez_compressed(O/'test_reference.npz',**z)
 cp=read(R/'results/n049_topology_followup_20261115/jobs/waymo-405841__raw__s42/protocol.json')
 rawdata=(R/'results/n049_topology_followup_20261115/jobs/waymo-405841__raw__s42/data.npz').read_bytes()[:cp['data']['bytes']];assert hashlib.sha256(rawdata).hexdigest()==cp['data']['sha256'];d=dict(np.load(io.BytesIO(rawdata)))
 assert d['train_names'].tolist()==s['sparse_names'];d['reference_train']=ref(s['sparse_names'])
 write(O/'reference_audit.json',dict(reference='packaged_compatibility',formula='C = supplied gt/*.txt, unchanged',source=str(raw),files={n:sha(raw/Path(n).with_suffix('.txt')) for n in s['names']+s['test']},gt_used_in_training=False,checkpoint_selection='Frozen original validation-only N052 selection; no new selection using test or reference results',caveat='Dataset-supplied GT; original exporter, optical center and pose timestamp provenance remain unverified. Conditional-reference results retained separately.'))
 fitrows={};metrics=[]
 for mode in ['sparse','full']:
  tr=dict(np.load(N/'jobs/waymo-405841'/('sparse_repeat' if mode=='sparse' else 'full')/'trajectory.npz'));idx=[tr['names'].tolist().index(n) for n in s['sparse_names']];poses=tr['poses'][idx]
  _,fit=fit_and_export(poses,d['reference_train'],d['reference_train']);_,allfit=fit_and_export(tr['poses'],ref(tr['names']),ref(tr['names']))
  fitrows[mode]=dict(shared_anchors=fit,all_input=allfit)
  step=read(B/'selection/waymo-405841'/f'{mode}.json')['selected_step'];model=(B/'runs/waymo-405841/R' if mode=='full' else R/'results/omega_R_validation_20261113/runs/raw/waymo-405841/R')/f'{step}.ply'
  out=O/mode;out.mkdir(exist_ok=True);done=out/'result.json'
  if not done.exists():
   h=load(N/'evaluator/runtime/n050_CEF_full_eval.py','packaged_helper');h.ROOT=R;h.BASE=N/'evaluator';core,_=h.load_core();core.write=write;core.read=read
   p=copy.deepcopy(cp);p.update(source=str(model),source_sha256=sha(model),evaluation_reference=str(O/'test_reference.npz'),test_rgb=str(R/'results/n050_CEF_full_eval_20261116/scenes/waymo-405841/rgb'))
   p['selection']['translation_unit']=float(np.median(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)))
   a=copy.deepcopy(d);a['train_poses']=poses
   core._progress_path=out/'progress.json';core._heartbeat_path=out/'heartbeat.json';core._identity=dict(mode=mode,reference=sha(O/'test_reference.npz'),model=sha(model))
   if not core._progress_path.exists():write(core._progress_path,None)
   write(O/'status.json',dict(stage='evaluating',mode=mode))
   value=core.evaluate_case(p,a,str(model),0,poses,'test');assert value['frozen_map'] and value['map_updates']==0 and sha(model)==p['source_sha256'];write(done,value)
  value=read(done)
  for stage,v in value['mean'].items():metrics.append(dict(scene='waymo-405841',mode=mode,stage=stage,selected_step=step,**v))
  print('PACKAGED_TEST_DONE',mode,value['mean'],flush=True)
 write(O/'pose_metrics.json',fitrows)
 with (O/'comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 # Test montage: fixed first, middle and last frames, using cached poses only.
 import torch,cv2,matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from PIL import Image
 from n038_pose_eval_v2 import load_renderer
 from evaluate_part12 import distortion_map
 samples=[0,len(z['names'])//2,len(z['names'])-1];pictures={}
 rgb=R/'results/n050_CEF_full_eval_20261116/scenes/waymo-405841/rgb'
 for mode in ['sparse','full']:
  step=read(B/'selection/waymo-405841'/f'{mode}.json')['selected_step'];model=(B/'runs/waymo-405841/R' if mode=='full' else R/'results/omega_R_validation_20261113/runs/raw/waymo-405841/R')/f'{step}.ply'
  r=load_renderer(dict(model=str(model),degree=0,camera_unit_divisor=1.));r.model.active_sh_degree=0
  q=read(O/mode/'result.json')
  for stage,key in [('before','initial_c2w'),('after','final_c2w')]:
   for i in samples:
    k,w,h,mapping=distortion_map(z['K'][i],z['distortion'][i],int(z['width']),int(z['height']))
    with torch.no_grad():a=r.render(np.array(q['rows'][i][key]),k,w,h).permute(1,2,0).cpu().numpy()
    if mapping is not None:a=cv2.remap(a,mapping[...,0],mapping[...,1],cv2.INTER_LINEAR)
    gt=np.asarray(Image.open(rgb/str(z['names'][i])).convert('RGB'))/255.;psnr=-10*np.log10(np.mean((a-gt)**2));assert abs(psnr-q['rows'][i][stage]['psnr'])<.002
    pictures[mode,stage,i]=(a,q['rows'][i][stage]['psnr'])
  del r;torch.cuda.empty_cache()
 for stage in ['before','after']:
  fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained')
  for j,i in enumerate(samples):
   for c,mode in enumerate(['GT','sparse','full']):
    a=np.asarray(Image.open(rgb/str(z['names'][i]))) if mode=='GT' else np.clip(pictures[mode,stage,i][0],0,1)
    axes[j,c].imshow(a);axes[j,c].set_title('GT' if mode=='GT' else mode.upper()+f' | {pictures[mode,stage,i][1]:.2f} dB');axes[j,c].set_xticks([]);axes[j,c].set_yticks([])
   axes[j,0].set_ylabel(str(z['names'][i]))
  fig.suptitle('Waymo: unmodified packaged GT; '+('global Sim(3)' if stage=='before' else 'cached pose100, frozen maps'));fig.savefig(O/f'waymo_packaged_{stage}.png',dpi=130);plt.close(fig)
 write(O/'status.json',dict(stage='completed',test_rows=len(metrics),frozen_maps=True,preview_checks=12))
 print('PACKAGED_REFERENCE_COMPLETE',flush=True)
if __name__=='__main__':run()
