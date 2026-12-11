"""Matched 30k Full refinement; reuse and re-evaluate historical Sparse R."""
from pathlib import Path
import os,sys,json,hashlib,random,types,subprocess,time,inspect,importlib.util,csv
import numpy as np
ROOT=Path(os.environ.get('PROJECT_ROOT',Path(__file__).resolve().parents[1])).resolve()
os.environ['PROJECT_ROOT']=str(ROOT)
BASE=ROOT/'results/n052_full_sparse_R_20261116';OLD=ROOT/'results/n051_full_sparse_20261116'
SCENES=['dl3dv-2','re10k-1','waymo-405841'];STEPS=[1000,3000,7000,15000,30000]
def read(p):return json.loads(Path(p).read_bytes().rstrip(b'\0 \r\n'))
def write(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def alloc(p,n):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:os.posix_fallocate(f.fileno(),0,n)
def load(path,name):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def prepare():
 from plyfile import PlyData,PlyElement
 from scipy.spatial.transform import Rotation
 assert not BASE.exists();BASE.mkdir(parents=True);p=read(OLD/'protocol.json');sources={}
 for s in SCENES:
  v=p['scenes'][s];src=OLD/'jobs'/s/'full';folder=BASE/'sources'/s;folder.mkdir(parents=True)
  (folder/'frontend').symlink_to(src);bundle=folder/'bundle';bundle.mkdir()
  tr=dict(np.load(src/'trajectory.npz'));names=tr['names'].tolist();assert names==v['names']
  assert not set(names)&set(v['test']+v['validation'])
  model=src/'gaussians.ply';assert sha(model)==read(src/'complete.json')['map_sha256']
  pts=PlyData.read(model)['vertex'];xyz=np.stack([pts[k] for k in ['x','y','z']],1)
  rgb=np.clip((.5+.28209479177387814*np.stack([pts['f_dc_'+str(j)] for j in range(3)],1))*255,0,255).round().astype('u1')
  manifest=v['manifest_template'];sizes=np.tile([manifest['width'],manifest['height']],(len(names),1))
  g=dict(names=np.array(names),c2w=tr['poses'],K=np.repeat(tr['K'][None],len(names),0),sizes=sizes,xyz=xyz,rgb=rgb)
  np.savez_compressed(bundle/'geometry.npz',**g)
  scene=folder/'scene';sp=scene/'sparse/0';sp.mkdir(parents=True);(scene/'images').symlink_to(Path(v['input'])/'images')
  cams=[];poses=[]
  for i,n in enumerate(names,1):
   k=g['K'][i-1];w,h=sizes[i-1];world=np.linalg.inv(g['c2w'][i-1]);q=np.roll(Rotation.from_matrix(world[:3,:3]).as_quat(),1)
   cams.append(f'{i} PINHOLE {w} {h} '+' '.join(map(str,[k[0,0],k[1,1],k[0,2],k[1,2]])))
   poses.append(f'{i} '+' '.join(map(str,np.r_[q,world[:3,3]]))+f' {i} {n}\n')
  (sp/'cameras.txt').write_text('\n'.join(cams)+'\n');(sp/'images.txt').write_text('\n'.join(poses)+'\n')
  a=np.empty(len(xyz),dtype=[(k,'f4') for k in ['x','y','z','nx','ny','nz']]+[(k,'u1') for k in ['red','green','blue']])
  for j,k in enumerate(['x','y','z']):a[k]=xyz[:,j]
  for k in ['nx','ny','nz']:a[k]=0
  for j,k in enumerate(['red','green','blue']):a[k]=rgb[:,j]
  PlyData([PlyElement.describe(a,'vertex')]).write(sp/'points3D.ply')
  rng=random.Random(42);stack=[];sample=[]
  for _ in range(30000):
   if not stack:stack=list(range(len(names)))
   sample.append(stack.pop(rng.randrange(len(stack))))
  sources[s]=dict(folder=str(folder),names=names,native_model_sha256=sha(model),geometry_sha256=sha(bundle/'geometry.npz'),sample=sample,sample_sha256=hashlib.sha256(np.array(sample,dtype='i4').tobytes()).hexdigest(),points=len(xyz))
  out=BASE/'runs'/s/'R';out.mkdir(parents=True)
  for n in ['run.json','camera_audit.json']:alloc(out/n,2<<20)
  alloc(out/'curve.jsonl',12<<20)
  for step in [0]+STEPS:alloc(out/(str(step)+'.ply'),model.stat().st_size+(1<<20))
 write(BASE/'protocol.json',dict(status='prepared',gpu=5,seed=42,steps=STEPS,sources=sources,
  training='Exact N036 original R template: 30k Adam, reset scale/rotation/opacity, SH0, fixed point count and cameras, no densification/pruning/depth/exposure.',
  selection='N041 rule: five heldout validation images, after100 photo loss minimum; earliest exact tie; test after selection lock.',
  evaluation='N051 common sparse-anchor alignment and pose100 evaluator for BOTH full and historical sparse; before/after reported separately.',
  original_template_sha256=sha(ROOT/'scripts/native_transfer_pair.py'),sparse_training_reused=True))
def train(s):
 import fcntl
 lock=BASE/'runs'/s/'R/training.lock'
 with lock.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  return train_impl(s)

def train_impl(s):
 done=BASE/'runs'/s/'R/run.json'
 if done.exists() and done.read_bytes().strip(b'\0 \r\n'):
  q=read(done)
  if q.get('status')=='completed':
   assert q['optimizer_updates']==30000 and q['source_sha256']==read(BASE/'protocol.json')['sources'][s]['native_model_sha256']
   print('REUSE_COMPLETED_TRAIN',s,flush=True);return
 path=ROOT/'scripts/native_transfer_pair.py';code=path.read_text()
 for a,b in [("assert os.environ['CUDA_VISIBLE_DEVICES']=='6'","assert os.environ['CUDA_VISIBLE_DEVICES']=='5'"),('opt.iterations=1000;','opt.iterations=30000;'),("assert record['optimizer_updates']==1000","assert record['optimizer_updates']==30000")]:
  assert code.count(a)==1;code=code.replace(a,b)
 m=types.ModuleType('n052_train');m.__file__=str(path);exec(compile(code,str(path),'exec'),m.__dict__)
 m.BASE=BASE/'runs';m.STEPS=[0]+STEPS;m.read=lambda p:read(BASE/'protocol.json') if Path(p)==m.BASE/'protocol.json' else read(p)
 m.train(s,'R')
def evaluate(s,mode,step,phase):
 m=load(OLD/'runtime/n051_full_sparse.py','n052_n051');m.ROOT=ROOT;m.BASE=OLD;m.read=read;m.write=write
 source=inspect.getsource(m.evaluate)
 old="out=BASE/'evaluation'/scene/arm/phase";assert old in source
 source=source.replace(old,"out=NEWBASE/'evaluation'/scene/arm/str(NEWSTEP)/phase;out.mkdir(parents=True,exist_ok=True);write(out/'progress.json',read(out/'progress.json') if (out/'progress.json').exists() else None)")
 old="cp['source']=str(source/'gaussians.ply')";assert old in source
 source=source.replace(old,"cp['source']=str(NEWMODEL)")
 m.NEWBASE=BASE;m.NEWSTEP=step
 m.NEWMODEL=BASE/'runs'/s/'R'/(str(step)+'.ply') if mode=='full' else ROOT/'results/omega_R_validation_20261113/runs/raw'/s/'R'/(str(step)+'.ply')
 if mode=='sparse':
  q=read(m.NEWMODEL.parent/'run.json');assert q['source_sha256']==read(OLD/'jobs'/s/'sparse_repeat/complete.json')['map_sha256']
 done=BASE/'evaluation'/s/mode/str(step)/phase/'result.json'
 if done.exists():
  q=read(done)
  if q.get('status')=='completed':
   assert q['source_sha256']==sha(m.NEWMODEL)
   print('REUSE_COMPLETED_EVAL',s,mode,step,phase,flush=True);return
 exec(compile(source,'<n052_same_evaluator>','exec'),m.__dict__);m.evaluate(s,mode,phase)
def queue():
 from datetime import datetime
 while True:
  status=ROOT/'reports/n051_full_sparse_completion_20261116/status.json'
  if status.exists() and read(status)['status']=='completed':break
  print('WAIT_FOR_N051_COMPLETION',datetime.now().isoformat(),flush=True);time.sleep(30)
 while True:
  mem=subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
  if int(mem.strip())<20:break
  time.sleep(10)
 if not BASE.exists():prepare()
 def child(args,tag):
  write(BASE/'status.json',dict(stage='running',current=tag,gpu=5,pid=os.getpid()))
  with (BASE/(tag.replace('/','_')+'.log')).open('w') as log:subprocess.run([sys.executable,str(Path(__file__).resolve())]+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 rows=[]
 for s in SCENES:
  child(['train',s],'train/'+s)
  for mode in ['full','sparse']:
   scores={}
   for step in STEPS:
    child(['eval',s,mode,str(step),'validation'],f'val/{s}/{mode}/{step}')
    scores[step]=read(BASE/'evaluation'/s/mode/str(step)/'validation/result.json')['mean']['after']['photo']
   chosen=min(scores,key=lambda step:(scores[step],step))
   write(BASE/'selection'/s/(mode+'.json'),dict(selected_step=chosen,scores=scores,test_rgb_used_for_selection=False))
   child(['eval',s,mode,str(chosen),'test'],f'test/{s}/{mode}/{chosen}')
   q=read(BASE/'evaluation'/s/mode/str(chosen)/'test/result.json')
   for stage,metrics in q['mean'].items():rows.append(dict(scene=s,mode=mode,selected_step=chosen,stage=stage,**metrics))
   write(BASE/'partial_results.json',rows)
 with (BASE/'comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(BASE/'status.json',dict(stage='completed',gpu=5,rows=len(rows)))
if __name__=='__main__':
 if sys.argv[1]=='queue':queue()
 elif sys.argv[1]=='train':train(sys.argv[2])
 elif sys.argv[1]=='prepare':prepare()
 else:evaluate(sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
