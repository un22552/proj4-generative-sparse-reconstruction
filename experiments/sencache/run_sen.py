"""Explicit run only. Off must reproduce the fixed inputs and generated frames."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,time,shutil
R=Path(os.environ['PROJ4_ROOT'])
B=R/'results/dl3dv_paper3_sencache_seed42'
S='dl3dv-2'
read=lambda f:json.loads(f.read_bytes().rstrip(b'\0 \r\n'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=read(R/'recovery/tea_off_reference.json')
def run(exe,stage,args,out):
 if out.exists() and out.stat().st_size>0:return
 assert int(subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used','--format=csv,noheader,nounits']))<1500
 start=time.monotonic()
 with (D/(stage+'.log')).open('ab') as log:
  subprocess.run([str(R/'.envs'/exe/'bin/python'),'-u',*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=D)
 assert out.exists() and out.stat().st_size>0
 (D/(stage+'.time.json')).write_text(json.dumps(dict(seconds=time.monotonic()-start)))
assert 'GSFixer LOADED ALL' in (R/'recovery/load.log').read_text()
assert read(R/'recovery/scoring_gate.json')['verified']==290
assert shutil.disk_usage(B).free>6*2**30
os.environ['PAPER_GPU4_UUID']=os.environ['CUDA_VISIBLE_DEVICES']=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
for arm in ['off','sen32','sen46']:
 D=B/arm
 targets={}
 for sid in ['early','middle','late']:
  d=D/'segments'/sid
  assert [sha(d/'whole/control'/f'{i:03d}.png') for i in range(49)]==ref[sid]['controls']
  run('gsfixer','generate_'+sid,[d/'generate.py','whole'],d/'whole/inference.json')
  gen=read(d/'whole/inference.json')
  assert gen['controls']==ref[sid]['controls'] and gen['weight_config_sha']==ref[sid]['weight_config_sha']
  if arm=='off':
   assert gen['sen']['full_block_passes']==50
   for j,x in enumerate(gen['outputs']):
    if x['sha256']!=ref[sid]['outputs'][j]:
     from PIL import Image
     import numpy as np
     old=Path('/tmp/dl3dv_paper3_teacache_seed42/off/segments')/sid/x['file']
     assert sha(old)==ref[sid]['outputs'][j] and np.array_equal(np.array(Image.open(old)),np.array(Image.open(d/x['file'])))
  run('n012','pack_'+sid,[d/'pack.py',S,sid],d/'target_audit.json')
  targets[sid]=sha(d/'targets.npz')
  assert read(d/'target_audit.json')['target_sha']==targets[sid]
  if arm=='off':
   import numpy as np
   old=R/'results/dl3dv_paper3_teacache_seed42/off/segments'/sid/'targets.npz'
   assert np.array_equal(np.load(old)['tiled'],np.load(d/'targets.npz')['tiled'])
 lock=D/'target_lock.json'
 if lock.exists():assert read(lock)==targets
 else:lock.write_text(json.dumps(targets,indent=2))
 for step in [3000,6000]:run('n012','train_'+str(step),[D/'train.py',S,'fixed',step],D/S/f'fixed{step}.json')
 run('n012','score',[D/'score_one.py','fixed6000'],D/'fixed6000_per_view.json')
 print('finished',arm,flush=True)
