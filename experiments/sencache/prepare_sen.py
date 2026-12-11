"""Rebuild fixed-target DL3DV SenCache arms against the archived TeaCache protocol."""
import os,sys,hashlib,json,shutil
from pathlib import Path
R=Path(os.environ['PROJ4_ROOT'])
S='dl3dv-2'
T=R/'results/dl3dv_paper3_teacache_seed42/off'
A=R/'results/n064_cross_multisegment_20261118'/S
P=R/'results/part3_matched6000_20261122'
B=R/'results/dl3dv_paper3_sencache_seed42'
read=lambda f:json.loads(f.read_bytes().rstrip(b'\0 \r\n'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def put(f,b):
 if isinstance(b,str):b=b.encode()
 if f.exists():assert f.read_bytes()==b,f
 else:f.write_bytes(b)
def once(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
ref=read(T/S/'protocol.json')
train=once((P/'train.py').read_text(),"with np.load(z/'targets.npz') as targets:","path=OUT/'segments'/sid/'targets.npz'\n                assert sha(path)==read(OUT/'target_lock.json')[sid]\n                with np.load(path) as targets:")
common=once((P/'common.py').read_text(),"if (folder/'protocol.json').exists():","report['actual_target_hashes']=read(OUT/'target_lock.json')\n    if (folder/'protocol.json').exists():")
for txt,k in [(train,'training'),(common,'shared')]:
 assert hashlib.sha256(txt.encode()).hexdigest()==ref[k+'_program_sha']
# Original refresh.py is not used in this fixed-only branch. Recheck all original
# locks directly against the archived off arm instead of inventing missing logs.
common=common[:common.index('def prepare(scene):')]+(R/'recovery/fixed_checks.py').read_text()+'\n'+common[common.index('def png_array'):]
controls=read(R/'recovery/tea_off_reference.json')
gen=(R/'recovery/generate_original.py').read_text()
gen=gen[:gen.index(';B=')]+";B=Path(__file__).resolve().parent"+gen[gen.index(';mode='):]
gen=once(gen,"os.environ['CUDA_VISIBLE_DEVICES']=='4'","os.environ['CUDA_VISIBLE_DEVICES']==os.environ['PAPER_GPU4_UUID']")
gen=once(gen,'from pipeline_cogvideox_video2video_control',"""sys.path.insert(0,str(R/'scripts'))
from gsfixer_sencache import install,CacheState,load_sensitivities,choose_thresholds
install(CogVideoXCrossTransformer3DModel)
table=load_sensitivities(R/'results/sencache_20261109/sensitivity_cogvid.npz')
arm=B.parents[1].name
root=B.parents[2]
threshold=0. if arm=='off' else json.loads((root/'thresholds.json').read_text())['selected'][arm]['main_threshold']
from pipeline_cogvideox_video2video_control""")
gen=once(gen,' vae=Autoencoder',""" transformer._n005_cache=CacheState(threshold,table,steps=50,collect=arm=='off' and B.name=='early')
 vae=Autoencoder""")
gen=once(gen,'cache=False,','cache=bool(threshold),sen=transformer._n005_cache.summary(),')
gen=once(gen," (B/mode/'inference.json').write_text", """ if transformer._n005_cache.collect:
  cal=transformer._n005_cache.calibration()
  (root/'calibration.json').write_text(json.dumps(cal))
  (root/'thresholds.json').write_text(json.dumps(choose_thresholds(cal),indent=2))
 (B/mode/'inference.json').write_text""")
pack=once((R/'scripts/n064_targets.py').read_text(),"D=B/'segments'/sid","D=Path(__file__).resolve().parent")
for tag in ['off','sen32','sen46']:
 D=B/tag
 (D/S).mkdir(parents=True,exist_ok=True)
 for f,b in [('train.py',train),('common.py',common),('score_one.py',(R/'recovery/score_fixed.py').read_text())]:
  compile(b,f,'exec');put(D/f,b)
 design=read(T/'design.json')
 design.update(cache_family='SenCache',arm=tag,threshold=None if tag!='off' else 0,branches=['fixed'])
 put(D/'design.json',json.dumps(design,indent=2))
 put(D/S/'schedule.npy',(T/S/'schedule.npy').read_bytes())
 for sid in design['segments']:
  o=A/'segments'/sid;d=D/'segments'/sid
  assert read(o/'input_audit.json')['status']=='passed'
  assert [sha(o/'whole/control'/f'{i:03d}.png') for i in range(49)]==controls[sid]['controls']
  (d/'whole/generated').mkdir(parents=True,exist_ok=True)
  for rel in ['native','whole/control','protocol.json','input_audit.json']:
   f=d/rel
   if not f.exists():f.symlink_to(o/rel)
   assert f.resolve()==(o/rel).resolve()
  for name,txt in [('generate.py',gen),('pack.py',pack)]:
   compile(txt,name,'exec');put(d/name,txt)
  for f in [d/'targets.npz',d/'preview.png']+[d/'whole/generated'/f'{i:03d}.png' for i in range(49)]:
   if not f.exists():f.touch(exist_ok=False)
 print('READY',tag,sha(D/'train.py'),sha(D/S/'schedule.npy'))
