"""Remove diffusion-only padding and restore256-square pseudo supervision."""
from pathlib import Path
import os,sys,json,hashlib,io
import numpy as np
from PIL import Image,ImageDraw
R=Path(os.environ['PROJECT_ROOT']);scene,sid=sys.argv[1:3];B=R/'results/n064_cross_multisegment_20261118'/scene;D=B/'segments'/sid
def read(p):return json.loads(Path(p).read_text().rstrip('\0 \r\n'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(B/'protocol.json');gen=read(D/'whole/inference.json');assert gen['status']=='completed' and gen['frames']==49
for x in gen['outputs']:assert sha(D/x['file'])==x['sha256']
targets=[];rows=[];previews=[]
for j in range(49):
 native=np.array(Image.open(D/'native'/f'{j:03d}.png').convert('RGB')).astype('float32')/255
 im=Image.open(D/'whole/generated'/f'{j:03d}.png').convert('RGB');assert im.size==(720,480)
 a=np.array(im.crop((120,0,600,480)).resize((256,256),Image.Resampling.BOX)).astype('float32')/255
 gain=np.clip(native.std((0,1))/np.maximum(a.std((0,1)),.01),.5,2);offset=native.mean((0,1))-a.mean((0,1))*gain;raw=a*gain+offset;target=raw.clip(0,1)
 assert target.shape==(256,256,3) and np.isfinite(target).all()
 rows.append(dict(frame=j,gain=gain.tolist(),offset=offset.tolist(),std=float(target.std()),mae_to_native=float(abs(target-native).mean()),clip_fraction=float(((raw<0)|(raw>1)).mean())))
 targets.append((target*255).round().astype('uint8'))
 if j in [8,24,40]:previews.extend([(j,'CEF',native),(j,'generated cropped/downsampled',a),(j,'aligned256 target',target)])
buf=io.BytesIO();np.savez_compressed(buf,tiled=np.array(targets));raw=buf.getvalue();assert len(raw)<=p['slots'][f'segments/{sid}/targets.npz']
with (D/'targets.npz').open('r+b') as f:f.write(raw);f.truncate(len(raw));f.flush();os.fsync(f.fileno())
panel=Image.new('RGB',(768,840),'white');dr=ImageDraw.Draw(panel)
for i,(j,label,a) in enumerate(previews):
 x=(i%3)*256;y=(i//3)*280;panel.paste(Image.fromarray((a*255).round().astype('uint8')),(x,y+24));dr.text((x+3,y+3),str(j)+' '+label,fill='black')
buf=io.BytesIO();panel.save(buf,format='PNG');raw=buf.getvalue();assert len(raw)<=p['slots'][f'segments/{sid}/preview.png']
with (D/'preview.png').open('r+b') as f:f.write(raw);f.truncate(len(raw))
passed=all(x['std']>1e-3 for x in rows)
q=dict(status='completed',catastrophic_gate_passed=passed,rows=rows,target_sha=sha(D/'targets.npz'),gate_policy='all49 correct shape/range/finite and std>1e-3; no claim of geometric or semantic correctness',native_target_resolution=[256,256],target_rgb_uses_train_only=True)
(D/'target_audit.json').write_text(json.dumps(q,indent=2));assert passed;print(json.dumps({k:v for k,v in q.items() if k!='rows'}))
