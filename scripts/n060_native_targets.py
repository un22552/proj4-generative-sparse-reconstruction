"""Build matched-support low-resolution and native-tile targets, without held-out RGB."""
from pathlib import Path
import os,json,hashlib,io
import numpy as np
from PIL import Image,ImageDraw
R=Path(os.environ['PROJECT_ROOT']);B=R/'results/n060_cef_part3_20261117/native_pilot';p=json.loads((B/'protocol.json').read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def img(f):return np.array(Image.open(f).convert('RGB')).astype('float32')/255
def resize(a,size):
 import cv2
 return cv2.resize(a,size,interpolation=cv2.INTER_LINEAR)
def align(a,b):
 ma=a.mean((0,1));mb=b.mean((0,1));sa=a.std((0,1));sb=b.std((0,1));gain=np.clip(sb/np.maximum(sa,.01),.5,2.);out=(a-ma)*gain+mb
 return np.clip(out,0,1),dict(gain=gain.tolist(),offset=(mb-ma*gain).tolist(),clip_fraction=float(((out<0)|(out>1)).mean()))
assert json.loads((B/'status.json').read_text())['stage']=='generation_completed'
for mode in ['low','left','right']:
 r=json.loads((B/mode/'inference.json').read_text());assert r['status']=='completed' and r['frames']==49
 assert all(sha(B/x['file'])==x['sha256'] for x in r['outputs'])
weights=np.zeros((1024,2),'float32');weights[:304,0]=1;weights[720:,1]=1
t=np.linspace(0,1,416);weights[304:720,0]=.5*(1+np.cos(np.pi*t));weights[304:720,1]=1-weights[304:720,0];assert np.max(abs(weights.sum(1)-1))<1e-6
vy=np.ones(480,'float32');vy[:32]=.5*(1-np.cos(np.pi*np.linspace(0,1,32)));alpha=np.zeros((683,1024,1),'float32');alpha[203:,:,0]=vy[:,None]
targets={'low':[],'tiled':[]};rows=[];previews=[]
for j in range(49):
 native=img(B/'native'/f'{j:03d}.png');small=img(B/'low/generated'/f'{j:03d}.png');lr,ls=align(small,resize(native,(720,480)));lr=resize(lr,(1024,683))
 left,la=align(img(B/'left/generated'/f'{j:03d}.png'),native[203:683,:720]);right,ra=align(img(B/'right/generated'/f'{j:03d}.png'),native[203:683,304:1024]);over=abs(left[:,304:720]-right[:,:416]);raw=abs(img(B/'left/generated'/f'{j:03d}.png')[:,304:720]-img(B/'right/generated'/f'{j:03d}.png')[:,:416])
 band=np.zeros((480,1024,3),'float32');band[:,:720]+=left*weights[:720,0][None,:,None];band[:,304:]+=right*weights[304:,1][None,:,None];tile=native.copy();tile[203:]=band
 low=native*(1-alpha)+lr*alpha;high=native*(1-alpha)+tile*alpha
 assert np.array_equal(low[:203],native[:203]) and np.array_equal(high[:203],native[:203]);assert np.isfinite(high).all() and np.isfinite(low).all()
 for key,im in [('low',low),('tiled',high)]:targets[key].append((im*255).round().clip(0,255).astype('uint8'))
 rows.append(dict(frame=j,overlap_mae=float(over.mean()),overlap_p95=float(np.quantile(over,.95)),raw_overlap_mae=float(raw.mean()),low_color=ls,left_color=la,right_color=ra,
  low_difference_to_native=float(abs(low-native).mean()),tile_difference_to_native=float(abs(high-native).mean()),tile_target_std=float(high.std())))
 if j in [8,24,40]:previews.extend([(j,'CEF',native),(j,'low target',low),(j,'native tiles',high)])
buf=io.BytesIO();np.savez_compressed(buf,low=np.array(targets['low']),tiled=np.array(targets['tiled']),blend=alpha,weights=weights);assert len(buf.getvalue())<=p['slots']['targets.npz']
with (B/'targets.npz').open('r+b') as f:f.write(buf.getvalue());f.truncate(len(buf.getvalue()));f.flush();os.fsync(f.fileno())
panel=Image.new('RGB',(1536,1101),'white');dr=ImageDraw.Draw(panel)
for i,(j,n,im) in enumerate(previews):
 x=(i%3)*512;y=(i//3)*367;panel.paste(Image.fromarray((im*255).round().astype('uint8')).resize((512,342)),(x,y+25));dr.text((x+5,y+5),f'frame{j} {n}',fill='black')
buf=io.BytesIO();panel.save(buf,format='PNG');assert len(buf.getvalue())<=p['slots']['target_preview.png']
with (B/'target_preview.png').open('r+b') as f:f.write(buf.getvalue());f.truncate(len(buf.getvalue()))
interior=rows[1:48];mae=float(np.mean([x['overlap_mae'] for x in interior]));p95=float(np.quantile([x['overlap_p95'] for x in interior],.95));gate=mae<.10 and p95<.35
out=dict(status='completed',rows=rows,overlap_mae_mean=mae,overlap_pixel_p95_frame_p95=p95,catastrophic_gate_passed=gate,gate_policy='predeclared mean overlap MAE<.10 and framewise p95 95thpercentile<.35, plus finite/range/top identity; not a 3D consistency guarantee',target_sha=sha(B/'targets.npz'),script_sha=sha(Path(__file__)),blend_region_pixels=int((alpha[...,0]>0).sum()),top_anchor_rows=203,full_target_is_all_generated=False,test_rgb_reads=0)
(B/'target_audit.json').write_text(json.dumps(out,indent=2));(B/'status.json').write_text(json.dumps(dict(stage='targets_ready_for_visual_review',gate_passed=gate)));print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
