"""Resume large public HF files with verified ranges and full SHA256 checks."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import time
import requests
from huggingface_hub import get_hf_file_metadata,hf_hub_url

ROOT=Path(__file__).resolve().parents[1]/'.cache/gsfixer_weights'
SPECS=[
 ('flow666/GSFixer','253dc3b6d83a6dcce03d6033c37ea02b83b6af27','diffusion_pytorch_model-00001-of-00002.safetensors'),
 ('zai-org/CogVideoX-5b-I2V','a6f0f4858a8395e7429d82493864ce92bf73af11','text_encoder/model-00001-of-00002.safetensors'),
 ('zai-org/CogVideoX-5b-I2V','a6f0f4858a8395e7429d82493864ce92bf73af11','text_encoder/model-00002-of-00002.safetensors'),
 ('zai-org/CogVideoX-5b-I2V','a6f0f4858a8395e7429d82493864ce92bf73af11','vae/diffusion_pytorch_model.safetensors'),
 ('facebook/VGGT-1B','860abec7937da0a4c03c41d3c269c366e82abdf9','model.pt'),
]
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()

def download(spec):
 repo,rev,name=spec;folder=ROOT/repo.split('/')[-1];dest=folder/name;dest.parent.mkdir(parents=True,exist_ok=True)
 url=hf_hub_url(repo,name,revision=rev)
 meta=get_hf_file_metadata(url,timeout=60);size=meta.size;sha=meta.etag.strip('"')
 assert len(sha)==64 and size>0
 if dest.exists() and dest.stat().st_size==size and digest(dest)==sha:return
 part=dest.with_suffix(dest.suffix+'.ranges.part');ledger=dest.with_suffix(dest.suffix+'.ranges.json')
 if ledger.exists():
  state=json.loads(ledger.read_text());assert state['sha']==sha and part.stat().st_size==size
 else:
  candidates=[p for p in (folder/'.cache').rglob('*.incomplete') if sha in p.name]
  candidate=max(candidates,key=lambda p:p.stat().st_size,default=None)
  prefix=candidate.stat().st_size if candidate else 0
  assert prefix<=size
  if candidate:candidate.rename(part)
  else:part.touch()
  state=dict(sha=sha,size=size,prefix=prefix,done=[])
  with part.open('r+b') as f:f.truncate(size)
  ledger.write_text(json.dumps(state))
 chunk=32*1024**2
 ranges=[(i,min(i+chunk,size)) for i in range(state['prefix'],size,chunk) if i not in state['done']]
 fd=os.open(part,os.O_WRONLY)
 def fetch(pair):
  lo,hi=pair
  for attempt in range(6):
   try:
    with requests.get(url,headers={'Range':f'bytes={lo}-{hi-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
     r.raise_for_status()
     assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi-1}/{size}'
     offset=lo
     for block in r.iter_content(1024**2):
      assert offset+len(block)<=hi
      view=memoryview(block)
      while view:
       written=os.pwrite(fd,view,offset);assert written>0
       offset+=written;view=view[written:]
     assert offset==hi
    return lo
   except Exception:
    if attempt==5:raise
    time.sleep(2*(attempt+1))
 try:
  print('RANGE_START',repo,name,size,state['prefix'],flush=True)
  with cf.ThreadPoolExecutor(max_workers=16) as pool:
   for lo in pool.map(fetch,ranges):
    state['done'].append(lo);ledger.write_text(json.dumps(state))
    if len(state['done'])%8==0:print('RANGE_PROGRESS',repo,name,min(size,state['prefix']+len(state['done'])*chunk),size,flush=True)
 finally:os.close(fd)
 assert digest(part)==sha,'Downloaded SHA256 mismatch; retained part for diagnosis'
 part.rename(dest)
 (dest.with_suffix(dest.suffix+'.verified.json')).write_text(json.dumps(dict(repo=repo,revision=rev,sha256=sha,bytes=size)))
 print('VERIFIED',repo,name,flush=True)

with cf.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(download,SPECS))
print('ALL LARGE FILES VERIFIED',flush=True)
