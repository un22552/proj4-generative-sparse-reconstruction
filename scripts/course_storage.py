"""Write into allocated files, without O_TRUNC or releasing their extents."""
import hashlib
import io
import json
import os
from pathlib import Path

MIB=1024**2

class BoundedFile:
    def __init__(self,file,capacity):self.file=file;self.capacity=capacity
    def write(self,data):
        if self.file.tell()+len(data)>self.capacity:raise OSError('Preallocated output capacity exceeded')
        return self.file.write(data)
    def flush(self):return self.file.flush()
    def tell(self):return self.file.tell()
    def seek(self,*args):return self.file.seek(*args)
    def fileno(self):return self.file.fileno()

def write_json(path,value):
    path=Path(path);data=json.dumps(value,indent=2,allow_nan=False).encode()
    capacity=path.stat().st_size
    if len(data)>capacity:raise OSError(f'JSON slot too small: {path}: {len(data)}>{capacity}')
    with path.open('r+b',buffering=0) as f:
        # No truncate: every byte already has allocated space.
        f.write(data+b' '*(capacity-len(data)));os.fsync(f.fileno())

def save_checkpoint(folder,slot,payload,identity):
    import torch
    folder=Path(folder);p=folder/f'checkpoint_{slot}.bin'
    # Invalidate only this slot; the other committed slot remains usable.
    meta=folder/f'checkpoint_{slot}.json'
    write_json(meta,dict(valid=False,identity=identity))
    with p.open('r+b') as f:
        writer=BoundedFile(f,p.stat().st_size)
        torch.save(payload,writer);length=f.tell();f.flush();os.fsync(f.fileno())
        f.seek(0);h=hashlib.sha256();remaining=length
        while remaining:
            b=f.read(min(8*MIB,remaining));h.update(b);remaining-=len(b)
    write_json(meta,dict(valid=True,identity=identity,step=payload['step'],bytes=length,sha256=h.hexdigest()))

def load_checkpoint(folder,identity):
    import torch
    folder=Path(folder);candidates=[]
    for slot in [0,1]:
        try:
            d=json.loads((folder/f'checkpoint_{slot}.json').read_text())
            if d.get('valid') and d.get('identity')==identity:candidates.append((d['step'],slot,d))
        except (ValueError,OSError):continue
    for _,slot,d in sorted(candidates,reverse=True):
        with (folder/f'checkpoint_{slot}.bin').open('rb') as f:raw=f.read(d['bytes'])
        if hashlib.sha256(raw).hexdigest()!=d['sha256']:continue
        return torch.load(io.BytesIO(raw),map_location='cuda',weights_only=False)
    return None
