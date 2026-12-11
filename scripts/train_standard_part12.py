"""Identical standard 3DGS optimization for Part1 initializers; no test images."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import time
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--iterations',type=int,default=30000);a=p.parse_args()
    import torch
    a.output.mkdir(parents=True,exist_ok=False)
    upstream=ROOT/'vendor/gaussian-splatting'
    checks=sorted({v for v in [1000,3000,7000,15000,a.iterations] if v<=a.iterations})
    # Use standard densification defaults, the same prepared RGB resolution and seed.
    argv=[str(upstream/'train.py'),'-s',str(a.source.resolve()),'-m',str(a.output.resolve()),'--iterations',str(a.iterations),'--resolution','1','--data_device','cpu','--disable_viewer','--test_iterations',*map(str,checks),'--save_iterations',str(a.iterations),'--checkpoint_iterations',str(a.iterations)]
    record={'status':'running','argv':argv,'input_scope':'registered dense training images only','test_rgb_used':False,'evaluation':'pending separate held-out evaluation','seed':0}
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        sys.path.insert(0,str(upstream));sys.argv=argv
        runpy.run_path(str(upstream/'train.py'),run_name='__main__')
        torch.cuda.synchronize();record['status']='success'
    except BaseException as error:
        record.update(status='failed',error=repr(error));raise
    finally:
        record.update(wall_seconds=time.perf_counter()-start,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        (a.output/'run_summary.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__':main()
