"""One GPU5 queue: repaired Option B Full inputs versus saved native Sparse maps.

No Omega prior, R/CEF continuation, diffusion, or test images in tracking/mapping.
The only runtime changes remove diagnostic tensor dumps and read-only telemetry.
Paired two-frame controls verify those changes before the Full sequences run.
"""
from pathlib import Path
import argparse
import ast
import builtins
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(os.environ.get('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
BASE=ROOT/'results/n051_full_sparse_20261116'
OLD=ROOT/'results/omega_R_validation_20261113'
P50=ROOT/'results/n050_CEF_full_eval_20261116'
SCENES=['dl3dv-2','re10k-1','waymo-405841']
UUID=os.environ.get('PROJ4_GPU_UUID', '')
_append_positions={}
_builtin_open=builtins.open
_reserved_capacities={}


def read(path):
    path=Path(path)
    if not path.exists():return None
    with path.open() as f:
        s=f.read(4096)
        if not s.strip('\x00 \n\r'):return None
        while True:
            try:return json.JSONDecoder().raw_decode(s.lstrip('\x00 \n\r'))[0]
            except json.JSONDecodeError:
                z=f.read(65536)
                if not z:raise
                s+=z


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def allocate(path,size):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and os.environ.get('N051_RESUME_PREPARATION')=='1':
        assert not path.is_symlink() and path.stat().st_size==size
        mode='r+b'
    else:mode='xb'
    with path.open(mode) as f:os.posix_fallocate(f.fileno(),0,size);os.fsync(f.fileno())
    _reserved_capacities[path]=size


def blob(path,data):
    path=Path(path);assert len(data)<=path.stat().st_size,(path,len(data),path.stat().st_size)
    with path.open('r+b') as f:f.write(data);f.flush();os.fsync(f.fileno())


def write(path,value):blob(path,(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n').encode())


def npz(path,meta=None):
    if meta:
        with Path(path).open('rb') as f:data=f.read(meta['bytes'])
        assert hashlib.sha256(data).hexdigest()==meta['sha256'];src=io.BytesIO(data)
    else:src=path
    with np.load(src,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def npz_save(path,**arrays):
    stream=io.BytesIO();np.savez(stream,**arrays);data=stream.getvalue();blob(path,data)
    with Path(path).open('r+b') as f:f.truncate(len(data))


class ReservedAppend:
    """Preserve an output's allocated extents instead of appending after them."""
    def __init__(self,path):
        self.path=Path(path);self.cap=self.path.stat().st_size
        self.f=_builtin_open(self.path,'r+b');self.f.seek(_append_positions.get(str(self.path),0))
    def write(self,text):
        data=text.encode();assert self.f.tell()+len(data)<=self.cap,('append capacity',self.path)
        self.f.write(data);_append_positions[str(self.path)]=self.f.tell();return len(text)
    def flush(self):self.f.flush()
    def close(self):self.f.flush();self.f.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def install_append_guard():
    target=os.environ.get('N051_OUTPUT')
    if not target:return
    target=Path(target).resolve()
    names={'pose_stages.jsonl','depth_scales.jsonl','backend_pose_audit.jsonl','interventions.jsonl'}
    def guarded(file,mode='r',*args,**kwargs):
        if mode=='a' and isinstance(file,(str,os.PathLike)):
            p=Path(file)
            if p.name in names and p.parent.resolve()==target:return ReservedAppend(p)
        return _builtin_open(file,mode,*args,**kwargs)
    builtins.open=guarded


def gpu(free=False):
    row=subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    assert row[0].strip()==UUID
    if free:assert int(row[1])<100,row
    return int(row[1])


def source_info(scene):
    m=read(OLD/'sources'/scene/'raw/bundle/manifest.json')
    parent=ROOT/('results/waymo_intervention_trials_20261112/runtime' if scene=='waymo-405841' else 'results/n029_standard_3dgs_20261112/runtime')
    return m,parent


def link_runtime(parent,target):
    resume=os.environ.get('N051_RESUME_PREPARATION')=='1'
    target.mkdir(parents=True,exist_ok=resume);(target/'official').mkdir(exist_ok=resume)
    def link(dest,source):
        if dest.is_symlink():assert resume and dest.resolve()==source.resolve()
        else:dest.symlink_to(source.resolve(),target_is_directory=source.is_dir())
    for src in (parent/'official').iterdir():
        if src.name=='utils':continue
        link(target/'official'/src.name,src)
    utils=target/'official/utils';utils.mkdir(exist_ok=resume)
    for src in (parent/'official/utils').iterdir():
        if src.name in ['waymo_shared_scale.py','waymo_prefork_trace.py','__pycache__']:continue
        link(utils/src.name,src)
    # Keep all numeric scale routines verbatim, removing only unused file output.
    shared=(parent/'official/utils/waymo_shared_scale.py').read_text()
    old='def bounded_npz(path, **arrays):\n'
    assert shared.count(old)==1
    shared=shared.replace(old,old+"    if Path(path).name.startswith(('pair_', 'depth_')): return\n")
    (utils/'waymo_shared_scale.py').write_text(shared)
    # These calls only observe tensors/RNG and return None in the original.
    trace=(parent/'official/utils/waymo_prefork_trace.py').read_text()
    tree=ast.parse(trace)
    observers={'emit','capture_first','tracking_pre','tracking_forward','tracking_backward','tracking_adam','tracking_pose',
               'sync','add','mapping_pre','mapping_forward','mapping_backward','topology','mapping_post'}
    changed=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in observers:
            changed.append(node.name);node.body=[ast.Pass()]
    assert set(changed)==observers
    (utils/'waymo_prefork_trace.py').write_text(ast.unparse(ast.fix_missing_locations(tree))+'\n')
    for n in ['site','extras','official_weights.pth','rasterizer_source']:
        link(target/n,parent/n)
    return dict(changes=['read-only trace observers disabled','pair/depth diagnostic NPZ output disabled'],
                trace_observers=sorted(changed),source_parent=str(parent),parent_lock_sha256=sha(parent/'runtime_lock.json'),
                source_hashes={n:sha(parent/'official'/n) for n in ['course_system.py','utils/slam_frontend.py','utils/slam_backend.py','utils/init_pose.py','utils/depth_utils.py','utils/dataset.py']},
                output_adapter_hashes={n:sha(utils/n) for n in ['waymo_shared_scale.py','waymo_prefork_trace.py']})


def reserve_front(folder,heavy=False,smoke=False):
    slots={'gaussians.ply':128<<20 if heavy or smoke else 512<<20,'trajectory.npz':1<<20,'protocol.json':2<<20,'complete.json':2<<20,
           'heartbeat.json':1<<18,'run.log':8<<20,'pose_stages.jsonl':4<<20,'depth_scales.jsonl':2<<20,
           'backend_pose_audit.jsonl':8<<20,'interventions.jsonl':1<<20}
    if heavy:
        slots.update({'front_trace.jsonl':32<<20,'back_trace.jsonl':64<<20,'first_tracking.pt':128<<20,'pair_001.npz':2<<20,'depth_001.npz':16<<20})
    for name,n in slots.items():allocate(folder/name,n)
    (folder/'allocation.json').write_text(json.dumps({k:dict(capacity=v,allocated_bytes=(folder/k).stat().st_blocks*512) for k,v in slots.items()},indent=2))


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resume=os.environ.get('N051_RESUME_PREPARATION')=='1'
    if resume:
        assert BASE.exists() and read(BASE/'protocol.json') is None and read(BASE/'status.json') is None
        assert not (BASE/'queue.lock').exists()
    else:assert not BASE.exists();BASE.mkdir()
    (BASE/'runtime').mkdir(exist_ok=resume)
    for name,size in [('protocol.json',4<<20),('status.json',1<<20),('storage.json',2<<20),('preflight.json',2<<20),
                      ('summary.json',4<<20),('queue.log',8<<20),('metrics.csv',2<<20),('pose_metrics.json',2<<20),('emergency.bin',256<<20)]:allocate(BASE/name,size)
    shutil.copyfile(__file__,BASE/'runtime/n051_full_sparse.py')
    # Shared evaluator is frozen independently from either training runtime.
    evalrt=BASE/'evaluator/runtime';evalrt.mkdir(parents=True,exist_ok=resume)
    for src in (P50/'runtime').iterdir():
        if src.is_file() and src.suffix=='.py':shutil.copyfile(src,evalrt/src.name)
    shutil.copyfile(ROOT/'scripts/reconstruction_foundation.py',BASE/'runtime/reconstruction_foundation.py')
    scenes={};changes={};p50=read(P50/'protocol.json');split=read(OLD/'protocol.json')['split']
    from PIL import Image
    import cv2
    for scene in SCENES:
        m,parent=source_info(scene);co=m['provenance']['complete'];prov=co['provenance']
        for n,h in prov['adapter_sha256'].items():assert sha(parent/'official'/n)==h,(scene,n)
        for n,h in prov['additional_files'].items():assert sha(parent/'official'/n)==h,(scene,n)
        built=read(parent/'renderer_build.json');assert sha(built['binary'])==built['binary_sha256']
        assert built['binary_sha256']=='de31b427826d45ccde42c6bffdf8021659e6f72b47d4881ccb9a52402c5d37ad'
        runtime=BASE/'runtime'/scene;changes[scene]=link_runtime(parent,runtime)
        test=split[scene]['test'];val=split[scene]['validation'];sparse=split[scene]['train']
        assert sparse==m['names']
        allnames=p50['scenes'][scene]['all_names'];names=sorted(set(allnames)-set(test)-set(val))
        assert len(names)=={'dl3dv-2':291,'re10k-1':265,'waymo-405841':175}[scene]
        assert set(sparse)<=set(names) and not set(names)&(set(test)|set(val))
        inputs=BASE/'inputs'/scene;(inputs/'images').mkdir(parents=True,exist_ok=resume)
        rawtrain=OLD/'sources'/scene/'raw/bundle/images'
        for name in names:
            out=inputs/'images'/name
            if name in sparse or scene!='waymo-405841':
                original=(rawtrain/name) if name in sparse else (Path(p50['scenes'][scene]['rgb'])/name)
                if out.is_symlink():assert resume and out.resolve()==original.resolve()
                else:out.symlink_to(original.resolve())
            else:allocate(out,m['width']*m['height']*4+65536)
        full=BASE/'jobs'/scene/'full';reserve_front(full)
        # Source-sized tiny prefix: input list, numerical settings and init are identical across output adapters.
        for mode in ['control','light']:reserve_front(BASE/'smoke'/scene/mode,heavy=(mode=='control'),smoke=True)
        for arm in ['sparse','full']:
            for phase in ['validation','test']:
                out=BASE/'evaluation'/scene/arm/phase
                for n,cap in [('result.json',4<<20),('progress.json',4<<20),('heartbeat.json',1<<18),('run.log',2<<20)]:allocate(out/n,cap)
        for n in ['test_reference.npz','full_trajectory_audit.json']:allocate(BASE/'jobs'/scene/n,2<<20)
        initial=Path(co['config']['CommonInitialization']['path'])
        assert initial.exists() and initial.with_suffix('.json').exists()
        scenes[scene]=dict(input=str(inputs),names=names,sparse_names=sparse,validation=val,test=test,
            all_names=allnames,manifest_template=m,source_config=co['config'],source_frontend=m['provenance']['source'],
            source_frontend_sha256={n:sha(Path(m['provenance']['source'])/n) for n in ['gaussians.ply','trajectory.npz','complete.json']},
            source_runtime=str(parent),runtime=str(runtime),source_common_init=str(initial),source_common_init_sha256=sha(initial),
            renderer_sha256=built['binary_sha256'],raw_frame_count=len(allnames),input_frames=len(names))
    # All substantial writable outputs and new images are allocated before any CUDA use.
    # GPFS may compress small immutable source/manifest files. Capacity checks
    # apply to the actual fallocated writable outputs, not compressed source text.
    targets=list(_reserved_capacities)
    until=time.monotonic()+30
    while any(x.stat().st_blocks*512<x.stat().st_size for x in targets) and time.monotonic()<until:os.sync();time.sleep(.5)
    assert all(x.stat().st_blocks*512>=x.stat().st_size for x in targets)
    reserved=sum(x.stat().st_blocks*512 for x in BASE.rglob('*') if x.is_file() and not x.is_symlink());assert reserved<10*1024**3
    write(BASE/'storage.json',dict(actual_reserved_physical_bytes=reserved,method='all writable output/PNG slots posix_fallocate before CUDA',
         slots=[dict(path=str(x.relative_to(BASE)),capacity=x.stat().st_size,physical=x.stat().st_blocks*512) for x in targets],
         other_active_reservations_untouched=True,large_weights_and_initialization_copied=False,
         readonly_compressed_source_excluded_from_capacity_assertion=True))
    for scene,s in scenes.items():
        m=s['manifest_template'];inputs=Path(s['input']);k=np.array(m['K']);dist=np.array(m['source_distortion']);size=(m['width'],m['height'])
        if scene=='waymo-405841':mapx,mapy=cv2.initUndistortRectifyMap(k,dist,np.eye(3),k,size,cv2.CV_32FC1)
        hashes={}
        for name in s['names']:
            out=inputs/'images'/name
            if not out.is_symlink():
                raw=Path(p50['scenes'][scene]['rgb'])/name
                with Image.open(raw) as im:
                    assert im.size==size
                    image=Image.fromarray(cv2.remap(np.asarray(im.convert('RGB')),mapx,mapy,cv2.INTER_LINEAR))
                stream=io.BytesIO();image.save(stream,format='PNG');value=stream.getvalue();blob(out,value)
                with out.open('r+b') as f:f.truncate(len(value))
            hashes[name]=sha(out)
            with Image.open(out) as im:assert im.size==size
        for n in s['sparse_names']:assert hashes[n]==m['image_sha256'][n]
        manifest={key:copy.deepcopy(m[key]) for key in ['schema','scene','part','width','height','K','distortion','source_distortion','rectified_once','input_domain']}
        manifest.update(names=s['names'],image_sha256=hashes,gt_extrinsics_used=False,training_rgb_only=True,setting='full_nonheldout',
            excluded_validation=s['validation'],excluded_test=s['test'],timestamp_policy='original filename/order retained; no duplicate removal')
        (inputs/'manifest.json').write_text(json.dumps(manifest,indent=2))
        s['input_manifest_sha256']=sha(inputs/'manifest.json')
        # Copy only already-frozen query references; common test excludes Full inputs.
        oldcase=ROOT/'results/n049_topology_followup_20261115/jobs'/f'{scene}__raw__s42'
        cp=read(oldcase/'protocol.json');z=npz(cp['evaluation_reference']);idx=[z['names'].tolist().index(n) for n in s['test']]
        arrays={key:(value[idx] if key in ['names','poses','K','distortion'] else value) for key,value in z.items()}
        npz_save(BASE/'jobs'/scene/'test_reference.npz',**arrays)
        s['test_reference_sha256']=sha(BASE/'jobs'/scene/'test_reference.npz')
        print(json.dumps(dict(stage='prepared_scene',scene=scene,inputs=len(s['names']),common_test=len(s['test']))),flush=True)
    protocol=dict(node='N051',created_at_ns=time.time_ns(),gpu=5,gpu_uuid=UUID,seed=42,scenes=scenes,runtime_changes=changes,
         queue_snapshot_sha256=sha(BASE/'runtime/n051_full_sparse.py'),
         evaluator_sha256={x.name:sha(x) for x in evalrt.iterdir() if x.is_file()},
         choice='Native repaired OptionB original/raw Full vs the exact saved Sparse native maps, no R/CEF continuation or Omega prior',
         evaluation='Same shared heldout RGB, full-image PSNR/standardSSIM/LPIPS-VGG, before/after100 frozen-map camera steps; Waymo fixed conditional reference',
         alignment='Global Sim3 from the same sparse-anchor filename set in each model; translation unit median adjacent shared-anchor baseline',
         information='Full RGB excludes all5 validation and shared test frames; no query RGB for SLAM. Inputs retain original sequence indices and Re10k duplicates.',
         failure_policy='No silent dropped frames or test-driven retuning; record tracking failures and abort unsafe/incomplete sequences.',
         scope='Part2 input-density control, not same total FLOPs: per-frame/tracking/mapping recipe fixed and extra Full work/time explicitly reported. No generators.')
    write(BASE/'protocol.json',protocol);write(BASE/'status.json',dict(stage='prepared',gpu=5,completed=[],map_generation=False))
    print(json.dumps(dict(stage='prepared',reserved_physical_bytes=reserved,scenes=3)),flush=True)


def activate_runtime(runtime):
    repo=runtime/'official'
    sys.path[:0]=[str(x) for x in [runtime/'site',runtime/'extras',repo,repo/'dust3r',repo/'dust3r/croco']]
    os.environ['PYTHONPATH']=os.pathsep.join(sys.path[:5])
    os.chdir(repo)


def frontend(scene,mode):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5';gpu()
    p=read(BASE/'protocol.json');assert sha(__file__)==p['queue_snapshot_sha256'];s=p['scenes'][scene]
    full=mode=='full';repeat=mode=='sparse_repeat';control=mode=='control'
    out=BASE/'jobs'/scene/mode if full or repeat else BASE/'smoke'/scene/mode
    runtime=Path(s['source_runtime'] if control else s['runtime']);source=Path(s['source_runtime'])
    prov=s['manifest_template']['provenance']['complete']['provenance']
    for n,h in prov['adapter_sha256'].items():assert sha(runtime/'official'/n)==h,(scene,n)
    if not control:
        for n,h in p['runtime_changes'][scene]['output_adapter_hashes'].items():assert sha(runtime/'official/utils'/n)==h
    assert sha(s['source_common_init'])==s['source_common_init_sha256']
    config=copy.deepcopy(s['source_config']);names=s['names'] if full else s['sparse_names'] if repeat else s['sparse_names'][:2]
    config.update(names=names,rgb=str(Path(s['input'])/'images'))
    config['Dataset'].update(dataset_path=s['input'],begin=0,end=len(names))
    config['model_params']['source_path']=s['input'];config['Results']['save_dir']=str(out)
    config['CommonInitialization']=dict(path=s['source_common_init'],create=False)
    assert config['Training']['single_thread'] and config['ScaleAuditPolicy']=='no_cutoff'
    activate_runtime(runtime)
    import torch
    from PIL import Image
    from utils.dataset import MonocularDataset
    from mast3r.model import AsymmetricMASt3R
    import course_system
    import diff_gaussian_rasterization as raster
    assert sha(raster._C.__file__)==s['renderer_sha256']
    class RGBSequence(MonocularDataset):
        def __init__(self,args,path,config):
            super().__init__(args,path,config);self.names=config['names'];self.num_imgs=len(self.names);self.rgb=Path(config['rgb'])
        def __getitem__(self,idx):
            with Image.open(self.rgb/self.names[idx]) as im:a=np.array(im.convert('RGB'),copy=True)
            assert a.shape[:2]==(self.height,self.width)
            return torch.from_numpy(a).permute(2,0,1).to(self.device).float()/255,None,torch.eye(4,device=self.device),None
    original=course_system.FrontEnd.record_pose
    started=time.monotonic()
    def record_pose(front,stage,view):
        original(front,stage,view)
        write(out/'heartbeat.json',dict(stage=stage,uid=int(view.uid),name=names[int(view.uid)],total=len(names),seconds=time.monotonic()-started,gpu=5))
    course_system.FrontEnd.record_pose=record_pose;course_system.load_dataset=RGBSequence
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.multiprocessing.set_start_method('spawn')
    write(out/'protocol.json',dict(scene=scene,mode=mode,config=config,source_runtime=s['source_runtime'],runtime=str(runtime),
         gt_used=False,query_rgb_used=False,initialization_sha256=s['source_common_init_sha256']))
    model=AsymmetricMASt3R.from_pretrained(str(runtime/'official_weights.pth')).to('cuda').eval()
    torch.cuda.reset_peak_memory_stats();course_system.SLAM(config,model,str(out))
    trajectory=npz(out/'trajectory.npz');assert trajectory['names'].tolist()==names and np.isfinite(trajectory['poses']).all()
    assert sha(s['source_common_init'])==s['source_common_init_sha256']
    write(out/'complete.json',dict(status='completed',names=names,scene=scene,mode=mode,config=config,seconds=time.monotonic()-started,
         map_sha256=sha(out/'gaussians.ply'),trajectory_sha256=sha(out/'trajectory.npz'),
         peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,gt_used=False,query_rgb_used=False))


def extend_pairing():
    """Before CUDA admission, add same-card/light-logging Sparse runtime controls."""
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not (BASE/'queue.lock').exists()
    p=read(BASE/'protocol.json');assert read(BASE/'status.json')['stage']=='prepared'
    for scene in SCENES:
        reserve_front(BASE/'jobs'/scene/'sparse_repeat',smoke=True)
        allocate(BASE/'jobs'/scene/'sparse_repeat_audit.json',1<<20)
    allocate(BASE/'heldout_duplicate_audit.json',2<<20)
    from PIL import Image
    import cv2
    duplicate_audit={}
    for scene,s in p['scenes'].items():
        root=Path(s['input']);query={};m=s['manifest_template']
        if scene=='waymo-405841':
            K=np.array(m['K']);dist=np.array(m['source_distortion'])
            mapx,mapy=cv2.initUndistortRectifyMap(K,dist,np.eye(3),K,(m['width'],m['height']),cv2.CV_32FC1)
        for name in s['validation']+s['test']:
            path=OLD/'evaluation_rgb'/scene/('validation' if name in s['validation'] else 'test')/'images'/name
            with Image.open(path) as im:a=np.asarray(im.convert('RGB'))
            if scene=='waymo-405841':a=cv2.remap(a,mapx,mapy,cv2.INTER_LINEAR)
            h=hashlib.sha256(a.tobytes()).hexdigest();query.setdefault(h,[]).append(name)
        collisions=[]
        for name in s['names']:
            with Image.open(root/'images'/name) as im:h=hashlib.sha256(np.asarray(im.convert('RGB')).tobytes()).hexdigest()
            if h in query:
                assert name not in s['sparse_names'],('shared sparse/query duplicate requires explicit paired split review',scene,name)
                collisions.append(dict(train=name,heldout=query[h],pixel_sha256=h))
        if collisions:
            quarantine=root/'quarantined_heldout_duplicates';quarantine.mkdir()
            for item in collisions:
                source=root/'images'/item['train'];dest=quarantine/item['train']
                assert source.parent==root/'images' and source.exists() and not dest.exists()
                source.rename(dest)  # Move only our new input/link, never its immutable source image.
            previous=len(s['names']);excluded={x['train'] for x in collisions}
            s['names']=[n for n in s['names'] if n not in excluded];s['input_frames']=len(s['names'])
            manifest=read(root/'manifest.json');manifest['names']=s['names']
            manifest['image_sha256']={n:manifest['image_sha256'][n] for n in s['names']}
            manifest['heldout_pixel_duplicate_exclusions']=collisions
            (root/'manifest.json').write_text(json.dumps(manifest,indent=2));s['input_manifest_sha256']=sha(root/'manifest.json')
        else:previous=len(s['names'])
        assert {x.name for x in (root/'images').iterdir()}==set(s['names'])
        duplicate_audit[scene]=dict(initial_full_count=previous,clean_full_count=len(s['names']),excluded=collisions,
            comparison_domain='exact RGB pixels in prepared training image domain; Waymo query rectified identically',original_files_unchanged=True)
    write(BASE/'heldout_duplicate_audit.json',dict(status='passed',scenes=duplicate_audit))
    deadline=time.monotonic()+30
    while any(x.stat().st_blocks*512<n for x,n in _reserved_capacities.items()) and time.monotonic()<deadline:os.sync();time.sleep(.5)
    assert all(x.stat().st_blocks*512>=n for x,n in _reserved_capacities.items())
    extra=sum(x.stat().st_blocks*512 for x in _reserved_capacities)
    storage=read(BASE/'storage.json');storage['same_card_sparse_control_added_physical_bytes']=extra
    storage['slots'] += [dict(path=str(x.relative_to(BASE)),capacity=n,physical=x.stat().st_blocks*512) for x,n in _reserved_capacities.items()]
    storage['actual_reserved_physical_bytes']+=extra;write(BASE/'storage.json',storage)
    p['choice']='Native repaired OptionB Full versus matched same-GPU5 Sparse repeats, both with identical light logging; saved historical Sparse maps retained for repeat audit'
    p['sparse_repeat_policy']='Same sparse RGB/init/config/seed on GPU5; compare hashes and cameras to saved maps, never overwrite history or select by test score'
    p['heldout_pixel_duplicate_exclusions']=duplicate_audit
    shutil.copyfile(__file__,BASE/'runtime/n051_full_sparse.py');p['queue_snapshot_sha256']=sha(BASE/'runtime/n051_full_sparse.py')
    write(BASE/'protocol.json',p)
    print(json.dumps(dict(stage='same_card_pairing_prepared',extra_physical_bytes=extra,total_reserved=storage['actual_reserved_physical_bytes'])),flush=True)


def sparse_repeat_audit(scene):
    p=read(BASE/'protocol.json');s=p['scenes'][scene];folder=BASE/'jobs'/scene/'sparse_repeat'
    prior=npz(Path(s['source_frontend'])/'trajectory.npz');now=npz(folder/'trajectory.npz')
    assert now['names'].tolist()==prior['names'].tolist()==s['sparse_names']
    write(BASE/'jobs'/scene/'sparse_repeat_audit.json',dict(scene=scene,
        saved_map_sha256=s['source_frontend_sha256']['gaussians.ply'],repeat_map_sha256=sha(folder/'gaussians.ply'),
        maps_byte_identical=s['source_frontend_sha256']['gaussians.ply']==sha(folder/'gaussians.ply'),
        camera_max_abs_error=float(np.max(np.abs(now['poses']-prior['poses']))),
        primary_comparison='new same-GPU5/light-logging Sparse repeat versus Full; historical files kept immutable'))


def verify_smoke():
    rows=[]
    for scene in SCENES:
        a=BASE/'smoke'/scene/'control';b=BASE/'smoke'/scene/'light'
        assert read(a/'complete.json')['status']==read(b/'complete.json')['status']=='completed'
        za=npz(a/'trajectory.npz');zb=npz(b/'trajectory.npz')
        for key in za:assert np.array_equal(za[key],zb[key]),(scene,key)
        assert sha(a/'gaussians.ply')==sha(b/'gaussians.ply'),scene
        rows.append(dict(scene=scene,map_byte_identical=True,trajectory_arrays_identical=True,
                         frames=2,map_sha256=sha(a/'gaussians.ply')))
    write(BASE/'preflight.json',dict(status='passed',paired_two_frame_controls=rows,
          conclusion='Disabling read-only telemetry and diagnostic NPZ output changes neither cameras nor Gaussian parameters on the matched prefixes.'))


def evaluate(scene,arm,phase):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    p=read(BASE/'protocol.json');s=p['scenes'][scene];out=BASE/'evaluation'/scene/arm/phase
    sys.path.insert(0,str(BASE/'evaluator/runtime'));sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    spec=importlib.util.spec_from_file_location('n051_eval',BASE/'evaluator/runtime/n050_CEF_full_eval.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    helper.ROOT=ROOT;helper.BASE=BASE/'evaluator';core,_=helper.load_core()
    core.write=write;core.read=read
    canonical=ROOT/'results/n049_topology_followup_20261115/jobs'/f'{scene}__raw__s42'
    cp=read(canonical/'protocol.json');d=npz(canonical/'data.npz',cp['data'])
    source=BASE/'jobs'/scene/('sparse_repeat' if arm=='sparse' else 'full')
    assert sha(source/'gaussians.ply')==read(source/'complete.json')['map_sha256']
    tr=npz(source/'trajectory.npz');indices=[tr['names'].tolist().index(n) for n in s['sparse_names']]
    estimated=tr['poses'][indices]
    unit=float(np.median(np.linalg.norm(np.diff(estimated[:,:3,3],axis=0),axis=1)))
    cp=copy.deepcopy(cp);cp['source']=str(source/'gaussians.ply');cp['source_sha256']=sha(cp['source'])
    cp['selection']['translation_unit']=unit;cp['evaluation_reference']=str(BASE/'jobs'/scene/'test_reference.npz')
    assert sha(cp['evaluation_reference'])==s['test_reference_sha256']
    d=copy.deepcopy(d);d['train_poses']=estimated
    if scene=='waymo-405841':cp['test_rgb']=str(P50/'scenes'/scene/'rgb')
    import torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    core._progress_path=out/'progress.json';core._heartbeat_path=out/'heartbeat.json'
    core._identity=dict(scene=scene,arm=arm,phase=phase,model=cp['source_sha256'],pose_steps=100,
                         reference=sha(cp['evaluation_reference']),anchors=s['sparse_names'])
    started=time.monotonic();result=core.evaluate_case(cp,d,cp['source'],0,estimated,phase)
    result.update(scene=scene,arm=arm,seconds=time.monotonic()-started,source_sha256=cp['source_sha256'],query_camera_unit=unit,
                  alignment='same shared sparse-anchor filename set for both input settings')
    assert sha(cp['source'])==cp['source_sha256'];write(out/'result.json',result)


def pose_audit(scene):
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(BASE/'evaluator/runtime'))
    from evaluate_foundation_geometry import fit_and_export
    from evaluate_waymo_reference import calibration_composition
    p=read(BASE/'protocol.json');s=p['scenes'][scene]
    RAW=ROOT/'results/adags_full_20261112/eval_raw';folder=RAW/{'dl3dv-2':'DL3DV-2','re10k-1':'Re10k-1','waymo-405841':'405841/FRONT'}[scene]
    refs={}
    if scene=='waymo-405841':
        correction=calibration_composition(folder/'calib/000000.txt')
        refs={n:np.loadtxt(folder/'gt'/Path(n).with_suffix('.txt'))@correction for n in s['names']}
    else:
        rows={r['image_name']:r for r in read(folder/'cameras.json')};conv=read(ROOT/'configs/foundation_eval_conventions_v1.json')[scene]
        for n in s['names']:
            row=rows[n];q=np.array(row['cam_quat']);q=np.roll(q,-1) if conv['selected_quaternion_layout']=='wxyz' else q
            t=np.eye(4);t[:3,:3]=Rotation.from_quat(q).as_matrix();t[:3,3]=row['cam_trans'];refs[n]=np.linalg.inv(t) if conv['selected_direction']=='w2c' else t
    allref=np.array([refs[n] for n in s['names']]);full=npz(BASE/'jobs'/scene/'full/trajectory.npz')
    assert full['names'].tolist()==s['names']
    _,fitall=fit_and_export(full['poses'],allref,allref)
    anchors=[s['names'].index(n) for n in s['sparse_names']];reference=allref[anchors]
    _,fitfull=fit_and_export(full['poses'][anchors],reference,reference)
    original=npz(BASE/'jobs'/scene/'sparse_repeat/trajectory.npz');_,fitsparse=fit_and_export(original['poses'],reference,reference)
    write(BASE/'jobs'/scene/'full_trajectory_audit.json',dict(scene=scene,full_all=fitall,full_shared_anchors=fitfull,sparse_shared_anchors=fitsparse,
         full_input_frames=len(s['names']),sparse_input_frames=len(s['sparse_names']),reference='conditional calibration-aware' if scene=='waymo-405841' else 'packaged'))


def report():
    p=read(BASE/'protocol.json');metrics=[];poses={};runs={}
    for scene in SCENES:
        poses[scene]=read(BASE/'jobs'/scene/'full_trajectory_audit.json')
        runs[scene]=dict(full=read(BASE/'jobs'/scene/'full/complete.json'),sparse=read(BASE/'jobs'/scene/'sparse_repeat/complete.json'),
                          saved_sparse_repeat_audit=read(BASE/'jobs'/scene/'sparse_repeat_audit.json'))
        for arm in ['sparse','full']:
            for phase in ['validation','test']:
                v=read(BASE/'evaluation'/scene/arm/phase/'result.json');assert v and v['status']=='completed'
                assert v['frozen_map'] and v['map_updates']==0
                for stage in ['before','after']:
                    metrics.append(dict(scene=scene,arm=arm,phase=phase,stage=stage,frames=len(v['rows']),**v['mean'][stage]))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics);blob(BASE/'metrics.csv',stream.getvalue().encode())
    write(BASE/'pose_metrics.json',poses);write(BASE/'summary.json',dict(status='completed',metrics=metrics,poses=poses,runtime=runs,
        scope=p['scope'],map_updates_during_evaluation=0,full_input_counts={k:v['input_frames'] for k,v in p['scenes'].items()}))


def queue():
    import fcntl
    with (BASE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=read(BASE/'protocol.json')
        state=read(BASE/'status.json');state.update(stage='running',pid=os.getpid(),gpu=5,completed=state.get('completed',[]));write(BASE/'status.json',state)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PROJ4_GPU='5',PROJECT_ROOT=str(ROOT),PROJ4_ROOT=str(ROOT),WAYMO_SCALE_POLICY='no_cutoff',
                 WAYMO_TRIAL_ARM='baseline',HF_HOME=str(ROOT/'.cache/huggingface'),TORCH_HOME=str(ROOT/'.cache/torch'),
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
                 CUDA_HOME=str(ROOT/'.envs/cuda12'),TMPDIR='/tmp/n051_full')
        libs=[str(ROOT/'.envs/cuda12/lib64'),str(ROOT/'.envs/cuda12/lib')]+[str(x) for x in (ROOT/'.envs/abc/lib').glob('python*/site-packages/nvidia/*/lib')]
        env['LD_LIBRARY_PATH']=':'.join(libs+[os.environ.get('LD_LIBRARY_PATH','')]);Path(env['TMPDIR']).mkdir(exist_ok=True)
        def child(action,scene,mode=None,arm=None,phase=None):
            tag='/'.join(x for x in [action,scene,mode,arm,phase] if x)
            if tag in state['completed']:return
            while gpu()>=100:state.update(stage='waiting_gpu5',current=tag);write(BASE/'status.json',state);time.sleep(15)
            state.update(stage='running',current=tag,at_ns=time.time_ns());write(BASE/'status.json',state)
            args=[str(ROOT/'.envs/n012/bin/python'),'-u',str(BASE/'runtime/n051_full_sparse.py'),action,'--scene',scene]
            localenv=dict(env)
            if action=='frontend':
                args+=['--mode',mode];folder=BASE/'jobs'/scene/mode if mode in ['full','sparse_repeat'] else BASE/'smoke'/scene/mode
                localenv.update(N051_OUTPUT=str(folder),PROJ4_TRACE_DIR=str(folder))
            else:
                args+=['--arm',arm,'--phase',phase];folder=BASE/'evaluation'/scene/arm/phase
                localenv.pop('N051_OUTPUT',None);localenv.pop('PROJ4_TRACE_DIR',None);localenv.pop('PYTHONPATH',None)
            logfile=folder/'run.log'
            with logfile.open('r+b') as sink:
                cap=logfile.stat().st_size;started=time.monotonic()
                process=subprocess.Popen(args,cwd=ROOT,env=localenv,stdin=subprocess.DEVNULL,stdout=sink,stderr=subprocess.STDOUT,start_new_session=True)
                failure=None
                while process.poll() is None:
                    time.sleep(2)
                    used=os.lseek(sink.fileno(),0,os.SEEK_CUR)
                    with logfile.open('rb') as reader:
                        reader.seek(max(0,used-16384));tail=reader.read(min(16384,used))
                    if used>=cap:failure='bounded worker log capacity exceeded'
                    elif b'Traceback (most recent call last)' in tail:failure='worker traceback, including possible backend exception'
                    elif time.monotonic()-started>10800:failure='worker exceeded3h bound'
                    if failure:
                        os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=15)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                        break
                rc=process.returncode
                assert not failure,(tag,failure)
                assert os.lseek(sink.fileno(),0,os.SEEK_CUR)<cap,tag
            assert rc==0,(tag,rc)
            state['completed'].append(tag);write(BASE/'status.json',state)
        try:
            for scene in SCENES:
                for mode in ['control','light']:child('frontend',scene,mode=mode)
            verify_smoke()
            for scene in SCENES:
                child('frontend',scene,mode='sparse_repeat');sparse_repeat_audit(scene)
                child('frontend',scene,mode='full');pose_audit(scene)
                for arm in ['sparse','full']:
                    for phase in ['validation','test']:child('evaluate',scene,arm=arm,phase=phase)
            report();state.update(stage='completed',current=None,finished_at_ns=time.time_ns());write(BASE/'status.json',state)
            with (BASE/'emergency.bin').open('r+b') as f:f.truncate(0)
        except BaseException:
            state.update(stage='failed',error=traceback.format_exc());write(BASE/'status.json',state);raise


install_append_guard()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','extend_pairing','queue','frontend','evaluate','report']);ap.add_argument('--scene',choices=SCENES)
    ap.add_argument('--mode',choices=['control','light','full','sparse_repeat']);ap.add_argument('--arm',choices=['sparse','full']);ap.add_argument('--phase',choices=['validation','test']);a=ap.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='extend_pairing':extend_pairing()
    elif a.action=='queue':queue()
    elif a.action=='frontend':frontend(a.scene,a.mode)
    elif a.action=='evaluate':evaluate(a.scene,a.arm,a.phase)
    else:report()
