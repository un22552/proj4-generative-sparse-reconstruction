"""Official GSFixer native720 inference, one mode per process, fixed seed and inputs."""
from pathlib import Path
import os,sys,json,hashlib,io,time,gc
import numpy as np
from PIL import Image
import torch
R=Path(os.environ['PROJECT_ROOT']);B=R/'results/n060_cef_part3_20261117/native_pilot';mode=sys.argv[1];assert mode in ['low','left','right'];assert os.environ['CUDA_VISIBLE_DEVICES']=='6'
p=json.loads((B/'protocol.json').read_text());assert not (B/mode/'inference.json').exists();assert json.loads((B/'input_audit.json').read_text())['status']=='passed'
V=R/'vendor/gsfixer/Restoration';sys.path[:0]=[str(V/'examples/gsfixer'),str(V/'vggt')]
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from transformers import AutoModel,T5EncoderModel,T5Tokenizer
from diffusers import AutoencoderKLCogVideoX,DDIMScheduler
from crosstransformer3d import CogVideoXCrossTransformer3DModel
from pipeline_cogvideox_video2video_control import CogVideoXVideoToVideoControlPipeline
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as fh:
  for b in iter(lambda:fh.read(8<<20),b''):h.update(b)
 return h.hexdigest()
weights=R/'.cache/gsfixer_weights';base=weights/'CogVideoX-5b-I2V';torch.set_num_threads(4);dtype=torch.bfloat16
torch.manual_seed(42);np.random.seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.reset_peak_memory_stats();start=time.monotonic()
files=[B/mode/'control'/f'{j:03d}.png' for j in range(49)];assert all(Image.open(f).size==(720,480) for f in files)
with torch.inference_mode():
 images=load_and_preprocess_images([str(files[0]),str(files[-1])]).cuda();enc=AutoModel.from_pretrained(weights/'dinov2-with-registers-large',local_files_only=True).cuda().eval();dino=enc(images).last_hidden_state[:,5:,:].to(dtype);del enc;gc.collect();torch.cuda.empty_cache()
 enc=VGGT();enc.load_state_dict(torch.load(weights/'VGGT-1B/model.pt',map_location='cpu',weights_only=True));enc.cuda().eval()
 with torch.autocast('cuda',dtype=dtype):f,patch=enc.aggregator(images[None]);geom=f[-1][:,:,patch:,:].squeeze(0).to(dtype)
 del enc,f,images;gc.collect();torch.cuda.empty_cache()
 transformer,loading=CogVideoXCrossTransformer3DModel.from_pretrained(weights/'GSFixer',torch_dtype=dtype,local_files_only=True,output_loading_info=True)
 assert not any(loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs'])
 vae=AutoencoderKLCogVideoX.from_pretrained(base,subfolder='vae',torch_dtype=dtype,local_files_only=True);text=T5EncoderModel.from_pretrained(base,subfolder='text_encoder',torch_dtype=dtype,local_files_only=True);token=T5Tokenizer.from_pretrained(base,subfolder='tokenizer',local_files_only=True)
 pipe=CogVideoXVideoToVideoControlPipeline(vae=vae,tokenizer=token,text_encoder=text,transformer=transformer,scheduler=DDIMScheduler.from_pretrained(base,subfolder='scheduler',local_files_only=True));pipe.enable_model_cpu_offload(gpu_id=0);pipe.vae.enable_tiling();pipe.vae.enable_slicing()
 frames=torch.stack([torch.from_numpy(np.array(Image.open(f)).copy()).float()/127.5-1 for f in files]);control=frames.permute(3,0,1,2)[None]
 print('inference_start',mode,flush=True);t0=time.monotonic()
 result=pipe(ref_image=control[:,:,[0,48]],ref_dino_latents=dino,ref_vggt_latents=geom,prompt=p['caption']+' High quality, clear view, detailed.',negative_prompt='Low quality, low resolution, watermark, solid background, distortion, strange trajectory.',height=480,width=720,num_frames=49,generator=torch.Generator(device='cuda').manual_seed(42),guidance_scale=6.,num_inference_steps=50,control_video=control).frames[0]
 seconds=time.monotonic()-t0;assert len(result)==49;outputs=[]
 for j,im in enumerate(result):
  assert im.size==(720,480);buf=io.BytesIO();im.save(buf,format='PNG');name=f'{mode}/generated/{j:03d}.png';assert len(buf.getvalue())<=p['slots'][name]
  with (B/name).open('r+b') as f:f.write(buf.getvalue());f.truncate(len(buf.getvalue()));f.flush();os.fsync(f.fileno())
  outputs.append(dict(file=name,sha256=sha(B/name)))
 report=dict(status='completed',mode=mode,seed=42,frames=49,steps=50,cache=False,seconds_inference=seconds,seconds_total=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),controls=[sha(f) for f in files],outputs=outputs,loading=loading,script_sha=sha(Path(__file__)),weight_config_sha=sha(weights/'GSFixer/config.json'))
 (B/mode/'inference.json').write_text(json.dumps(report,indent=2));print('completed',mode,seconds,flush=True)
