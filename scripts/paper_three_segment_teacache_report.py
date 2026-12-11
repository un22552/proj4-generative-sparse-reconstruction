"""Aggregate finished matched runs. Times are wall seconds, metrics are frame means."""
from pathlib import Path
import json
import sys

root=Path(sys.argv[1])
arms=('off','tea010')
segments=('early','middle','late')
views=('train_only_sim3','fixed_after100')
metrics=('psnr','ssim','lpips')

def read(path):
    return json.loads(path.read_text())

def scores(rows):
    assert len(rows)==290 and len(set(row['name'] for row in rows))==290
    return {view:{metric:sum(row[view][metric] for row in rows)/len(rows)
                  for metric in metrics} for view in views}

def subtract(left,right):
    return {v:{m:left[v][m]-right[v][m] for m in metrics} for v in views}

summary={}
for arm in arms:
    folder=root/arm
    clips={}
    for sid in segments:
        seg=folder/'segments'/sid
        info=read(seg/'whole/inference.json')
        cache=info['tea']
        clips[sid]=dict(generation_seconds=read(folder/f'generate_{sid}.time.json')['seconds'],
                        inference_seconds=info['seconds_inference'],
                        denoising_seconds=cache['denoising_span_seconds'],
                        full_block_passes=cache['full_block_passes'],
                        forward_calls=cache['transformer_forward_calls'],
                        packing_seconds=read(folder/f'pack_{sid}.time.json')['seconds'],
                        original_parity=read(seg/'parity.json'))
    timing={k:sum(c[k] for c in clips.values()) for k in clips['early'] if k!='original_parity'}
    timing['training_seconds']=sum(read(folder/f'train_{n}.time.json')['seconds'] for n in (3000,6000))
    timing['generation_to_trained_model_seconds']=sum(timing[k] for k in ('generation_seconds','packing_seconds','training_seconds'))
    rows=read(folder/'fixed6000_per_view.json')
    baseline=Path(read(folder/'design.json')['paper_baseline'])/'dl3dv-2'
    archived=read(baseline/'per_view/fixed6000.json')
    assert [r['name'] for r in rows]==[r['name'] for r in archived]
    summary[arm]=dict(clips=clips,timing=timing,means=scores(rows),delta_from_archived=subtract(scores(rows),scores(archived)))
off,tea=(summary[a] for a in arms)
summary['cache_minus_off']=subtract(tea['means'],off['means'])
summary['speedups']={k:off['timing'][k]/tea['timing'][k] for k in ('denoising_seconds','inference_seconds','generation_seconds','generation_to_trained_model_seconds')}
summary['block_pass_reduction']=1-tea['timing']['full_block_passes']/off['timing']['full_block_passes']
target=root/'summary.json'
temp=target.with_suffix('.tmp')
temp.write_text(json.dumps(summary,indent=2,allow_nan=False))
temp.replace(target)
