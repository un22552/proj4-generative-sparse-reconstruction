"""Frozen Part 1/2 heldout rendering. Never optimizes models, poses or exposure."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def projection(k, width, height, torch):
    p = torch.zeros(4, 4, device='cuda')
    p[0, 0], p[1, 1] = 2*k[0, 0]/width, 2*k[1, 1]/height
    p[0, 2], p[1, 2] = 2*k[0, 2]/width-1, 2*k[1, 2]/height-1
    p[2, 2], p[2, 3], p[3, 2] = 10000/(10000-.01), -10000*.01/(10000-.01), 1
    return p.T.contiguous()


class StandardRenderer:
    def __init__(self, folder):
        sys.path.insert(0, str(ROOT/'vendor/gaussian-splatting'))
        import torch
        from scene.gaussian_model import GaussianModel
        from gaussian_renderer import render
        self.torch, self.render_fn = torch, render
        self.model = GaussianModel(3)
        self.path = folder/'optimization/point_cloud/iteration_30000/point_cloud.ply'
        self.model.load_ply(str(self.path))
        self.pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
        self.description = 'pinned standard 3DGS native rasterizer; 30000-step final checkpoint; no exposure compensation'

    def render(self, pose, k, width, height):
        torch = self.torch
        view = torch.as_tensor(__import__('numpy').linalg.inv(pose), dtype=torch.float32, device='cuda').T.contiguous()
        proj = projection(k, width, height, torch)
        camera = SimpleNamespace(image_width=width, image_height=height,
            FoVx=2*math.atan(width/(2*k[0, 0])), FoVy=2*math.atan(height/(2*k[1, 1])),
            world_view_transform=view, full_proj_transform=view@proj,
            camera_center=torch.as_tensor(pose[:3, 3], dtype=torch.float32, device='cuda'))
        return self.render_fn(camera, self.model, self.pipe, torch.zeros(3, device='cuda'))['render'].clamp(0, 1)


class I3DGSRenderer:
    def __init__(self, folder):
        sys.path.insert(0, str(ROOT/'vendor/i3dgs'))
        import torch
        from scene.scene_model import SceneModel
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        self.torch, self.Settings, self.Rasterizer = torch, GaussianRasterizationSettings, GaussianRasterizer
        self.model = SceneModel.from_scene(str(folder), SimpleNamespace(render_tau=1., render_near_plane=.01, render_far_plane=10000.))
        # Use the synchronous official test hierarchy cut, without a viewer update thread.
        self.model.inference_mode = False
        self.path = folder/'hierarchy.ply'
        self.description = 'native i3dgs rasterizer; synchronous official test hierarchy cut tau=1; GT pinhole intrinsics; identity exposure (not serialized)'

    def render(self, pose, k, width, height):
        import numpy as np
        torch, model = self.torch, self.model
        center = torch.as_tensor(pose[:3, 3], dtype=torch.float32, device='cuda')
        view = torch.as_tensor(np.linalg.inv(pose), dtype=torch.float32, device='cuda').T.contiguous()
        model.hierarchy.update_cut_for_test(center, 1.)
        params = model._prepare_render_params(False, 1.)
        if params is None:
            return torch.zeros(3, height, width, device='cuda')
        xyz, opacity, dc, rest, scales, rotations = params
        settings = self.Settings(image_height=height, image_width=width,
            tanfovx=width/(2*k[0, 0]), tanfovy=height/(2*k[1, 1]), bg=torch.zeros(3, device='cuda'),
            scale_modifier=1., projmatrix=projection(k, width, height, torch),
            sh_degree=model.active_sh_degree, campos=center, prefiltered=False, debug=False)
        color, _, _, _ = self.Rasterizer(settings)(xyz, torch.zeros_like(xyz), opacity.sigmoid(), dc, rest,
            scales.exp(), torch.nn.functional.normalize(rotations, dim=-1), view)
        return color.clamp(0, 1)


def distortion_map(k, distortion, width, height):
    """Raw distorted pixels -> ideal pinhole pixels; overscan prevents clipped borders."""
    import cv2
    import numpy as np
    if not np.any(distortion):
        return k, width, height, None
    yy, xx = np.mgrid[:height, :width]
    pixels = np.stack([xx, yy], axis=-1).reshape(-1, 1, 2).astype(np.float64)
    ideal = cv2.undistortPoints(pixels, k, distortion, P=k).reshape(height, width, 2)
    if not np.isfinite(ideal).all():
        raise ValueError('Nonfinite distortion map')
    left = min(0, math.floor(float(ideal[..., 0].min()))-2)
    top = min(0, math.floor(float(ideal[..., 1].min()))-2)
    right = max(width, math.ceil(float(ideal[..., 0].max()))+3)
    bottom = max(height, math.ceil(float(ideal[..., 1].max()))+3)
    if right-left > 3*width or bottom-top > 3*height:
        raise ValueError('Unexpected distortion overscan')
    adjusted = k.copy()
    adjusted[0, 2] -= left
    adjusted[1, 2] -= top
    ideal[..., 0] -= left
    ideal[..., 1] -= top
    return adjusted, right-left, bottom-top, ideal.astype(np.float32)


def evaluate(role, scene, output):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import lpips
    from torch.nn import functional as F

    dest = output/role/scene
    protocol = json.loads((dest/'protocol.json').read_text())
    final = dest/'summary.json'
    if final.exists():
        raise FileExistsError('Refusing to overwrite prior evaluation')
    (dest/'renders').mkdir()
    (dest/'reference').mkdir()
    torch.set_grad_enabled(False)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    renderer = (StandardRenderer if role in ['colmap', 'vggt', 'vggt_omega'] else I3DGSRenderer)(Path(protocol['reconstruction']))
    # Import the same SSIM function for all four methods, without mixing renderer modules.
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('part12_standard_loss_utils', ROOT/'vendor/gaussian-splatting/utils/loss_utils.py')
    loss_module = module_from_spec(spec)
    spec.loader.exec_module(loss_module)
    perceptual = lpips.LPIPS(net='vgg').cuda().eval()
    data = np.load(dest/'evaluation_cameras.npz', allow_pickle=False)
    width, height = int(data['width']), int(data['height'])
    report = dict(status='running', role=role, scene=scene, physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        protocol=protocol, renderer=renderer.description, model_sha256=digest(renderer.path),
        metrics_definition={'PSNR':'arithmetic mean of per-image float RGB PSNR, range [0,1]',
                            'SSIM':'standard 3DGS 11x11 Gaussian SSIM, sigma1.5, zero padded',
                            'LPIPS':'lpips v0.1 VGG, input RGB mapped from [0,1] to [-1,1]',
                            'background':'black; no crop, mask, test exposure fit or pose refinement',
                            'distortion':'course Waymo calib OpenCV radial/tangential; pinhole overscan then remap to raw RGB grid',
                            'alignment':'single train-only Sim3; GT test poses and intrinsics transformed into model world'},
        source_sha256=digest(Path(__file__)), rows=[])
    final.write_text(json.dumps(report, indent=2)+'\n')
    preview = Image.new('RGB', (3*320, 3*250), 'white')
    draw = ImageDraw.Draw(preview)
    selected = set(np.linspace(0, len(data['names'])-1, 3, dtype=int).tolist())
    col = 0
    for index, name in enumerate(data['names'].tolist()):
        k, rw, rh, mapping = distortion_map(data['K'][index], data['distortion'][index], width, height)
        pred = renderer.render(data['poses'][index], k, rw, rh)
        if mapping is not None:
            array = pred.permute(1, 2, 0).cpu().numpy()
            array = cv2.remap(array, mapping[..., 0], mapping[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            pred = torch.as_tensor(array.copy(), device='cuda').permute(2, 0, 1).contiguous()
        with Image.open(Path(protocol['image_dir'])/name) as source:
            image = source.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            truth = torch.as_tensor(np.asarray(image).copy(), device='cuda', dtype=torch.float32).permute(2, 0, 1)/255
        assert pred.shape == truth.shape and torch.isfinite(pred).all()
        mse = F.mse_loss(pred, truth).item()
        row = dict(name=name, psnr=float(-10*np.log10(max(mse, 1e-12))),
                   ssim=float(loss_module.ssim(pred, truth)),
                   lpips=float(perceptual(pred[None]*2-1, truth[None]*2-1).item()),
                   render_resolution=[rw, rh])
        assert all(math.isfinite(row[key]) for key in ['psnr', 'ssim', 'lpips'])
        report['rows'].append(row)
        rendered = Image.fromarray((pred.permute(1, 2, 0).cpu().numpy()*255).round().clip(0, 255).astype('uint8'))
        rendered.save(dest/'renders'/name)
        image.save(dest/'reference'/name)
        if index in selected:
            preview.paste(image.resize((320, 230)), (col*320, 20))
            preview.paste(rendered.resize((320, 230)), (col*320, 270))
            error = (pred-truth).abs().mean(0).cpu().numpy()
            error_im = Image.fromarray((np.clip(error*5, 0, 1)*255).astype('uint8')).convert('RGB')
            preview.paste(error_im.resize((320, 230)), (col*320, 520))
            draw.text((col*320+5, 5), name+' PSNR %.2f'%row['psnr'], fill='black')
            col += 1
        final.write_text(json.dumps(report, indent=2)+'\n')
        print('EVAL_FRAME', role, scene, index+1, '/', len(data['names']), row, flush=True)
    assert [r['name'] for r in report['rows']] == protocol['test_names']
    torch.cuda.synchronize()
    report.update(status='success', frames=len(report['rows']),
        mean={key:float(np.mean([r[key] for r in report['rows']])) for key in ['psnr', 'ssim', 'lpips']},
        wall_seconds=time.perf_counter()-start, peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    # Check that evaluation did not modify checkpoint bytes.
    assert digest(renderer.path) == report['model_sha256']
    preview.save(dest/'comparison.jpg', quality=92)
    final.write_text(json.dumps(report, indent=2)+'\n')
    print('EVALUATION_SUCCESS', role, scene, report['mean'], flush=True)


def worker(role, output):
    from part12_eval_geometry import SCENES
    jobs = []
    for scene in SCENES:
        cmd = [sys.executable, str(Path(__file__).resolve()), '--role', role, '--scene', scene, '--output', str(output)]
        with (output/role/(scene+'.log')).open('x') as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        jobs.append(dict(scene=scene, exit_code=result.returncode))
        (output/role/'status.json').write_text(json.dumps(dict(role=role, jobs=jobs, status='running'), indent=2)+'\n')
    (output/role/'status.json').write_text(json.dumps(dict(role=role, jobs=jobs,
        status='success' if all(j['exit_code']==0 for j in jobs) else 'completed_with_failures'), indent=2)+'\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--role', choices=['colmap', 'vggt', 'i3dgs_dense', 'i3dgs_sparse', 'vggt_omega'])
    ap.add_argument('--scene', choices=['dl3dv-2', 're10k-1', 'waymo-405841'])
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--worker', action='store_true')
    a = ap.parse_args()
    if a.prepare:
        from part12_eval_geometry import prepare
        prepare(a.output.resolve(), roles=[a.role] if a.role else None,
                scenes=[a.scene] if a.scene else None, exist_ok=bool(a.scene))
    elif a.worker:
        worker(a.role, a.output.resolve())
    else:
        try:
            evaluate(a.role, a.scene, a.output.resolve())
        except BaseException as exc:
            p = a.output/a.role/a.scene/'failure.json'
            p.write_text(json.dumps(dict(status='failed', error=repr(exc), traceback=traceback.format_exc()), indent=2)+'\n')
            raise


if __name__ == '__main__':
    main()
