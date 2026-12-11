"""Rank DL3DV segments from the initial CEF and sparse training cameras."""
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

from dl3dv_middle_bottleneck import regions
from dl3dv_ten_fit import B, OLD, model, read, train, write


def rank_intervals():
    train.setup_gpu()
    cv2.setNumThreads(1)
    renderer = model()
    original_render = renderer.render_fn
    trajectories = [dict(np.load(B / 'completed_pair' / 'pool' / str(i) / 'trajectory.npz')) for i in range(10)]
    names = read(OLD / 'protocol.json')['source']['names']
    xyz = renderer.model.get_xyz

    def render(pose, intrinsics, colors):
        fields = {}
        def override(*args, **kwargs):
            out = original_render(*args, **kwargs, override_color=colors)
            fields['depth'] = out['depth'][0]
            return out
        renderer.render_fn = override
        try:
            image = renderer.render(pose, intrinsics, 256, 256)
            return image, fields['depth']
        finally:
            renderer.render_fn = original_render

    support = torch.zeros_like(xyz[:, 0])
    for index in range(11):
        traj = trajectories[min(index, 9)]
        j = 0 if index < 10 else -1
        colors = torch.full_like(xyz, 0.5, requires_grad=True)
        image, _ = render(traj['poses'][j], traj['K'][j], colors)
        mass = torch.autograd.grad(image[0].sum(), colors)[0][:, 0]
        assert torch.allclose(mass.sum(), 2 * image[0].sum(), rtol=2e-4)
        support += (mass >= 0.1).float()
    colors = torch.stack([torch.ones_like(support), 1 / (1 + support), torch.zeros_like(support)], 1)
    rows = []
    with torch.no_grad():
        for index, traj in enumerate(trajectories):
            views = []
            for pose, intrinsics in zip(traj['poses'], traj['K']):
                image, inv_depth = render(pose, intrinsics, colors)
                alpha, weak, _ = image.cpu().numpy()
                views.append(dict(pose=pose, k=intrinsics, alpha=alpha,
                                  z=alpha / np.maximum(inv_depth.cpu().numpy(), 1e-8),
                                  risk=1 - alpha + weak))
            values = []
            for view in views[1:-1]:
                occ = regions(view, [views[0], views[-1]])['occluded']
                values.append([occ.mean(), (occ * view['risk']).mean(), view['risk'].mean()])
            area, score, global_risk = map(float, np.mean(values, axis=0))
            rows.append(dict(index=index, endpoints=names[index:index+2], area=area,
                             score=score, global_risk=global_risk))
    def best(key, disjoint):
        triples = [c for c in combinations(range(10), 3) if not disjoint or min(np.diff(c)) >= 2]
        return max(triples, key=lambda c: sum(rows[i][key] for i in c))
    result = dict(rows=rows, rankings={k:dict(top=best(k,False), disjoint=best(k,True))
                                       for k in ('area','score','global_risk')})
    out = Path.cwd() / 'ranking.json'
    write(out, result)
    print(result)


if __name__ == '__main__':
    rank_intervals()
