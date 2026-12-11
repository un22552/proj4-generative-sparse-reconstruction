"""Match scratch capacity and captured BA shapes to the actual bootstrap views."""
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'vendor/i3dgs/poses/pose_initializer.py'
s=path.read_text()
old='        npts_per_cam = npts // n_cams\n        n_total = desc_kpts_list[0].num_kpts'
new='''        npts_per_cam = npts // n_cams
        # A short sequence can bootstrap with fewer cameras than configured.
        # Its per-camera index range then exceeds the preallocated capacity.
        if self._bp_aligned.numel() < npts_per_cam:
            self._bp_aligned = torch.arange(npts_per_cam, device="cuda")
        n_total = desc_kpts_list[0].num_kpts'''
if old in s: s=s.replace(old,new)
elif new not in s: raise RuntimeError('Unexpected bootstrap problem builder')
old_args='        self.n_kpts_pool = self.num_kpts\n        self.miniba_bootstrap = MiniBA('
new_args='        self.n_kpts_pool = self.num_kpts\n        self._bootstrap_args = args\n        self.miniba_bootstrap = MiniBA('
if old_args in s: s=s.replace(old_args,new_args)
elif new_args not in s: raise RuntimeError('Unexpected bootstrap constructor')
old_call='        npts = self.num_pts_miniba_bootstrap\n'
new_call='''        npts = self.num_pts_miniba_bootstrap
        if self.miniba_bootstrap.n_cams != n_cams:
            # Captured CUDA graphs require the actual camera/observation shapes.
            args = self._bootstrap_args
            self.miniba_bootstrap = MiniBA(
                n_cams, npts, n_cams,
                optimize_focal=not args.fix_focal,
                optimize_3Dpts=True, make_cuda_graph=True,
                outlier_mad_scale=5.0, outlier_threshold=20*self.max_pnp_error,
                iters=args.iters_miniba_bootstrap,
            )
'''
if new_call not in s:
    if old_call not in s: raise RuntimeError('Unexpected bootstrap call')
    s=s.replace(old_call,new_call)
path.write_text(s)
print('Bootstrap index capacity and BA graph shapes follow actual camera count')
