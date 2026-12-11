# Reproducing the reported experiments

## Data and environments

Obtain `Project4.zip` from the course and set its path below. The preparation script verifies the checksum in `configs/sources.json` and exports only the training RGBs for the dense and sparse splits. Split definitions are in `configs/splits/`. The paths in this document are relative to the repository root unless specified otherwise.

```sh
python -m pip install Pillow numpy
python scripts/prepare_part12_server.py --archive /path/to/Project4.zip --execute
```

The standard renderer and Part 2 experiments used PyTorch 2.5.1 with CUDA 12.1 and torchvision 0.20.1. See [captured package versions](../configs/reconstruction_environment.json) and [Python dependencies](../requirements-abc.txt). Install a compatible compiler, CUDA toolkit and PyTorch build before compiling the standard renderer. Use separate environments for the geometry frontend, VGGT-Ω and GSFixer if their Torch or CUDA packages differ.

- Place the upstream 3DGS, VGGT, i3dgs and Depth Anything 3 checkouts under `vendor/`, using the names, URLs and commits in [sources.json](../configs/sources.json). Initialize upstream submodules at the pinned revisions. Standard 3DGS needs `diff-gaussian-rasterization` and `simple-knn`. The [compiler compatibility patch](../scripts/patch_upstream.py) adds the missing C++ integer header when required.
- VGGT reads the `facebook/VGGT-1B` `model.pt` pinned in `sources.json`. Download VGGT-Ω from ModelScope with `python scripts/download_omega_part12.py`. It verifies the SHA256 of the 416 Reproduction checkpoint. The [Ω initializer](../scripts/run_omega_part12.py) imports the [upstream VGGT-Ω package](https://github.com/facebookresearch/vggt-omega) from `vendor/vggt-omega` or the active Python environment.
- GSFixer uses Torch 2.5.1, diffusers 0.32.1, transformers 4.51.3 and accelerate 1.0.1. [The GSFixer manifest](../configs/gsfixer-probe.json) pins the code and CogVideoX, DINOv2, VGGT and GSFixer weights. Run `python scripts/download_gsfixer.py` in that environment to populate `.cache/gsfixer_weights/`. The [setup script](../scripts/setup_gsfixer_probe.sh) is the original overlay recipe and expects a base `.envs/abc` environment.

## Part 1. Dense initialization and 3DGS

Example for a single COLMAP arm. Use a free GPU available to your job.

```sh
python scripts/run_colmap.py --source data/part12_20261103/dl3dv-2/dense --output runs/part1/dl3dv_colmap/initialization
CUDA_VISIBLE_DEVICES=0 python scripts/train_standard_part12.py \
  --source runs/part1/dl3dv_colmap/initialization/scene \
  --output runs/part1/dl3dv_colmap/optimization --iterations 30000
```

For other arms, replace `run_colmap.py` with `run_vggt_part12.py` or `run_omega_part12.py`, using the corresponding weight path and a distinct output directory. All three initializers export a COLMAP-format `initialization/scene` for the same downstream optimizer. Table 6 uses held-out scores and ATE. Figure 10 uses training-view checkpoint PSNR. The metrics for these comparisons are under [`results/part1/`](../results/part1/).

## Part 2. Unposed tracking and refinement

The unposed frontend entry point accepts only training images. Use the i3dgs environment with the corresponding DA3 model under `.cache/weights/da3-base`.

```sh
CUDA_VISIBLE_DEVICES=0 python scripts/run_i3dgs.py \
  --source data/part12_20261103/dl3dv-2/sparse --output runs/part2/dl3dv_sparse
```

The archived Full/Sparse refinement and evaluation jobs are implemented by `n051_full_sparse.py`, `n053_full_CEF.py`, and `n050_CEF_full_eval.py`. These drivers expect the original CEF preparation trees and multiple per-stage environments. Their saved evaluation tables and geometry summaries are under [`results/part2/`](../results/part2/). Tables 8 and 9 use shared queries and training anchors within each scene. The fitted-pose columns are a diagnostic and use the held-out photographs for camera fitting with the map frozen.

## Part 3. Route B

The archived matched-budget trainer consumes a frozen CEF start, original training RGB, a paired camera trajectory for each repaired clip and each path's active Gaussian mask. The three-path design uses 49 frames per clip, one real image and one interior pseudo frame per update, and 3,000 updates per round. The fit uses 0.8 real MAE + 0.2 real D-SSIM, the additional per-image hinge, and pseudo loss 0.25 half-resolution MAE + 0.05 VGG-LPIPS. The auxiliary coefficient and learning rates come from each scene's protocol. The trainer retains the map and Adam state at the round boundary.

1. Use [`n064_inputs.py`](../scripts/n064_inputs.py) for the square DL3DV-2 and Re10K-1 controls and [`n064_targets.py`](../scripts/n064_targets.py) to pack repairs. The native Waymo input and overlap blending are implemented by [`n060_native_prepare.py`](../scripts/n060_native_prepare.py) and [`n060_native_targets.py`](../scripts/n060_native_targets.py). Generation uses the real endpoints, 50 DDIM steps and guidance 6.
2. For an exact replay, lay out the prepared inputs under `results/n064_cross_multisegment_20261118/<scene>` for DL3DV-2 and Re10K-1, or `results/n063_multisegment_20261118` for Waymo. The code checks `protocol.json`, `training_lock.json`, `split_lock.json`, `segments/<id>/trajectory.npz`, `segments/<id>/targets.npz`, `active/<id>.npz`, native renders and inference metadata against the recorded hashes. The run directory uses the files under [`experiments/matched6000/`](../experiments/matched6000/) plus the archived refresh driver. Run `train.py <scene> fixed 3000`, followed by `train.py <scene> fixed 6000`. For the refresh arm use the regenerated `round2/targets.npy` and its `refresh.json` proof, then run `train.py <scene> refresh 6000`.
3. Evaluate both the direct train-only Sim(3) alignment and the saved shared 100-step poses on the same held-out names. Re10K-1 uses the 162-view de-duplicated set in the report. KITTI-07 Table 5 uses the local poses obtained by interpolating BRPO's training-camera corrections over 180 views.

The training snapshot retains the archive's GPU and layout checks. The complete `refresh.py` orchestration and original prepared artifacts are needed for an exact end-to-end replay. The archive drivers are evidence of the implementation used and require those run directories. The included score check handles archived per-view records on a clean checkout.

## Appendix experiments

- Table S1 uses [`dl3dv_near_active_fit.py`](../scripts/dl3dv_near_active_fit.py) with three paths and disjoint endpoints. Both coverage and regional scores depend on the fixed CEF masks.
- Tables S2 and S6 vary the number of paths and the pseudo-loss weight with the budget specified in each caption. The released scores distinguish one repaired image per update from one repaired image per sampled path.
- Table S5 uses the transformer cache hooks and the same three DL3DV-2 paths and 6,000 update budget at each threshold. The SenCache replay in [`experiments/sencache/`](../experiments/sencache/) expects the cache checkpoints, input frames, and sensitivity table from the archived run.
- Table S7 uses the [relative-margin penalty](../scripts/n074_slack_hinge.py) with fixed Gaussians and 8,000 updates. The automatic weighting run is a separate diagnostic, with the recorded outputs in [`weight_feedback.json`](../results/part3/weight_feedback.json).
