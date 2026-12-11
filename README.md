# Video Repair and Camera Alignment in Sparse Gaussian Splatting

AIAA 3201 Project 4, Route B. Sicheng Liu and Jiahong Liu.

[Final report](report.pdf) · [Reproduction notes](docs/reproduce.md) · [Source inventory](source_inventory.json)

![DL3DV-2 crop comparison](figures/render_details.png)

The figure compares held-out crops from the CEF starting map, the three-path refinement, and a ten-path run with a higher supervision budget. All panels use shared fitted cameras.

| Report section | Main code | Recorded results |
| --- | --- | --- |
| Part 1, dense camera initialization | [COLMAP](scripts/run_colmap.py), [VGGT](scripts/run_vggt_part12.py), [VGGT-Ω](scripts/run_omega_part12.py), [standard 3DGS](scripts/train_standard_part12.py) | [Part 1 metrics and convergence](results/part1) |
| Part 2, full versus sparse input | [Unposed tracking entry](scripts/run_i3dgs.py), [full-input CEF archive driver](scripts/n053_full_CEF.py), [rendering and camera diagnostics](scripts/n050_CEF_full_eval.py) | [Full and sparse scores](results/part2) |
| Part 3, two rounds with three paths | [Matched 6,000-step training](experiments/matched6000/train.py), [trajectory rendering](scripts/n064_inputs.py), [target packing](scripts/n064_targets.py), [Waymo native crops](scripts/n060_native_generate.py) | [Waymo round-1 scores](results/part3/waymo_round1.csv), [KITTI-07 shared local poses](results/part3/kitti07_local.json) |
| Part 3 ablations | [TeaCache](scripts/gsfixer_teacache.py), [SenCache](scripts/gsfixer_sencache.py), [active selection](scripts/dl3dv_near_active_fit.py), [quadratic hinge](scripts/n074_slack_hinge.py) | [Coverage, weights, caching, and selection results](results/part3) |

## Demo videos

- DL3DV-2 compares CEF, the three-path refinement, and the higher-budget ten-path 8× refinement. [Download MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/DL3DV-2_ten_paths_8x_comparison.mp4)
- Waymo-405841 and Re10K-1 compare CEF, Round 1 at 3,000 updates, and Round 2 at 6,000 updates along a shared continuous playback path for each scene. [Waymo MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/Waymo-405841_Two_Round_Comparison.mp4) · [Re10K MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/Re10K-1_Two_Round_Comparison.mp4)

## Quick check on CPU

```sh
python scripts/check_report_scores.py
python scripts/prepare_part12_server.py --help
```

The score check recomputes the 174-view Waymo round-1 row and the DL3DV-2 cache comparisons from per-frame records. It also checks the three KITTI-07 rows scored at shared local poses. It uses the Python standard library and requires no weights.

Training uses Linux with an NVIDIA GPU. Obtain the course data through the course, then follow the [environment and weight instructions](docs/reproduce.md). Exact replays of the Part 2 and Part 3 experiments also need the CEF maps, prepared targets, masks and camera packs from the experiment archive.
