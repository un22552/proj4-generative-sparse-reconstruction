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

Scores are for the last reconstructed map shown in each video, evaluated on the report's test views. Each score cell lists PSNR (dB), SSIM, and LPIPS. The linked tables report the corresponding protocols and original runs.

| Scene and video | Test views | Final map shown | Report | Direct scores | Shared 100-step scores |
| --- | ---: | --- | --- | --- | --- |
| [DL3DV-2 MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/DL3DV-2_ten_paths_8x_comparison.mp4) | 290 | Ten paths, 8× | [Appendix Table S6](report.pdf#page=12) | — | 27.8377 / 0.89110 / 0.13662 |
| [Waymo-405841 MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/Waymo-405841_Two_Round_Comparison.mp4) | 174 | Round 2, 6,000 updates | [Table 4](report.pdf#page=6) | 19.3547 / 0.65850 / 0.44828 | 26.4263 / 0.84908 / 0.32967 |
| [Re10K-1 MP4](https://github.com/un22552/proj4-generative-sparse-reconstruction/releases/download/demo-videos/Re10K-1_Two_Round_Comparison.mp4) | 162 | Round 2, 6,000 updates | [Table 4](report.pdf#page=6) | 18.5142 / 0.66399 / 0.13386 | 29.0111 / 0.94462 / 0.06521 |

The DL3DV-2 ten-path 8× run uses 5,000 Adam updates and one repaired view from each of the ten paths per update. Its budget is 50,000 repaired-view loss evaluations and 50,000 real-view loss evaluations. The video compares CEF, three-path refinement, and ten-path 8× refinement at the saved shared 100-step fitted poses.

The Waymo and Re10K videos compare CEF, Round 1 at 3,000 updates, and Round 2 at 6,000 updates. Each scene's three renders share a smoothed continuous playback path. The scores use the archived direct and shared 100-step evaluation poses.

## Quick check on CPU

```sh
python scripts/check_report_scores.py
python scripts/prepare_part12_server.py --help
```

The score check recomputes the 174-view Waymo round-1 row and the DL3DV-2 cache comparisons from per-frame records. It also checks the three KITTI-07 rows scored at shared local poses. It uses the Python standard library and requires no weights.

Training uses Linux with an NVIDIA GPU. Obtain the course data through the course, then follow the [environment and weight instructions](docs/reproduce.md). Exact replays of the Part 2 and Part 3 experiments also need the CEF maps, prepared targets, masks and camera packs from the experiment archive.
