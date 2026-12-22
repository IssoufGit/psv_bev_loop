# Running the paper's evaluation

This page shows how to run the loop closure evaluation of the IFAC AGRICONTROL 2025 paper
(PSV-LCD) on MulRan Riverside02 with the tools, and how the result compares with the paper's
figures.

## 1. Run it

Build the tools (README, "Installation"), get the MulRan Riverside02 ROS 2 bag, then run
the commands below. They use the defaults of `config/psv_config.yaml`.

```bash
uv run scripts/mulran_bag_to_folder.py /path/to/MulRan/Riverside02 data/Riverside02
build/tools/psv_extract --dataset generic --input data/Riverside02 --out work/Riverside02
build/tools/psv_eval --features work/Riverside02 --backend dbow --out results/Riverside02_dbow
build/tools/psv_eval --features work/Riverside02 --backend hbst --out results/Riverside02_hbst
uv run scripts/plot_metrics.py results/Riverside02_dbow results/Riverside02_hbst \
    --labels BoW HBST --out results/Riverside02_plots
```

`psv_eval` uses `vocab/sv_vocab.dbow` by default and warns that it was trained on BEV images
with other parameters (section 4).

## 2. Results

TP / FP / FN at four of the 50 thresholds. `Threshold` is the minimum number of inliers summed
over the agreeing layers (docs/evaluation.md), i.e. 3 tau. The ranges for this repository are
over six runs; one of them is the sample run in `examples/sample_run/`.

| Threshold | BoW, paper | BoW, this repo | HBST, paper | HBST, this repo |
|---|---|---|---|---|
| 6 | 127 / 41 / 27 | 132-137 / 80-92 / 11-19 | 132 / 27 / 33 | 130-134 / 47-58 / 28-32 |
| 102 | 117 / 2 / 48 | 122-126 / 10-14 / 40-45 | 125 / 3 / 45 | 125-128 / 10-12 / 40-42 |
| 204 | 109 / 0 / 57 | 91-94 / 0 / 75-78 | 118 / 0 / 53 | 92-97 / 0 / 72-77 |
| 300 | 86 / 0 / 80 | 61-62 / 0 / 107-108 | 99 / 0 / 72 | 59-63 / 0 / 106-110 |

| | max F1 | recall at 100% precision |
|---|---|---|
| BoW, paper | 0.84 | 0.68 |
| BoW, this repo | 0.82-0.84 | 0.65-0.70 |
| HBST, paper | 0.84 | 0.71 |
| HBST, this repo | 0.83-0.85 | 0.69-0.73 |

Counts change by a few detections from run to run, because RANSAC is randomly seeded
(docs/evaluation.md, section 8). The tools are a cleaned-up implementation of the code used
for the paper, so their numbers are close to the paper's but not identical.

*Threshold 6 is the operating point of Table 1.* The paper's tau is a number of inlier matches
per BEV layer. A detection is verified on three layers, so the threshold on its summed inliers
is 3 tau: Table 1's tau = 2 is the summed threshold 6. MapClosures matches a single image, and
tau = 2 is its threshold too, so both methods are compared at the same number of inlier
matches per image. `plot_metrics.py` draws the paper's figures: `pr.png` (Fig. 3a),
`tp_threshold.png` (Fig. 3b) and `pr_threshold.png` (Fig. 4), the last two against tau =
threshold / 3. Table 1 gives BoW precision 0.75, recall 0.84, TP 128 and HBST 0.87, 0.77, 133.
This repository gives BoW 0.59-0.63, 0.87-0.93, TP 132-137 and HBST 0.69-0.74, 0.80-0.82, TP
130-134.

## 3. Settings

The defaults of `config/psv_config.yaml` are the parameters of the paper (Section 4):

| Paper | Meaning | Value | Config key |
|---|---|---|---|
| r_f | BEV pixel size | 0.3 m | `bev.grid_step` |
| r_c | coarse cell for the local ground height | 1.5 m | `bev.layer_coarse_step` |
| h1, h2, h3 | layer thicknesses | 0.5, 1.0, 1.0 m | `bev.layer_heights` |
| theta_th | yaw agreement between layers | 0.17 rad = 9.74° | `verification.layer_angle_tol_deg` |
| d_th | translation agreement between layers | 1.25 m | `verification.layer_dist_tol` |
| tau | inlier threshold per layer (Table 1); summed over the three layers: 3 tau | 2 (summed: 6) | `evaluation.inlier_threshold_min` |
| n | scans per local map | 25 | `keyframes.scans_per_keyframe` |
| l | distance threshold for a true loop | 25 m | `evaluation.distance_threshold` |

The other settings are the defaults too; `config/psv_config.yaml` lists them. One of them,
`verification.ransac_min_inliers` (2), is the RANSAC minimum per layer during verification: a
layer is used only if its pose has more than 2 inliers.

## 4. The vocabulary's BEV parameters

The vocabulary was trained on BEV images made with grid 0.25 m, range 50 m, layers
0.5/1.5/2.5 m and coarse step 2.0 m. The evaluation uses the paper's 0.30 m, 100 m,
0.5/1.0/1.0 m and 1.5 m. The paper's results were obtained with this combination, so the
defaults keep it, and `psv_eval` warns about it. For new work, train a vocabulary on
features extracted with the configuration you evaluate with (README, step 2).
