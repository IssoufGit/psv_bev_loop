# Sample run

The output of one `psv_eval` run per backend on MulRan Riverside02 (373 keyframes, 169 of
them revisits), with the default parameters and the default vocabulary. It shows what the tools write without downloading MulRan. It was made with the
commands of [docs/reproducing_the_paper.md](../../docs/reproducing_the_paper.md), section 1:

```bash
build/tools/psv_eval --features work/Riverside02 --backend dbow --out Riverside02_dbow
build/tools/psv_eval --features work/Riverside02 --backend hbst --out Riverside02_hbst
uv run scripts/plot_pr.py Riverside02_dbow Riverside02_hbst --labels BoW HBST \
    --title "MulRan Riverside02" --out pr.png
uv run scripts/plot_pr.py Riverside02_dbow Riverside02_hbst --labels BoW HBST \
    --title "MulRan Riverside02" --vs-threshold --out pr_threshold.png
uv run scripts/plot_pr.py Riverside02_dbow Riverside02_hbst --labels BoW HBST \
    --title "MulRan Riverside02" --tp-vs-threshold --out tp_threshold.png
```

| | max F1 (at inlier threshold) | recall at 100% precision | average precision |
|---|---|---|---|
| BoW (`dbow`) | 0.838 (114) | 0.698 | 0.876 |
| HBST (`hbst`) | 0.833 (96) | 0.692 | 0.802 |

RANSAC is randomly seeded, so a new run differs by a few detections
([docs/evaluation.md](../../docs/evaluation.md), section 8).

## Files of a run folder

| File | Content |
|---|---|
| `detections.csv` | the best verified candidate of each query keyframe, before any threshold: `query_kf`, `match_kf`, summed `inliers`, and the estimated transform `dx`, `dy` (m), `yaw_deg` |
| `ground_truth.csv` | for each query: whether it is a revisit, the nearest earlier keyframe outside the exclusion window and its distance (-1 when there is none) |
| `pr_curve.csv` | TP, FP, FN, precision, recall and F1 at each of the 50 inlier thresholds |
| `summary.yaml` | max F1 and its threshold, recall at 100% precision, average precision, and the time per query |
| `timings.csv` | per query: number of candidates, search and verification time (ms) |
| `config.yaml` | the parameters of the run |
| `eval_info.yaml` | tool version, date, inputs, backend, number of detections, run time |

docs/evaluation.md defines every number. The plots of both runs are `pr.png` (precision against
recall), `pr_threshold.png` (precision and recall against the inlier threshold per layer) and
`tp_threshold.png` (true positives against the inlier threshold per layer).

The paths in `eval_info.yaml` are relative to the repository root. After extracting
Riverside02 to `work/Riverside02` (docs/reproducing_the_paper.md), `psv_score` re-scores a
sample run with other settings, for example:

```bash
build/tools/psv_score --run examples/sample_run/Riverside02_dbow --distance 10 --out results/d10
```
