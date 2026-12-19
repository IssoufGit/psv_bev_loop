# How `psv_eval` measures loop closure detection

This page defines exactly what `psv_eval` counts, so that the numbers in `pr_curve.csv` and
`summary.yaml` can be interpreted and compared. The protocol follows Section V of
Jiang & Shen, *Contour Context: Abstract Structural Distribution for 3D LiDAR Loop Detection
and Metric Pose Estimation*, ICRA 2023.

## 1. Setting and symbols

`psv_extract` turns the sequence into keyframes numbered `0, 1, ..., n-1` in driving order
(see `keyframes.csv`). Throughout this page:

- `q` is the index of the **query** keyframe, the one we try to recognise.
- `j` is the index of an earlier keyframe that could be its loop (a **candidate**), with `j < q`.
- `p_k` is the position (x, y, z) of keyframe `k`: the position of its reference scan, in
  metres, from the ground-truth poses.
- `W` is the **exclusion window** (`evaluation.exclusion_window`, default 5). Only candidates
  with `q - j > W` count.
- `d` is the **distance threshold** (`evaluation.distance_threshold`, default 25 m).
- `tau` is the **inlier threshold**: the minimum number of verification inliers a detection
  needs to be accepted. It is swept to draw the precision-recall curve.

Every keyframe is used once as a query against all earlier keyframes. This simulates a robot
that, at keyframe `q`, has only seen keyframes `0..q-1`.

## 2. Why an exclusion window?

Consecutive keyframes overlap on purpose (12 of their 25 scans, see `keyframes` in
`config/psv_config.yaml`). A new keyframe starts every `25 - 12 = 13` used scans, and used
scans are at least `scan_spacing = 1 m` apart. So on a straight road, keyframe `q-1` is about
13 m from keyframe `q`, which is closer than `d = 25 m`. Without the window, nearly every
keyframe would have a "loop" with the keyframe just before it: trivial matches, not loop
closures. With `W = 5`, a candidate must be at least 6 keyframes older. When driving straight
that is about 6 x 13 = 78 m back (illustrative number), so the place really has to be revisited.

## 3. Ground truth

A query `q` **has a revisit** if some valid candidate lies within `d`:

    revisit(q)  <=>  there is a j with q - j > W and ||p_q - p_j|| < d.

`ground_truth.csv` lists, for each query, `has_revisit`, the nearest valid candidate
`nearest_kf`, and its distance `nearest_dist_m`. The number of queries with a revisit is
`queries_with_revisit` in `summary.yaml`: the positives of the evaluation.

## 4. What the detector returns

For each query, the candidate search returns up to 20 candidates `j` with `q - j > W`. DBoW
ranks them by bag-of-words similarity; HBST by descriptor matches. Each candidate is then
checked by **geometric verification** (section 7), which accepts or rejects it and counts its
**inliers**. Among the accepted candidates, the one with the most inliers is kept:

    j*(q) = the accepted candidate with the most inliers,   n(q) = its number of inliers.

These pairs, before any threshold, are `detections.csv`. A query appears there at most once.

## 5. Counting at one inlier threshold tau

A detection is **accepted** at threshold `tau` if `n(q) >= tau`. Each query is then classified
as follows:

- **TP** (true positive): accepted, and `||p_q - p_j*|| < d`. The detected place is the same place.
- **FP** (false positive): accepted, and `||p_q - p_j*|| >= d`. A wrong place was reported.
- **FN** (false negative): not accepted (no detection, or `n(q) < tau`), but `revisit(q)` is true.
- Not accepted and no revisit is a true negative. True negatives are not used.

A query with a revisit and a wrong accepted detection counts once, as FP. This is the rule of
the reference protocol: the system made one decision for that query, and it was wrong.

From these counts:

    precision = TP / (TP + FP)     (fraction of reported loops that are correct)
    recall    = TP / (TP + FN)     (fraction of revisits that were found)

**F1** combines both into one number. It is their harmonic mean, which is low if either
one is low:

    F1 = 2 / (1/precision + 1/recall) = 2 * precision * recall / (precision + recall)

The harmonic mean is used because loop closure cannot trade one for the other freely. A single
false loop can corrupt a SLAM map, and finding no loops leaves drift uncorrected, so a method
must be good at both.

## 6. The precision-recall curve and the summary numbers

Raising `tau` accepts fewer detections. Precision usually goes up (only well-supported loops
remain) and recall goes down. `pr_curve.csv` lists the counts for `inlier_threshold_count` values of
`tau`, evenly spaced from `inlier_threshold_min` to `inlier_threshold_max` and rounded to integers
(default: 50 values from 6 to 300).

`summary.yaml` reduces the curve to three numbers:

- `max_f1`: the best F1 over the thresholds, and the threshold that reaches it.
- `recall_at_100_precision`: the highest recall among thresholds with no false positive
  (FP = 0, TP > 0). This is the most relevant number for SLAM, where a false loop is costly.
- `average_precision` (AP): the area under the precision-recall curve. The points are
  sorted by recall `r_1 <= r_2 <= ...`. Precision is first made non-increasing in recall:
  `P(r_i) = max over k >= i of precision_k`. This removes the zig-zags of a finite sweep and
  answers "what precision can I get at recall at least r_i". Then the area is summed as
  rectangles:

      AP = sum_i (r_i - r_{i-1}) * P(r_i),   with r_0 = 0.

  If the precision is 1 everywhere, AP equals the largest recall reached.

### Worked example (illustrative numbers)
Take 10 keyframes, 6 of which have a revisit. At `tau = 20` the detector accepts 5 queries:
4 within `d` of their match and 1 farther away. So TP = 4 and FP = 1. Of the 6 revisits, 4 were
found. One of the remaining 2 belongs to the FP query, which counts only as FP. The other was
missed, so FN = 1.

    precision = 4 / (4 + 1) = 0.80,  recall = 4 / (4 + 1) = 0.80,  F1 = 0.80.

At `tau = 60` the FP and one TP fall below the threshold: TP = 3, FP = 0, FN = 3. That gives
precision 1.0, recall 0.5 and F1 0.67, and `recall_at_100_precision` = 0.5 for these two
thresholds.

## 7. Geometric verification (what an "inlier" is)

Verification is done by `PSV_BEV_LOOP::geometricVerification` in `include/psv_bev_loop.hpp`.
Each BEV layer `l` (0, 1, 2) is handled separately:

1. ORB descriptors of the query and the candidate are matched by Hamming distance (the
   number of differing bits out of 256): each query descriptor gets its nearest candidate
   descriptor. All matches go to RANSAC, as in the paper. Two options, both off by default,
   change this (measured below):
   - `cross_check_matches: true` keeps a match only if the candidate descriptor's own
     nearest query descriptor is the same one (a mutual match).
   - `prune_matches: true` discards matches with a distance above the midpoint
     `(d_min + d_max) / 2` of the layer's match distances. Pruning removes weak but correct
     matches too, so it lowers the inlier counts of true loops.
2. Matched keypoints are converted from pixels to metres in their keyframe's local frame
   (see docs/file_formats.md): `a_i` in the query map, `b_i` in the candidate map.
3. RANSAC estimates the 2D rigid transform `b ≈ R a + t` (rotation `R` by the yaw angle,
   translation `t`). It fits two random matches, `ransac_iterations` times (210). The best
   fit is the one with
   the most matches satisfying `||R a_i + t - b_i|| < ransac_inlier_dist` (1.5 m). Those
   matches are the layer's inliers.

   *Fitting R and t to matched points (Kabsch/Umeyama in 2D).* We want the `R`, `t` that
   minimise `sum_i ||R a_i + t - b_i||^2`. Setting the derivative with respect to `t` to zero
   gives `t = b_bar - R a_bar`, where `a_bar` and `b_bar` are the means of the points. So the
   translation just aligns the centroids. Substituting `t` back and expanding, the remaining
   term that depends on `R` is `-2 trace(R H)`, with the 2x2 cross-covariance
   `H = sum_i (a_i - a_bar)(b_i - b_bar)^T`. Maximising `trace(R H)` over rotations gives
   `R = V U^T`, where `H = U S V^T` is the singular value decomposition. If `det(R) < 0`,
   that is a reflection, not a rotation, and the sign of the last column of `V` is flipped.
4. A layer is trusted if it has more than `ransac_min_inliers` (20) inliers. At least two
   layers must be trusted. Their transforms must also agree within `layer_angle_tol_deg`
   (9.74° = 0.17 rad, the paper's theta_th) in yaw and `layer_dist_tol` (1.25 m, the paper's
   d_th) in translation. Different height layers see
   different structures (ground, trunks, crowns), so their agreement is strong evidence of
   a real match.
5. The candidate's **inliers** are the sum over the agreeing layers. `detections.csv` also
   reports the estimated transform (`dx`, `dy`, `yaw_deg`). The local maps keep world-aligned
   axes, so for a true loop `dx, dy` is close to `p_q - p_j` and `yaw_deg` is close to 0.

### RANSAC iterations, matching options and feature count, measured

MulRan Riverside02 (373 keyframes, 169 revisits), paper parameters with
`ransac_min_inliers: 2` (the paper's Table 1), the default vocabulary. Ranges are over 4 or 5
runs (see section 8); single values are one run. Time is the mean per query keyframe on an
Apple laptop CPU.

| backend | `ransac_iterations` | `orb_features` | `cross_check_matches` | max F1 | recall at 100% precision | AP | ms/query |
|---|---|---|---|---|---|---|---|
| dbow | 49 | 500 | false | 0.79-0.81 | 0.57-0.63 | 0.76-0.79 | 84 |
| dbow | 49 | 500 | true | 0.83-0.84 | 0.69-0.72 | 0.83-0.87 | 171 |
| dbow | 49 | 1000 | false | 0.77 | 0.56 | 0.74 | 241 |
| dbow | 49 | 1000 | true | 0.83 | 0.65 | 0.84 | 490 |
| dbow | **210** | 500 | false | 0.82-0.83 | 0.65-0.67 | 0.84-0.86 | 93 |
| dbow | 210 | 500 | true | 0.84-0.85 | 0.70-0.73 | 0.87-0.88 | 189 |
| dbow | 210 | 1000 | false | 0.79 | 0.62 | 0.84 | 259 |
| dbow | 210 | 1000 | true | 0.83 | 0.67 | 0.87 | 508 |
| hbst | 49 | 500 | false | 0.80-0.81 | 0.65-0.66 | 0.73-0.75 | 23 |
| hbst | 49 | 500 | true | 0.84-0.86 | 0.70-0.74 | 0.78-0.82 | 26 |
| hbst | 49 | 1000 | false | 0.78 | 0.60 | 0.75 | 47 |
| hbst | 49 | 1000 | true | 0.83 | 0.70 | 0.81 | 57 |
| hbst | **210** | 500 | false | 0.83-0.85 | 0.69-0.73 | 0.79-0.81 | 30 |
| hbst | 210 | 500 | true | 0.85-0.87 | 0.72-0.76 | 0.81-0.82 | 33 |
| hbst | 210 | 1000 | false | 0.82 | 0.62 | 0.80 | 56 |
| hbst | 210 | 1000 | true | 0.84 | 0.67 | 0.81 | 66 |

The defaults are 210 iterations, 500 features, no cross-check. With `prune_matches: true`
(49 iterations, 500 features, no cross-check) the detections above an inlier threshold of
about 100 drop sharply: at threshold 300, 22 true positives instead of 53.

*Why the number of RANSAC iterations matters.* RANSAC draws `s = 2` matches per iteration
and runs a fixed number of iterations `N`. If a fraction `w` of the matches is correct, one
draw is all-correct with probability `w^s`, assuming draws are independent. The probability
that at least one of the `N` draws is all-correct is therefore

    P = 1 - (1 - w^s)^N.

Solving `P = 0.99` for `N` gives `N = log(1 - 0.99) / log(1 - w^2)`. For `w = 0.3` that is
`log(0.01) / log(0.91) = 48.8`, so 49 iterations. For `w = 0.15` it is
`log(0.01) / log(0.9775) = 202.4`. The default `N = 210` therefore keeps `P >= 0.99` down to
`w = 0.15`. Example (illustrative `w`): at `w = 0.15`, 49 iterations give
`P = 1 - 0.9775^49 = 0.67`, so a third of the true loops would get a wrong transform and few
inliers, while 210 iterations give `P = 0.992`. That 210 iterations raise recall in the table
shows that `w` on these images is often well below 0.3.

*Why more features do not help.* ORB keeps the keypoints with the strongest corner (Harris)
response first, so raising the limit adds weaker, more repetitive corners. False candidates
gain matches too, so their inlier counts rise, and the fraction `w` of correct matches drops.
With 210 iterations, 500 features still beat 1000. The third layer (crowns) yields only about
350 keypoints whatever the limit, so the limit mainly changes the two lower layers.

*Why cross-check helps.* Repetitive structure (rows of similar trunks, uniform ground) makes
many query descriptors pick the same candidate descriptor as nearest neighbour. At most one
of them can be right. Cross-check keeps only the pair that also wins in the reverse
direction, which removes most of those ambiguous matches and raises `w`. Unlike pruning, it
never compares a match's distance with other matches, so a weak but unique match survives.
The cost is a second matching pass, which doubles matching time.

These numbers come from one sequence. Check them on your own data before changing the
defaults.

## 8. Repeatability

RANSAC in `psv_bev_loop.hpp` seeds its random generator from the clock. Two runs on the same
features can therefore differ by a few detections near the acceptance limits. For example, on
MulRan Riverside02 five runs of `config/paper_agricontrol2025.yaml` gave between 216 and 225
detections (dbow). To compare methods, run several times, or compare `average_precision`,
which moves less than individual counts.
