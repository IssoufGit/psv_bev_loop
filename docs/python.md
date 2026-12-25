# Python interface

The package `psv_bev_loop` is the C++ code compiled as a Python module with
[nanobind](https://github.com/wjakob/nanobind). It has two levels:
- **the pipeline**: the four steps of the command-line tools and their building blocks. These
  are the same C++ functions the tools call, so Python writes the same files as the tools.
- **the algorithm class** `PsvBevLoop`: each public method of `PSV_BEV_LOOP` in
  `include/psv_bev_loop.hpp`, for using the method in your own system.

## Installation
Install the C++ libraries first (README, *Installation*, step 1). On macOS, activate the conda
environment. Then, in the repository folder:
```
uv sync
```
This compiles the module with CMake and installs it in `.venv/`, together with numpy and
matplotlib. The module finds the C++ libraries where they were at build time, so later
sessions need neither the conda environment nor `LD_LIBRARY_PATH`. After a change to the C++
code, rebuild with `uv sync --reinstall-package psv-bev-loop`. `uv run pytest` runs the tests.
In a shell where ROS 2 is sourced, run `env -u PYTHONPATH uv run pytest` instead: pytest would
otherwise load ROS's pytest plugins from `PYTHONPATH`, and they fail outside the ROS Python.

Without uv, `pip install .` in a virtual environment builds the same package.

## Conventions
- Every array is a copy: changing it does not change the C++ data.
- Point cloud: `(N, 3)` float32 (other float types are converted).
- BEV image: `(H, W)` uint8. A match image is `(H, 2W, 3)` uint8.
- Keypoints: `(K, 7)` float32 with the columns `psv.KEYPOINT_COLUMNS` (x, y, size, angle,
  response, octave, class_id). x and y are pixel coordinates in the BEV image.
- Descriptors: `(K, 32)` uint8, one ORB descriptor per keypoint.
- Per-layer data are lists of `psv.NUM_LAYERS` (3) arrays. Assign whole lists: changing one
  element of a returned list does not change the object.
- Poses: 4x4 float64 (`T_world_sensor`) for scans and keyframes, 3x3 for the 2D transform of
  the verification.
- Paths can be `str` or `pathlib.Path`.
- Messages of the steps are printed (they appear in a Jupyter cell); `verbose=False` turns
  them off. Warnings go through `warnings.warn`. Errors raise `RuntimeError` or `ValueError`.
- Long C++ calls release the GIL, so other Python threads keep running.
- A few messages of the header itself (for example "Loading vocabulary ....") are written by
  C++ directly to the process output, so `verbose=False` does not turn them off.

## Docstrings
`help()` shows the C++ comments of `include/psv_bev_loop.hpp` and `tools/common/include/psv/`.
`scripts/gen_docstrings.py` extracts them with Doxygen into `python/src/docstrings.hpp`. After
changing a comment, run `python3 scripts/gen_docstrings.py` and commit that file; the CI checks
that it is up to date. The committed file is made with Doxygen 1.9.8 (Ubuntu 24.04, `apt install
doxygen`); other versions differ in small details such as a final period.

## The pipeline
```python
import psv_bev_loop as psv

# All settings, read from the config file (psv.Params() gives the defaults)
params = psv.Params("config/psv_config.yaml")

# Step 1: scans -> keyframes and their BEV features
psv.extract_sequence(
    "data/Riverside02",    # input: scan folder ('generic' format: .bin scans + poses.csv)
    "work/Riverside02",    # out: folder for keyframes.csv, config.yaml and the features
    params=params,         # BEV, keyframe, verification and evaluation settings
    save_bev=True,         # also keep the BEV images, needed to draw matches
)

# Step 2 (optional): train a DBoW vocabulary
psv.train_vocabulary(
    ["work/KAIST03", "work/Sejong01"],    # features: step-1 folders of sequences you don't evaluate
    "vocab/my_vocab.dbow",                # out: vocabulary file (described in my_vocab.yaml)
)

# Step 3: detect loops and score them against the ground truth
run = psv.evaluate_sequence(
    "work/Riverside02",                   # features: the step-1 folder
    "results/Riverside02_dbow",           # out: run folder (detections, PR curve, summary)
    backend="dbow",                       # loop-candidate search: "dbow" or "hbst"
    vocabulary="vocab/sv_vocab.dbow",     # vocabulary file, used by "dbow" only
)
print(run.score.max_f1, run.score.recall_at_full_precision)    # max F1, recall at 100 % precision

# Score the same detections again with other settings (loops are not detected again)
psv.score_run(
    "results/Riverside02_dbow",           # run: a step-3 folder
    "results/Riverside02_dbow_d10",       # out: folder for the new scores (default: the run folder)
    distance=10.0,                        # a detection is a true positive within 10 m
)
```
Arguments left at their default are not shown: the table lists them, and
`help(psv.extract_sequence)` gives the full signature.

| Function | Tool | Returns |
|---|---|---|
| `extract_sequence(input, out, *, dataset="generic", params=None, save_bev, max_scans, overwrite, ...)` | `psv_extract` | `ExtractSummary` |
| `train_vocabulary(features, out, *, k=10, L=3, keyframe_step=1, overwrite)` | `psv_train_vocab` | `TrainVocabSummary` |
| `evaluate_sequence(features, out, *, backend, vocabulary, params, overwrite, query_progress)` | `psv_eval` | `EvalSummary` (with `.score`) |
| `score_run(run, out=None, *, distance, window)` | `psv_score` | `ScoreSummary` |

The options have the tools' names and defaults, except `dataset`, the format of the input
(`psv.available_source_types()`): it is required by `psv_extract` and defaults to `"generic"`
here. `features` of `train_vocabulary` is one folder
or a list of folders. The `vocabulary` default `vocab/sv_vocab.dbow` is relative to the current
folder, as for `psv_eval`. The figures are drawn by `scripts/plot_metrics.py` from the run
folders.

### Parameters
`Params` has the sections of the config file as attributes: `bev`, `verification`,
`keyframes`, `evaluation`. Each field can be read and set, e.g.
`params.evaluation.distance_threshold = 10.0`. `params.save(path)` writes a config file,
`params.validate()` checks the ranges, and `psv.same_feature_params(a, b)` tells whether two
parameter sets give the same features.

### Building blocks
- `ExtractedSequence(folder)`: an output folder of step 1. It has `keyframes` (a list of
  `KeyframeInfo`: id, timestamp, pose, scan range), `params`, `len()`, and
  `load_features(id, bev=False)`. `bev=True` also reads the BEV images saved with
  `save_bev=True`.
- `open_scan_source(path, dataset="generic")`: the scans of a dataset. Iterate over it to get `Scan`
  objects (cloud in the sensor frame, pose). `KeyframeBuilder(params.keyframes)` merges them:
  `add_scan(scan)` returns True when a local map is ready, and `take_local_map()` returns it.
- `Detector(params)`:
  - `compute_features(cloud or local_map)` returns a `KeyframeFeatures`;
  - `load_vocabulary`, `add_to_database` and `query_database` are the DBoW search;
  - `hbst_match_and_add` is the HBST search;
  - `verify(query, candidate)` returns a `Verification` (summed inliers, dx, dy, yaw_deg), or
    None if the candidate is rejected;
  - `verify_and_draw(query, candidate)` returns the same verification and one image per layer,
    showing the RANSAC inlier matches behind the decision.
- `detect_loops(backend, params, features, vocabulary)` runs the detection of step 3 in memory.
  `score_detections(keyframes, detections, params.evaluation)` returns the ground truth, the
  precision-recall curve (one `PrPoint` per threshold) and the summary.

Inspecting one detection of a run:
```python
import matplotlib.pyplot as plt

seq = psv.ExtractedSequence("work/Riverside02")    # a step-1 folder, extracted with save_bev=True
d = psv.read_detections_csv("results/Riverside02_dbow/detections.csv")[0]  # first detection
print(d)                                           # query keyframe, matched keyframe, inliers
detector = psv.Detector(seq.params)                # same settings as the extraction

# Verify the pair again and draw the RANSAC inlier matches of each layer
v, images = detector.verify_and_draw(
    seq.load_features(d.query, bev=True),          # query: its features and BEV images
    seq.load_features(d.match, bev=True),          # candidate: the keyframe it was matched to
)
print(v)                                           # inliers and motion, or None if rejected
plt.imshow(images[0][..., ::-1])                   # layer 0; OpenCV images are BGR, matplotlib RGB
plt.show()
```

## Examples
- `examples/run_pipeline.py`: convert (with `--bag`), extract, evaluate with DBoW and HBST, and
  plot, like `examples/run_mulran.sh`.
- `examples/inspect_detection.py`: lists the detections of a run with TP/FP (`--list`), verifies
  one pair again and writes the match image of each layer.
- `examples/pipeline.ipynb`: the pipeline cell by cell, with a look inside one keyframe and at
  the verification of a true and a false positive. It needs the `notebook` dependency group:
  `uv sync --group notebook`, then `uv run jupyter lab examples/pipeline.ipynb`.

## The algorithm class
`PsvBevLoop(config)` wraps `PSV_BEV_LOOP`. `Config` mirrors the header's `Config`, with its
field names and its defaults. These differ from the config file: `ransacNumInliers` is 20 in
the header and 2 (`ransac_min_inliers`) in `config/psv_config.yaml`. `Config.from_params(params)`
gives the values the pipeline uses.

| Method | C++ |
|---|---|
| `build_layered_clouds(cloud)` | `buildLayeredClouds` |
| `compute_surface_variation(layer_cloud)` | `computeSurfaceVariationSingleLayer` |
| `compute_orb(bev)` → (keypoints, descriptors) | `computeOrbFromSurfaceVariation` |
| `compute_features(cloud)` → `KeyframeFeatures` | the three above, for all layers |
| `load_vocab`, `add_frame_to_training`, `train_vocab` | `loadVocab`, `addFrameToTrainingVecBow`, `trainVocab` |
| `add_submap(frame_indices, kp, desc)` → id, `get_submap(id)` → `LoopSubmap`, `update_submap(id, kp, desc)` | `addSubmap`, `getSubmap`, `updateSubmap` |
| `query_loop(desc, max_id)` → ids, `empty`, `len()` (stored submaps), `clear_data` | DBoW database |
| `loop_closing_hbst(submap_id)` → ids, `loop_closing_hbst_v1` | HBST |
| `match_orb_descriptors(d1, d2)` → (M, 3): query index, train index, distance | `matchOrbDescriptors` |
| `ransac_kabsch_umeyama_world(matches, kp1, kp2)` → (pose, inlier indices) | `ransacKabschUmeyamaWorld` |
| `compute_rigid_transformation`, `compute_rigid_transformation_3d` | `computeRigidTransformation(3D)` |
| `geometric_verification(qd, ld, qk, lk)` → (pose, summed inliers) or None | `geometricVerification` |
| `geometric_verification(qk, qd, submap_id)`: the same, against a stored submap | `geometricVerification` |
| `geometric_verification_and_draw(..., q_bev, l_bev)` → (result, images) | `geometricVerificationAndDraw` |
| `compute_ransac_iterations(ratio, probability, sample_size)` | `computeRansacIterations` |

The class stores the submaps it searches: `add_submap` returns the id that `query_loop`,
`loop_closing_hbst` and the verification by id use. Without a vocabulary, `query_loop` raises
`RuntimeError`.
