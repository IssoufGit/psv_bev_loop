<div align="center">

# PSV-LCD

**Point cloud Surface Variation based Loop Closure Detection**

Issouf Ouattara · Arto Visala

IFAC-PapersOnLine 59(23), AGRICONTROL 2025

[**Paper**](https://doi.org/10.1016/j.ifacol.2025.11.779) •
[**Installation**](#installation) •
[**Quick start**](#quick-start) •
[**Python**](#python) •
[**Citation**](#citation)

[![CI](https://github.com/IssoufGit/psv_bev_loop/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/IssoufGit/psv_bev_loop/actions/workflows/ci.yml)

</div>

This is the repository for our loop closure detection approach (PSV-LCD), which uses the
surface variation of the point cloud to build bird's-eye-view (BEV) images.
It builds three BEV images, at three height layers. Loop candidates are only accepted if the
layers agree, which rejects invalid loop closures robustly. In our evaluation, surface variation
yields more ORB features than normalized point density.

<p align="center"><img src="docs/images/pipeline.png" alt="PSV-LCD pipeline" width="75%"></p>

*The three BEV images of a local map (top) and the loop closing steps (bottom). The ORB features
of the three layers are added to a bag-of-words database (or an HBST tree). Each loop candidate
is verified with RANSAC, layer by layer, and accepted only if the poses of the layers agree.*

<p align="center"><img src="docs/images/matches.png" alt="Inlier matches with surface variation and with point density" width="65%"></p>

*Inlier matches for the same loop closure, with surface variation BEV images (top, 124 inliers)
and with the normalized point density BEV images of MapClosures (bottom, 29 inliers).*

The method itself is in one header, `include/psv_bev_loop.hpp`. The `tools/` folder adds
command-line tools that extract features, train a vocabulary, evaluate on a dataset and plot
the results. The Python package `psv_bev_loop` gives access to both from Python.

## Quick start
Riverside02 is a sequence of the [MulRan dataset](https://sites.google.com/view/mulran-pr); the
commands below take it as a ROS 2 bag. After installing the dependencies (next section):
```
uv sync
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
examples/run_mulran.sh /path/to/MulRan/bags2/Riverside02 Riverside02
```
This converts the MulRan ROS 2 bag and builds keyframes with their BEV features. It then
detects loops with DBoW (using the vocabulary shipped in `vocab/`) and with HBST, scores them
against the ground truth, and plots the metrics in `results/Riverside02_plots/` (step 4).
Each step is also a separate command, described below.

## Installation
The project has two parts with different dependencies:
- **C++ tools and library**: OpenCV 4, PCL, Eigen 3.4, Boost and OpenMP, plus a C++17
  compiler, CMake and Ninja. DBoW3 and srrg_hbst are included in `thirdparty/` (see
  `thirdparty/README.md`).
- **Python package and scripts**: the package `psv_bev_loop` (the C++ code built with
  nanobind) and the scripts in `scripts/`, which use numpy, matplotlib and `rosbags`. All are
  listed in `pyproject.toml`.

uv installs Python packages only, so the C++ libraries come from the system package manager
on Ubuntu and from conda-forge on macOS.

### 1. C++ libraries
**Ubuntu** (gcc provides OpenMP):
```
sudo apt install build-essential cmake ninja-build libopencv-dev libpcl-dev libeigen3-dev libboost-dev
```
**macOS** (tested on arm64): install conda (for example Miniforge), then
```
conda env create -f environment.yml && conda activate psv_bev_loop
```
`environment.yml` holds only the C++ libraries and build tools. Activate the environment
before building. Homebrew's packages do not work: Homebrew ships OpenCV 5, and the code
needs OpenCV 4.

### 2. Python environment
Install uv (see https://docs.astral.sh/uv/getting-started/installation/), then, in the
repository folder (on macOS with the conda environment active):
```
uv sync
```
This creates `.venv/` with the versions pinned in `uv.lock`, and compiles the Python package
against the C++ libraries of step 1. Run a script with `uv run scripts/<script>.py`; no
activation is needed.

### 3. Build
```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
```
The tools are in `build/tools/`. `ctest --test-dir build` runs the checks.

### Using the detector in your own code
`include/psv_bev_loop.hpp` contains the whole method. Add the `include/` folder to your include
path, and link DBoW3. OpenMP is optional: without it the header runs on one thread.
srrg_hbst is header-only. The CMake target
`psv_bev_loop::psv_bev_loop` sets this up:
```cmake
add_subdirectory(psv_bev_loop)
target_link_libraries(my_slam PRIVATE psv_bev_loop::psv_bev_loop)
```
Added this way, it builds only the DBoW3 library: the tools and checks are off unless you set
`PSV_BUILD_TOOLS=ON` or `PSV_BUILD_TESTS=ON`.

## Repository structure
```
psv_bev_loop/
├── include/      # psv_bev_loop.hpp: the method, in one header
├── tools/        # command-line tools and the library they use (tools/common)
├── python/       # Python package (nanobind) and its tests
├── scripts/      # MulRan bag conversion, plotting, docstring generation
├── config/       # psv_config.yaml: all parameters of the tools
├── vocab/        # shipped DBoW3 vocabulary and its training record
├── examples/     # quick-start script, Python examples, notebook, sample run
├── docs/         # file formats, evaluation, Python API, paper reproduction
├── tests/        # C++ checks (ctest)
└── thirdparty/   # DBoW3 and srrg_hbst
```

## Command-line tools
The tools are built with CMake (`cmake -S . -B build && cmake --build build`). All parameters
live in one file, `config/psv_config.yaml`. Input and output formats are described in
[docs/file_formats.md](docs/file_formats.md).

### 1. Extract keyframe features: `psv_extract`
This reads a sequence of LiDAR scans and their poses, merges consecutive scans into keyframes
(local maps), and saves the BEV images' ORB features of each keyframe.
```
build/tools/psv_extract --dataset generic --input data/Riverside02 --out work/Riverside02 \
    --config config/psv_config.yaml [--save-bev]
```
`--dataset` is `generic` (a `poses.csv` and a `clouds/` folder), `oxford-forest`, or
`mulran-bag` (only when built with ROS 2). To use a MulRan ROS 2 bag without ROS, convert it
first:
```
uv run scripts/mulran_bag_to_folder.py /path/to/MulRan/Riverside02_bag data/Riverside02
```

### 2. Train a vocabulary (optional): `psv_train_vocab`
DBoW3 needs a vocabulary of "visual words" to search for loop candidates. `vocab/sv_vocab.dbow`
(1000 words) is shipped and used by default. It was trained on MulRan DCC01 and a forest
trajectory, the training data described in the paper (see `vocab/sv_vocab.yaml`). You can
also train one from the features of one or more extracted sequences. Do not use the sequences
you evaluate on. Each folder given to `--features` is one training input (the output of one
`psv_extract` run); here two sequences are combined:
```
build/tools/psv_train_vocab --features work/KAIST03 work/Sejong01 --out vocab/my_vocab.dbow
```
The tool also writes `vocab/my_vocab.yaml`, which records the training data, the number of words
and the BEV parameters the vocabulary was trained with. Using the same BEV parameters to
extract features (and in your SLAM system) is recommended; loading the vocabulary (`loadVocab`,
so also `psv_eval`) prints a warning when they differ. The shipped vocabulary was trained with
BEV settings other than the defaults (see `vocab/sv_vocab.yaml`), so this warning appears with
the default settings;
[examples/sample_run/](examples/sample_run/) shows the results of that combination.

### 3. Evaluate: `psv_eval` (and `psv_score`)
Every keyframe is used as a query against the earlier keyframes. The best verified candidate
is compared with the ground-truth positions:
```
build/tools/psv_eval --features work/Riverside02 --backend dbow --vocab vocab/sv_vocab.dbow \
    --out results/Riverside02_dbow
```
The run folder contains `detections.csv` (raw detections), `ground_truth.csv`, `pr_curve.csv`
(TP/FP/FN, precision, recall and F1 for each inlier threshold), `summary.yaml` (max F1, recall at
100 % precision, average precision, timing) and the parameters used. `--backend hbst` uses
the HBST tree instead of DBoW and needs no vocabulary.

To score the same detections with another distance threshold, without detecting again:
```
build/tools/psv_score --run results/Riverside02_dbow --distance 10 \
    --out results/Riverside02_dbow/d10
```
[docs/evaluation.md](docs/evaluation.md) defines every number and explains how they are derived.
[examples/sample_run/](examples/sample_run/) holds the output of one run per backend on MulRan
Riverside02, with a description of each file.
[docs/reproducing_the_paper.md](docs/reproducing_the_paper.md) shows how to rerun the paper's
evaluation.

### 4. Plot: `scripts/plot_metrics.py`
```
uv run scripts/plot_metrics.py results/Riverside02_dbow results/Riverside02_hbst \
    --labels DBoW HBST --out results/Riverside02_plots
```
Prints max F1 and recall at 100 % precision of one or more runs, and draws three figures in
the `--out` folder: `pr.png` (precision against recall), `pr_threshold.png` (precision and
recall against the inlier threshold) and `tp_threshold.png` (the number of true positives
against the inlier threshold). The last two use the threshold per layer, tau = threshold / 3
(a detection is verified on three BEV layers), as in the paper. The figures are sized for one
column of a two-column paper, with Computer Modern fonts. `--format pdf` or `svg` writes vector
images; `--format pgf` writes PGF files to `\input` in a LaTeX document (needs LaTeX).

## Python
```python
import psv_bev_loop as psv

psv.extract_sequence("data/Riverside02", "work/Riverside02",
                     params=psv.Params("config/psv_config.yaml"))
run = psv.evaluate_sequence("work/Riverside02", "results/Riverside02_dbow", backend="dbow")
print(run.score.max_f1)
```
The four steps (`extract_sequence`, `train_vocabulary`, `evaluate_sequence`, `score_run`) run
the same code as the tools and write the same files. Their building blocks (`Detector`,
`ExtractedSequence`, ...) and the algorithm class `PsvBevLoop` are described in
[docs/python.md](docs/python.md). Examples: `examples/run_pipeline.py` (the quick start in
Python), `examples/inspect_detection.py` (the matches of one detection) and the notebook
`examples/pipeline.ipynb` (each step, with figures).

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation
If you use this code in your research or experimental work, please cite our paper:

```bibtex
@article{psv_lcd,
  title = {{PSV-LCD}: Point cloud Surface Variation based Loop Closure Detection},
  author = {Issouf Ouattara and Arto Visala},
  journal = {IFAC-PapersOnLine},
  note = {8th IFAC Conference on Sensing, Control and Automation Technologies for Agriculture AGRICONTROL 2025},
  volume = {59},
  number = {23},
  pages = {156--161},
  year = {2025},
  doi = {10.1016/j.ifacol.2025.11.779},
  keywords = {loop closure detection, surface variation, LiDAR, point cloud, SLAM}
}
```

## Acknowledgments
This project was inspired by the work of [Saurabh Gupta](https://github.com/PRBonn/MapClosures). The use of HBST was inspired from their implementation.
This work also uses several open-source libraries such as DBoW3, srrg_hbst, OpenCV, Eigen, Boost, PCL, and OpenMP. Thanks to the contributors of these libraries for their valuable work.

## TODO
- [x] Clean and include the evaluation code
- [x] Documentation of the evaluation code ([docs/evaluation.md](docs/evaluation.md))
- [ ] Tools for single steps: BEV of one scan, matching two keyframes
- [x] Python binding ([docs/python.md](docs/python.md))
- [ ] Improve the runtime performance

## Contributions
We welcome contributions to this project. Please submit a pull request or open an issue if you have any suggestions or improvements.
Feel free to fork this repository and contribute your improvements.
