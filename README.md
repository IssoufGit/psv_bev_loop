# psv_bev_loop (We are cleaning the code, It will be soon available online)

This is the repository for our novel loop closure detection approach using surface variation to build the BEV image.
It also builds three BEV for robust rejection of invalid loop closures. The use of surface variation yields more ORB features than normalized point density in our evaluation.

## Installation
### Dependencies
- DBoW3 library (included in ThirdParty folder)
- srrg_hbst library
- OpenCV library
- Eigen library
- Boost library
- PCL library
- OpenMP library

### Method 1:
Note that the loop closing source code is header-only. If you want to include to your SLAM, just copy the psv_bev_loop.hpp to your project.
You need to link the DBoW3 library and srrg_hbst to your project. Check the provided CMakeLists.txt for details.

If you want to run the evaluation, I recommend cloning the repository and building the ROS2 package.

## Command-line tools
The tools are built with CMake (`cmake -S . -B build && cmake --build build`). All parameters
live in one file, `config/psv_config.yaml`. Input and output formats are described in
[docs/file_formats.md](docs/file_formats.md).

### 1. Extract keyframe features: `psv_extract`
This reads a sequence of LiDAR scans and their poses, merges consecutive scans into keyframes
(local maps), and saves the BEV images' ORB features of each keyframe.
```
build/tools/psv_extract --dataset generic --input data/DCC01 --out work/DCC01 \
    --config config/psv_config.yaml [--save-bev]
```
`--dataset` is `generic` (a `poses.csv` and a `clouds/` folder), `oxford-forest`, or
`mulran-bag` (only when built with ROS 2). To use a MulRan ROS 2 bag without ROS, convert it
first:
```
pip install rosbags numpy
python3 scripts/mulran_bag_to_folder.py /path/to/MulRan/DCC01_bag data/DCC01
```

### 2. Train a vocabulary (optional): `psv_train_vocab`
DBoW3 needs a vocabulary of "visual words" to search for loop candidates. `vocab/sv_vocab.dbow`
(1000 words) is shipped and used by default. It was trained on MulRan DCC01 and a forest
trajectory, the training data described in the paper (see `vocab/sv_vocab.yaml`). You can
also train one from the features of one or more extracted sequences. Do not use the sequences
you evaluate on:
```
build/tools/psv_train_vocab --features work/Riverside02 work/KAIST03 --out vocab/my_vocab.dbow
```
The tool also writes `vocab/my_vocab.yaml`, which records the training data, the number of words
and the BEV parameters the vocabulary was trained with. Use the vocabulary with the same
parameters.

### 3. Evaluate: `psv_eval` (and `psv_score`)
Every keyframe is used as a query against the earlier keyframes. The best verified candidate
is compared with the ground-truth positions:
```
build/tools/psv_eval --features work/DCC01 --backend dbow --vocab vocab/sv_vocab.dbow \
    --out results/DCC01_dbow
```
The run folder contains `detections.csv` (raw detections), `ground_truth.csv`, `pr_curve.csv`
(TP/FP/FN, precision, recall and F1 for each inlier threshold), `summary.yaml` (max F1, recall at
100 % precision, average precision, timing) and the parameters used. `--backend hbst` uses
the HBST tree instead of DBoW and needs no vocabulary.

To score the same detections with another distance threshold, without detecting again:
```
build/tools/psv_score --run results/DCC01_dbow --distance 10 --out results/DCC01_dbow/d10
```
[docs/evaluation.md](docs/evaluation.md) defines every number and explains how they are derived.

### 4. Plot: `scripts/plot_pr.py`
```
scripts/plot_pr.py results/DCC01_dbow results/DCC01_hbst --labels DBoW HBST --out results/pr.png
```
Draws the precision-recall curves of one or more runs and prints max F1 and recall at 100 %
precision for each. Needs Python 3 and matplotlib.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation
If you use this code in your research, please cite our paper (and leave a star):

```
@article{psv_lcd,
title = {PSV-LCD: Point cloud Surface Variation based Loop Closure Detection},
journal = {IFAC-PapersOnLine},
note = {8th IFAC Conference on Sensing, Control and Automation Technologies for Agriculture AGRICONTROL 2025},
year={2025}
author = {Issouf Ouattara and Arto Visala},
keywords = {loop closure detection, surface variation, LiDAR, point cloud, SLAM}
}
```

## Acknowledgments
This project was inspired by the work of [Saurabh Gupta](https://github.com/PRBonn/MapClosures). The use of HBST was inspired from their implementation.
This work also uses several open-source libraries such as DBoW3, srrg_hbst, OpenCV, Eigen, Boost, PCL, and OpenMP. Thanks to the contributors of these libraries for their valuable work.

## TODO
- [ ] Clean and include the evaluation code
- [ ] Documentation of the evaluation code.
- [ ] Improve the runtime performance

## Contributions
We welcome contributions to this project. Please submit a pull request or open an issue if you have any suggestions or improvements.
Feel free to fork this repository and contribute your improvements.
