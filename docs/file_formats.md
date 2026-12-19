# File formats

## Conventions
- Units are metres, seconds and degrees unless stated otherwise.
- A pose is the rigid transform from the sensor frame to the world frame, T_world_sensor:
  a point p measured by the sensor is at `p_world = R * p + t` in the world. Here `t = (x, y, z)`
  is the sensor position, and `R` is the rotation given by the unit quaternion `(qx, qy, qz, qw)`.
- YAML files start with `%YAML 1.0` and `---`, so OpenCV's `cv::FileStorage` and PyYAML both
  read them.

## Input datasets (`--dataset`)

### `generic` (recommended)
```
<sequence>/
  poses.csv
  clouds/
    <scan>.pcd | <scan>.bin | <scan>.ply
```
`poses.csv` has one line per scan, in recording order, with an optional header line:
```
scan,timestamp,x,y,z,qx,qy,qz,qw
000000,1564718964.187,0.0,0.0,0.0,0.0,0.0,0.0,1.0
000001,1564718964.287,0.41,0.01,0.0,0.0,0.0,0.0012,0.9999
```
- `scan`: the cloud file name in `clouds/`, without extension. The loader tries `.pcd`, `.bin`
  and `.ply`, in that order.
- `timestamp`: seconds.
- `x,y,z,qx,qy,qz,qw`: the pose T_world_sensor of the scan.

Each cloud holds the points in the sensor frame. `.bin` files use the KITTI/MulRan layout:
consecutive float32 records `x, y, z, intensity`. Only x, y and z are used.

### `oxford-forest`
The same format, with different names: `<sequence>/slam_poses.csv` and
`<sequence>/individual_clouds/<scan>.pcd`.

### `mulran-bag` (only when built with ROS 2)
A ROS 2 bag of a MulRan sequence with `sensor_msgs/PointCloud2` on `/os1_points` and
`geometry_msgs/PoseStamped` ground truth on `/gt`. Without ROS 2, convert the bag to the
`generic` format with `scripts/mulran_bag_to_folder.py`.

## `psv_extract` output (an "extracted sequence")
```
<out>/
  keyframes.csv          one line per keyframe
  features/kf_000000.yml.gz, kf_000001.yml.gz, ...
  bev/kf_000000_l0.png ...   (only with --save-bev)
  config.yaml            the parameters used (same format as config/psv_config.yaml)
  extract_info.yaml      dataset, input path, scan and keyframe counts, tool version, date
```
`keyframes.csv`:
```
kf_id,timestamp,x,y,z,qx,qy,qz,qw,first_scan,median_scan,last_scan
0,1564718970.299,12.105,-0.512,0.031,0.0012,-0.0008,0.0103,0.9999,0,53,98
```
- `kf_id`: 0, 1, 2, ... in creation order. psv_eval uses these ids everywhere.
- `x..qw`: pose of the reference (median) scan. The local map is centred on its position.
- `first_scan, median_scan, last_scan`: scan indices (positions in the input sequence)
  covered by the keyframe.

`features/kf_<id>.yml.gz` (OpenCV `FileStorage`, gzip-compressed YAML), with these nodes for
each layer l = 0, 1, 2:
- `keypoints_l<l>`: ORB keypoints in BEV pixel coordinates (column, row).
- `descriptors_l<l>`: N x 32 `uint8` matrix, one 256-bit ORB descriptor per keypoint.

To read one in Python:
```python
import cv2
fs = cv2.FileStorage("features/kf_000000.yml.gz", cv2.FILE_STORAGE_READ)
desc0 = fs.getNode("descriptors_l0").mat()      # (N, 32) uint8
```
BEV pixels map to the ground as follows. Write s = `grid_step` and R = `max_range`. Coordinates
are in the keyframe's local frame, whose origin is the reference scan position and whose axes are
aligned with the world frame. Pixel (column c, row r) collects the points with
`c*s - R <= x < (c+1)*s - R` and `R - (r+1)*s < y <= R - r*s`. So x grows to the right and y
grows upward in the image. Geometric verification uses the cell centre
`(x, y) = (c*s - R + s/2, R - r*s - s/2)`.
`bev/*.png` are the 8-bit surface-variation images ORB runs on, saved losslessly.

## `psv_eval` output (a "run")
```
<out>/
  detections.csv     query_kf,match_kf,inliers,dx,dy,yaw_deg
  timings.csv        query_kf,candidates,search_ms,verify_ms
  ground_truth.csv   query_kf,has_revisit,nearest_kf,nearest_dist_m
  pr_curve.csv       inlier_threshold,distance_threshold_m,TP,FP,FN,precision,recall,f1
  summary.yaml       max F1, recall at 100% precision, average precision, timing statistics
  config.yaml        the parameters used
  eval_info.yaml     features folder, backend, vocabulary, counts, tool version, date
```
- `detections.csv` has one line per query whose best candidate passed geometric verification,
  before any inlier threshold. `dx, dy` [m] and `yaw_deg` [deg] are the 2D transform estimated
  between the two local maps (`b = R(yaw) a + (dx, dy)` maps query-map points `a` to
  candidate-map points `b`).
- `timings.csv` has one line per keyframe: number of candidates from the search, time of the
  search (DBoW query or HBST match-and-add) and of the verification.
- `ground_truth.csv`, `pr_curve.csv` and `summary.yaml` are defined in docs/evaluation.md.
  `psv_score` rewrites them, for example with another distance threshold.
