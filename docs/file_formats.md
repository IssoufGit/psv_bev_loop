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
