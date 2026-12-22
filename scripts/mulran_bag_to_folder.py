#!/usr/bin/env python3
"""Convert a MulRan ROS 2 bag into the `generic` dataset folder used by the psv tools.

No ROS installation is needed. The bag is read with the pure-Python `rosbags` package,
which `uv sync` installs (see pyproject.toml).

Output (see docs/file_formats.md):
    <out>/poses.csv            scan,timestamp,x,y,z,qx,qy,qz,qw  (pose of the LiDAR in the world)
    <out>/clouds/<scan>.bin    float32 x, y, z, intensity per point (LiDAR frame)

Poses are computed like the C++ `mulran-bag` loader:
each cloud takes the ground-truth pose with the closest timestamp, and poses are expressed
relative to the first LiDAR pose,
    T_i = (T_gt_0 * T_base_lidar)^-1 * (T_gt_i * T_base_lidar),
where T_base_lidar is the MulRan extrinsic calibration of the Ouster sensor.

Example:
    uv run scripts/mulran_bag_to_folder.py /data/MulRan/bags2/Riverside02 data/Riverside02
"""

import argparse
import bisect
import math
import sys
from pathlib import Path

import numpy as np

try:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
except ImportError:
    sys.exit("This script needs the 'rosbags' package. Run it with:  uv run scripts/mulran_bag_to_folder.py ...")


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mulran_lidar_to_base():
    """Pose of the Ouster LiDAR in the MulRan vehicle base frame (4x4)."""
    deg = math.pi / 180.0
    T = np.eye(4)
    T[:3, :3] = rot_z(179.6654 * deg) @ rot_y(0.0003 * deg) @ rot_x(0.0001 * deg)
    T[:3, 3] = [1.7042, -0.021, 1.8047]
    return T


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R):
    """Rotation matrix -> unit quaternion (x, y, z, w), numerically stable branch choice."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def stamp_to_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


# sensor_msgs/PointField datatypes -> numpy
POINTFIELD_DTYPES = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
                     5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def pointcloud2_to_xyzi(msg):
    """Return an (N, 4) float32 array x, y, z, intensity (0 if the cloud has no intensity)."""
    fields = {f.name: f for f in msg.fields}
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError(f"PointCloud2 has no '{name}' field")
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z", "intensity"):
        if name in fields:
            f = fields[name]
            names.append(name)
            dt = np.dtype(POINTFIELD_DTYPES[f.datatype]).newbyteorder(">" if msg.is_bigendian else "<")
            formats.append(dt)
            offsets.append(f.offset)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
    n = msg.width * msg.height
    data = np.asarray(msg.data, dtype=np.uint8)
    if msg.row_step == msg.width * msg.point_step:
        pts = np.frombuffer(data.tobytes(), dtype=dtype, count=n)
    else:  # rows with padding
        rows = [np.frombuffer(data[r * msg.row_step:r * msg.row_step + msg.width * msg.point_step].tobytes(),
                              dtype=dtype, count=msg.width) for r in range(msg.height)]
        pts = np.concatenate(rows)
    out = np.zeros((n, 4), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = pts["x"], pts["y"], pts["z"]
    if "intensity" in pts.dtype.names:
        out[:, 3] = pts["intensity"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path, help="ROS 2 bag folder (contains metadata.yaml)")
    ap.add_argument("out", type=Path, help="output folder (generic dataset format)")
    ap.add_argument("--cloud-topic", default="/os1_points")
    ap.add_argument("--pose-topic", default="/gt")
    ap.add_argument("--no-extrinsic", action="store_true",
                    help="use the ground-truth pose as the LiDAR pose (non-MulRan bags)")
    ap.add_argument("--max-scans", type=int, default=0, help="stop after this many scans (0 = all)")
    args = ap.parse_args()

    if (args.out / "poses.csv").exists():
        sys.exit(f"{args.out}/poses.csv already exists; choose an empty output folder")
    (args.out / "clouds").mkdir(parents=True, exist_ok=True)

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    T_base_lidar = np.eye(4) if args.no_extrinsic else mulran_lidar_to_base()

    with Reader(args.bag) as reader:
        topics = {c.topic for c in reader.connections}
        for t in (args.cloud_topic, args.pose_topic):
            if t not in topics:
                sys.exit(f"topic {t} not in bag (available: {', '.join(sorted(topics))})")

        # Pass 1: ground-truth poses, relative to the first LiDAR pose.
        gt_times, gt_poses, init_inv = [], [], None
        conns = [c for c in reader.connections if c.topic == args.pose_topic]
        for conn, _, raw in reader.messages(connections=conns):
            msg = typestore.deserialize_cdr(raw, conn.msgtype)
            T = np.eye(4)
            o, p = msg.pose.orientation, msg.pose.position
            T[:3, :3] = quat_to_matrix(o.x, o.y, o.z, o.w)
            T[:3, 3] = [p.x, p.y, p.z]
            T_world_lidar = T @ T_base_lidar
            if init_inv is None:
                init_inv = np.linalg.inv(T_world_lidar)
            gt_times.append(stamp_to_seconds(msg.header.stamp))
            gt_poses.append(init_inv @ T_world_lidar)
        if not gt_times:
            sys.exit(f"no messages on {args.pose_topic}")
        if any(b < a for a, b in zip(gt_times, gt_times[1:])):
            sys.exit("ground-truth timestamps are not increasing")
        print(f"{len(gt_times)} ground-truth poses")

        # Pass 2: clouds, each with the closest ground-truth pose (earlier one on a tie).
        conns = [c for c in reader.connections if c.topic == args.cloud_topic]
        n = 0
        with open(args.out / "poses.csv", "w") as f:
            f.write("scan,timestamp,x,y,z,qx,qy,qz,qw\n")
            for conn, _, raw in reader.messages(connections=conns):
                msg = typestore.deserialize_cdr(raw, conn.msgtype)
                t = stamp_to_seconds(msg.header.stamp)
                i = bisect.bisect_left(gt_times, t)
                if i == len(gt_times):
                    i -= 1
                elif i > 0 and abs(t - gt_times[i - 1]) <= abs(gt_times[i] - t):
                    i -= 1
                T = gt_poses[i]
                q = matrix_to_quat(T[:3, :3])
                name = f"{n:06d}"
                pointcloud2_to_xyzi(msg).tofile(args.out / "clouds" / f"{name}.bin")
                f.write(f"{name},{t:.9f},{T[0, 3]:.6f},{T[1, 3]:.6f},{T[2, 3]:.6f},"
                        f"{q[0]:.9f},{q[1]:.9f},{q[2]:.9f},{q[3]:.9f}\n")
                n += 1
                if n % 500 == 0:
                    print(f"  {n} scans", flush=True)
                if args.max_scans and n >= args.max_scans:
                    break
    print(f"wrote {n} scans to {args.out}")


if __name__ == "__main__":
    main()
