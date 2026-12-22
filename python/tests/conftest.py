"""Synthetic data for the tests: a scene of point clusters ("bushes") on a flat ground."""

import numpy as np
import pytest

import psv_bev_loop as psv

REPO = __import__("pathlib").Path(__file__).resolve().parents[2]


def make_scene(seed: int, n_blobs: int = 150, half_size: float = 15.0) -> np.ndarray:
    """Ground plus clusters between 0 and 3 m, as an (N, 3) float32 array."""
    layout = np.random.default_rng(7)
    centres = np.c_[layout.uniform(-half_size, half_size, (n_blobs, 2)), layout.uniform(0.2, 2.4, n_blobs)]
    radii = layout.uniform(0.15, 0.6, n_blobs)
    g = np.random.default_rng(seed)
    ground = np.c_[g.uniform(-20, 20, (150_000, 2)), 0.02 * g.standard_normal(150_000)]
    blobs = [c + r * g.standard_normal((1500, 3)) for c, r in zip(centres, radii)]
    cloud = np.vstack([ground, *blobs]).astype(np.float32)
    cloud[:, 2] = np.maximum(cloud[:, 2], 0.0)
    return cloud


def move(cloud: np.ndarray, yaw_deg: float, t) -> np.ndarray:
    """Rotate about z by yaw_deg, then translate by t = (tx, ty)."""
    a = np.radians(yaw_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    out = cloud.copy()
    out[:, :2] = cloud[:, :2] @ rot.T + np.asarray(t, np.float32)
    return out


def small_params() -> psv.Params:
    """Parameters for the small synthetic sequence: 30 m range, short keyframes."""
    p = psv.Params()
    p.bev.max_range = 30.0
    p.keyframes.scan_spacing = 1.5  # scans are 2 m apart: all are used
    p.keyframes.scans_per_keyframe = 5
    p.keyframes.overlap_scans = 2
    return p


@pytest.fixture(scope="session")
def loop_dataset(tmp_path_factory):
    """A 'generic' dataset: two laps of a 20 m circle through a 80 m x 80 m scene.

    Each scan holds the scene points within 30 m of the sensor, in the sensor frame, as a .bin
    file (float32 x, y, z, intensity). The second lap passes the places of the first one.
    """
    root = tmp_path_factory.mktemp("loop_dataset")
    (root / "clouds").mkdir()
    layout = np.random.default_rng(3)
    centres = np.c_[layout.uniform(-40, 40, (900, 2)), layout.uniform(0.2, 2.4, 900)]
    radii = layout.uniform(0.15, 0.6, 900)
    g = np.random.default_rng(4)
    ground = np.c_[g.uniform(-40, 40, (300_000, 2)), 0.02 * g.standard_normal(300_000)]
    blobs = [c + r * g.standard_normal((400, 3)) for c, r in zip(centres, radii)]
    world = np.vstack([ground, *blobs]).astype(np.float32)
    world[:, 2] = np.maximum(world[:, 2], 0.0)

    rows = ["scan,timestamp,x,y,z,qx,qy,qz,qw"]
    radius, step = 20.0, 2.0
    n_scans = int(2 * 2 * np.pi * radius / step)
    for i in range(n_scans):
        theta = i * step / radius
        x, y, yaw = radius * np.cos(theta), radius * np.sin(theta), theta + np.pi / 2
        near = world[(np.abs(world[:, 0] - x) < 30) & (np.abs(world[:, 1] - y) < 30)]
        near = near[g.choice(len(near), size=min(len(near), 12_000), replace=False)]
        c, s = np.cos(yaw), np.sin(yaw)
        d = near[:, :2] - [x, y]
        sensor = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], near[:, 2], np.zeros(len(near))]
        sensor.astype(np.float32).tofile(root / "clouds" / f"{i:06d}.bin")
        rows.append(f"{i:06d},{i * 0.1:.1f},{x},{y},0,0,0,{np.sin(yaw / 2)},{np.cos(yaw / 2)}")
    (root / "poses.csv").write_text("\n".join(rows) + "\n")
    return root
