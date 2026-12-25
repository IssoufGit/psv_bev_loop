"""PsvBevLoop and Detector on a scene seen twice, moved by a known motion (5 deg, (1, -0.5) m)."""

import numpy as np
import pytest

import psv_bev_loop as psv
from conftest import REPO, make_scene, move

YAW, T = 5.0, (1.0, -0.5)


@pytest.fixture(scope="module")
def pair():
    cfg = psv.Config()
    cfg.max_range = 30.0
    cfg.ransacNumInliers = 2
    lcd = psv.PsvBevLoop(cfg)
    query = lcd.compute_features(make_scene(1))
    loop = lcd.compute_features(move(make_scene(2), YAW, T))
    return lcd, query, loop


def yaw_of(pose):
    return np.degrees(np.arctan2(pose[1, 0], pose[0, 0]))


def test_features(pair):
    _, query, _ = pair
    assert [b.shape for b in query.bev] == [(200, 200)] * 3
    for k, d in zip(query.keypoints, query.descriptors):
        assert k.shape[1] == len(psv.KEYPOINT_COLUMNS) and d.shape == (len(k), 32) and d.dtype == np.uint8
        assert len(k) > 100


def test_verification_recovers_the_motion(pair):
    lcd, q, l = pair
    pose, inliers = lcd.geometric_verification(q.descriptors, l.descriptors, q.keypoints, l.keypoints)
    assert inliers > 100
    assert yaw_of(pose) == pytest.approx(YAW, abs=1.0)
    assert np.linalg.norm(pose[:2, 2] - T) < 0.3


def test_draw_gives_the_same_result_and_images(pair):
    lcd, q, l = pair
    (pose, inliers), images = lcd.geometric_verification_and_draw(
        q.descriptors, l.descriptors, q.keypoints, l.keypoints, q.bev, l.bev)
    assert yaw_of(pose) == pytest.approx(YAW, abs=1.0)
    assert [i.shape for i in images] == [(200, 400, 3)] * 3


def test_one_layer_by_hand(pair):
    lcd, q, l = pair
    matches = lcd.match_orb_descriptors(q.descriptors[0], l.descriptors[0])
    assert matches.shape == (len(q.descriptors[0]), 3)
    pose, inliers = lcd.ransac_kabsch_umeyama_world(matches, q.keypoints[0], l.keypoints[0])
    assert len(inliers) > 50 and yaw_of(pose) == pytest.approx(YAW, abs=1.0)


def test_rigid_transformation():
    lcd = psv.PsvBevLoop()
    src = np.random.default_rng(0).uniform(-5, 5, (20, 2)).astype(np.float32)
    a = np.radians(30)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = (src @ rot.T + [2, 3]).astype(np.float32)
    pose = lcd.compute_rigid_transformation(src, dst)
    assert pose[:2, :2] == pytest.approx(rot, abs=1e-4) and pose[:2, 2] == pytest.approx([2, 3], abs=1e-4)


def test_database_needs_a_vocabulary(pair):
    lcd, q, _ = pair
    with pytest.raises(RuntimeError, match="vocabulary"):
        lcd.query_loop(q.descriptors, 0)
    db = psv.PsvBevLoop()
    db.load_vocab(REPO / "vocab" / "sv_vocab.dbow")
    db.add_submap([], q.keypoints, q.descriptors)
    assert len(db) == 1


def test_submap_store(pair):
    lcd, q, l = pair
    store = psv.PsvBevLoop(lcd.config)
    assert store.add_submap([3, 4], l.keypoints, l.descriptors) == 0 and len(store) == 1
    s = store.get_submap(0)
    assert s.frame_indices == [3, 4] and np.array_equal(s.descriptors[1], l.descriptors[1])
    pose, _ = store.geometric_verification(q.keypoints, q.descriptors, 0)
    assert yaw_of(pose) == pytest.approx(YAW, abs=1.0)
    store.update_submap(0, q.keypoints, q.descriptors)
    assert np.array_equal(store.get_submap(0).descriptors[0], q.descriptors[0])
    with pytest.raises(IndexError):
        store.get_submap(1)
    store.clear_data()
    assert len(store) == 0


def test_detector_agrees_with_the_class(pair):
    _, q, l = pair
    params = psv.Params()
    params.bev.max_range = 30.0
    det = psv.Detector(params)
    v, images = det.verify_and_draw(q, l)
    assert v is not None and v.yaw_deg == pytest.approx(YAW, abs=1.0)
    assert np.hypot(v.dx - T[0], v.dy - T[1]) < 0.3
    assert len(images) == 3 and images[0].shape == (200, 400, 3)
    f = det.compute_features(make_scene(1))
    g = psv.PsvBevLoop(psv.Config.from_params(params)).compute_features(make_scene(1))
    assert all(np.array_equal(a, b) for a, b in zip(f.descriptors, g.descriptors))


def test_features_round_trip_through_numpy(pair, tmp_path):
    _, q, _ = pair
    f = psv.KeyframeFeatures()
    f.keypoints, f.descriptors = q.keypoints, q.descriptors
    psv.save_features(tmp_path / "kf.yml.gz", f)
    g = psv.load_features(tmp_path / "kf.yml.gz")
    assert all(np.allclose(a, b) for a, b in zip(g.keypoints, q.keypoints))
    assert all(np.array_equal(a, b) for a, b in zip(g.descriptors, q.descriptors))
