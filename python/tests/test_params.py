import copy

import pytest

import psv_bev_loop as psv
from conftest import REPO


def test_defaults_and_config_file():
    p = psv.Params()
    assert p.verification.ransac_min_inliers == 2
    q = psv.Params(REPO / "config" / "psv_config.yaml")
    assert psv.same_feature_params(p, q) == (True, "")


def test_nested_assignment_and_round_trip(tmp_path):
    p = psv.Params()
    p.bev.grid_step = 0.25
    p.bev.layer_heights = [0.4, 1.0, 1.2]
    p.evaluation.distance_threshold = 10.0
    p.save(tmp_path / "p.yaml")
    q = psv.load_params(tmp_path / "p.yaml")
    assert q.bev.grid_step == pytest.approx(0.25)
    assert q.bev.layer_heights == pytest.approx([0.4, 1.0, 1.2])
    assert q.evaluation.distance_threshold == pytest.approx(10.0)
    same, diff = psv.same_feature_params(psv.Params(), q)
    assert not same and diff


def test_copy_is_independent():
    p = psv.Params()
    q = copy.deepcopy(p)
    q.bev.grid_step = 1.0
    assert p.bev.grid_step == pytest.approx(0.3)


def test_validate_and_unknown_key(tmp_path):
    p = psv.Params()
    p.bev.grid_step = -1.0
    with pytest.raises(RuntimeError):
        p.validate()
    (tmp_path / "bad.yaml").write_text("%YAML 1.0\n---\nbev:\n  grid_stepp: 0.3\n")
    with pytest.raises(RuntimeError):
        psv.load_params(tmp_path / "bad.yaml")


def test_header_config_from_params():
    p = psv.Params()
    p.verification.ransac_inlier_dist = 2.0
    c = psv.Config.from_params(p)
    assert c.ransacNumInliers == p.verification.ransac_min_inliers
    assert c.inlierDistThSq == pytest.approx(4.0)
    assert c.hRef == pytest.approx(list(p.bev.layer_heights))
