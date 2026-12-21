"""The four steps on the synthetic two-lap sequence, as in the README walkthrough."""

import warnings

import numpy as np
import pytest

import psv_bev_loop as psv
from conftest import small_params


@pytest.fixture(scope="module")
def extracted(loop_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "seq"
    summary = psv.extract_sequence("generic", loop_dataset, out, small_params(), save_bev=True, verbose=False)
    return out, summary


def test_extract(extracted):
    out, s = extracted
    assert s.keyframes > 30 and s.scans_used == s.scans_read
    seq = psv.ExtractedSequence(out)
    assert len(seq) == s.keyframes
    assert psv.same_feature_params(seq.params, small_params())[0]
    f = seq.load_features(3, bev=True)
    assert f.bev[0].shape == (200, 200) and len(f.keypoints[0]) > 0
    assert seq.keyframes[3].pose.shape == (4, 4)
    for name in ("keyframes.csv", "config.yaml", "extract_info.yaml"):
        assert (out / name).exists()


def test_extract_refuses_to_overwrite(extracted, loop_dataset):
    out, _ = extracted
    with pytest.raises(RuntimeError, match="overwrite"):
        psv.extract_sequence("generic", loop_dataset, out, small_params(), verbose=False)


def test_scans_and_keyframe_builder(loop_dataset):
    params = small_params()
    builder = psv.KeyframeBuilder(params.keyframes)
    source = psv.open_scan_source("generic", loop_dataset)
    maps = [builder.take_local_map() for scan in source if builder.add_scan(scan)]
    assert len(maps) > 30 and maps[0].cloud.shape[1] == 3


def test_train_evaluate_score(extracted, tmp_path):
    out, _ = extracted
    vocab = psv.train_vocabulary(out, tmp_path / "v.dbow", k=5, L=2, verbose=False)
    assert vocab.words > 0 and (tmp_path / "v.yaml").exists()

    results = {}
    for backend in ("dbow", "hbst"):
        e = psv.evaluate_sequence(out, tmp_path / backend, backend=backend, vocabulary=tmp_path / "v.dbow",
                                  verbose=False)
        assert e.keyframes == len(psv.ExtractedSequence(out))
        assert e.score.queries_with_revisit > 0 and e.detections > 0
        assert e.score.max_f1 > 0.5
        results[backend] = e
        for name in ("detections.csv", "pr_curve.csv", "summary.yaml", "eval_info.yaml"):
            assert (tmp_path / backend / name).exists()

    detections = psv.read_detections_csv(tmp_path / "dbow" / "detections.csv")
    assert len(detections) == results["dbow"].detections

    again = psv.score_run(tmp_path / "dbow", tmp_path / "again", verbose=False)
    assert again.max_f1 == pytest.approx(results["dbow"].score.max_f1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        psv.score_run(tmp_path / "dbow", tmp_path / "w1", window=1, verbose=False)
    assert any("window" in str(x.message) for x in w)


def test_detect_and_score_in_memory(extracted):
    out, _ = extracted
    seq = psv.ExtractedSequence(out)
    features = [seq.load_features(i) for i in range(len(seq))]
    result = psv.detect_loops("hbst", seq.params, features, verbose=False)
    score = psv.score_detections(seq.keyframes, result.detections, seq.params.evaluation)
    assert len(score.curve) == seq.params.evaluation.inlier_threshold_count
    assert score.summary.detections == len(result.detections) > 0
    assert len(result.timings) == len(seq)
    assert np.all(np.diff([c.inlier_threshold for c in score.curve]) > 0)
