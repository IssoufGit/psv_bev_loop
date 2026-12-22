#!/usr/bin/env python3
"""Look at one detection of a run: its verification and the inlier matches of each BEV layer.

    uv run examples/inspect_detection.py results/Riverside02_dbow --list
    uv run examples/inspect_detection.py results/Riverside02_dbow --query 120 --out inspect/

The run is a psv_eval / evaluate_sequence output folder. Its features folder (eval_info.yaml)
must hold the BEV images, i.e. be extracted with save_bev=True (psv_extract --save-bev); this
is the default of examples/run_pipeline.py.

For the chosen detection (--query, or by default the one with the most inliers) the script
prints the detection, verifies the pair again with the run's parameters (RANSAC is randomly
seeded, so the inliers can differ a little from detections.csv), and says whether it is a true
or a false positive: the keyframes are closer or farther than the run's distance threshold
(docs/evaluation.md). It writes layer_0.png ... layer_2.png: the query BEV image on the left,
the candidate's on the right, and the RANSAC inlier matches between them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import psv_bev_loop as psv


def read_yaml_value(path: Path, key: str) -> str:
    """The value of a top-level `key: value` line of a YAML file written by the tools."""
    for line in path.read_text().splitlines():
        k, sep, v = line.partition(":")
        if sep and k.strip() == key:
            return v.strip().strip('"')
    sys.exit(f"inspect_detection.py: no '{key}' in {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="psv_eval output folder")
    ap.add_argument("--query", type=int, help="query keyframe of the detection (default: most inliers)")
    ap.add_argument("--list", action="store_true", help="list the detections and stop")
    ap.add_argument("--out", type=Path, help="folder for the images (default: <run>/inspect/q<query>/)")
    args = ap.parse_args()

    params = psv.Params(args.run / "config.yaml")
    d_max = params.evaluation.distance_threshold
    seq = psv.ExtractedSequence(read_yaml_value(args.run / "eval_info.yaml", "features"))
    detections = psv.read_detections_csv(args.run / "detections.csv")
    if not detections:
        sys.exit(f"inspect_detection.py: {args.run} has no detection")
    position = [k.pose[:3, 3] for k in seq.keyframes]

    def distance(d):
        return float(np.linalg.norm(position[d.query] - position[d.match]))

    if args.list:
        print(f"{'query':>6} {'match':>6} {'inliers':>8} {'distance [m]':>13}  "
              f"(TP if distance < {d_max:g} m)")
        for d in detections:
            kind = "TP" if distance(d) < d_max else "FP"
            print(f"{d.query:6d} {d.match:6d} {d.inliers:8d} {distance(d):13.2f}  {kind}")
        return

    if args.query is None:
        det = max(detections, key=lambda d: d.inliers)
    else:
        det = next((d for d in detections if d.query == args.query), None)
        if det is None:
            sys.exit(f"inspect_detection.py: keyframe {args.query} has no detection in {args.run} "
                     "(see --list)")

    try:
        query = seq.load_features(det.query, bev=True)
        candidate = seq.load_features(det.match, bev=True)
    except RuntimeError as e:
        sys.exit(f"inspect_detection.py: {e}")

    print(f"detection   query {det.query} -> keyframe {det.match}: {det.inliers} inliers, "
          f"dx {det.dx:.2f} m, dy {det.dy:.2f} m, yaw {det.yaw_deg:.2f} deg")
    verification, images = psv.Detector(params).verify_and_draw(query, candidate)
    if verification is None:
        # RANSAC is randomly seeded: a pair near the limits of the checks can pass in one run and
        # fail in the next. The images still show the inliers each layer found.
        print("verified    rejected this time")
    else:
        print(f"verified    {verification.inliers} inliers, dx {verification.dx:.2f} m, "
              f"dy {verification.dy:.2f} m, yaw {verification.yaw_deg:.2f} deg")
    dist = distance(det)
    kind = "true" if dist < d_max else "false"
    print(f"distance    {dist:.2f} m between the keyframes: {kind} positive (threshold {d_max:g} m)")

    out = args.out or args.run / "inspect" / f"q{det.query}"
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib.image
    for layer, image in enumerate(images):
        if image is not None:
            matplotlib.image.imsave(out / f"layer_{layer}.png", image[..., ::-1])  # OpenCV BGR -> RGB
    print(f"match images in {out}")


if __name__ == "__main__":
    main()
