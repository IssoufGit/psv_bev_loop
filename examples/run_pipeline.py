#!/usr/bin/env python3
"""The pipeline of examples/run_mulran.sh, written with the Python package psv_bev_loop.

    uv run examples/run_pipeline.py data/Riverside02 --name Riverside02
    uv run examples/run_pipeline.py --bag /path/to/MulRan/bags2/Riverside02 --name Riverside02

Steps (each is one call of psv_bev_loop, see docs/python.md):
  1. with --bag: convert the MulRan ROS 2 bag to a 'generic' folder data/<name>/
  2. extract keyframes and their BEV features        -> work/<name>/
  3. detect loops and score them, per backend         -> results/<name>_<backend>/
  4. draw the three figures of scripts/plot_metrics.py -> results/<name>_plots/

Folders are relative to the repository (or to --root). A step whose output exists is skipped,
unless --overwrite is given. The BEV images are saved (work/<name>/bev/) so that
examples/inspect_detection.py can draw the matches of a detection; --no-bev skips them.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import psv_bev_loop as psv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_metrics  # noqa: E402  (scripts/plot_metrics.py)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=Path, help="'generic' dataset folder (not needed with --bag)")
    ap.add_argument("--bag", type=Path, help="MulRan ROS 2 bag folder, converted to data/<name>/ first")
    ap.add_argument("--name", required=True, help="name of the outputs, e.g. Riverside02")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "psv_config.yaml", help="parameter file")
    ap.add_argument("--vocab", type=Path, default=ROOT / "vocab" / "sv_vocab.dbow", help="DBoW3 vocabulary")
    ap.add_argument("--backends", nargs="+", default=["dbow", "hbst"], choices=("dbow", "hbst"))
    ap.add_argument("--no-bev", action="store_true", help="do not save the BEV images")
    ap.add_argument("--overwrite", action="store_true", help="redo the steps whose outputs exist")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="folder for data/, work/ and results/ (default: the repository)")
    args = ap.parse_args()
    if (args.input is None) == (args.bag is None):
        ap.error("give either a dataset folder or --bag")
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the converter's

    root = args.root.resolve()
    data = root / "data" / args.name if args.bag else args.input.resolve()
    work = root / "work" / args.name
    results = root / "results"

    if args.bag:
        print("== convert the bag")
        if args.overwrite or not (data / "poses.csv").exists():
            subprocess.run([sys.executable, str(ROOT / "scripts" / "mulran_bag_to_folder.py"), str(args.bag),
                            str(data)], check=True)

    print("== extract keyframe features")
    if args.overwrite or not (work / "keyframes.csv").exists():
        psv.extract_sequence("generic", data, work, psv.Params(args.config), save_bev=not args.no_bev,
                             overwrite=args.overwrite)

    print("== detect loops and score")
    runs = []
    for backend in args.backends:
        out = results / f"{args.name}_{backend}"
        # the parameters are those the features were extracted with (work/<name>/config.yaml)
        run = psv.evaluate_sequence(work, out, backend=backend, vocabulary=args.vocab, overwrite=True,
                                    query_progress=False)
        runs.append((backend, out, run.score))

    print("== plot")
    plots = results / f"{args.name}_plots"
    plots.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    plot_metrics.apply_style(matplotlib, pgf=False)
    import matplotlib.pyplot as plt
    labels = [{"dbow": "DBoW", "hbst": "HBST"}[b] for b, _, _ in runs]
    curves = plot_metrics.load_runs([out for _, out, _ in runs], labels)
    for name, fig in plot_metrics.draw(plt, curves, args.name):
        fig.savefig(plots / f"{name}.png")

    print(f"\n{'backend':<8} {'max F1':>7} {'R@100%P':>8} {'AP':>6}")
    for (backend, _, s), label in zip(runs, labels):
        print(f"{label:<8} {s.max_f1:7.3f} {s.recall_at_full_precision:8.3f} {s.average_precision:6.3f}")
    print(f"figures in {plots}")


if __name__ == "__main__":
    main()
