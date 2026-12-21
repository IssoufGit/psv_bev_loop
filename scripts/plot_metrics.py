#!/usr/bin/env python3
"""Plot the evaluation metrics of one or more psv_eval runs (step 4 of the pipeline).

Each input is a psv_eval run folder (its pr_curve.csv is read) or a pr_curve.csv file. Three
figures are drawn, one point per inlier threshold (see docs/evaluation.md):

    pr.png            precision against recall
    pr_threshold.png  precision and recall against tau
    tp_threshold.png  number of true positives (TP) against tau

tau = inlier threshold / 3 is the threshold per BEV layer (a detection is verified on three
layers), as in the paper.

    uv run scripts/plot_metrics.py results/Riverside02_dbow results/Riverside02_hbst \\
        --labels DBoW HBST --out results/Riverside02_plots
"""
import argparse
import csv
import sys
from pathlib import Path

# Categorical colours, used in this fixed order (validated light-mode palette).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
NUM_LAYERS = 3  # BEV layers per keyframe; the inlier threshold is summed over them
TAU_LABEL = "Inlier threshold per layer  tau = threshold / 3"


def read_curve(path: Path):
    """Return a list of dicts with keys threshold, tp, fp, fn, precision, recall."""
    if path.is_dir():
        path = path / "pr_curve.csv"
    if not path.is_file():
        sys.exit(f"plot_metrics.py: no such file: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"plot_metrics.py: {path} is empty")
    keys = ("inlier_threshold", "TP", "FP", "FN", "precision", "recall")
    if any(k not in rows[0] for k in keys):
        sys.exit(f"plot_metrics.py: {path}: not a pr_curve.csv (columns {list(rows[0])})")
    curve = []
    for r in rows:
        t, tp, fp, fn, p, rec = (r[k] for k in keys)
        curve.append(dict(threshold=float(t), tp=int(tp), fp=int(fp), fn=int(fn),
                          precision=float(p), recall=float(rec)))
    return curve, path


def summarize(curve):
    """Max F1 (and its threshold) and recall at 100% precision, as in summary.yaml."""
    best_f1, best_t, r100 = 0.0, None, 0.0
    for c in curve:
        p, r = c["precision"], c["recall"]
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, c["threshold"]
        if c["fp"] == 0 and c["tp"] > 0:
            r100 = max(r100, r)
    return best_f1, best_t, r100


def detected(curve):
    """The points where precision is defined (at least one accepted detection)."""
    return [c for c in curve if c["tp"] + c["fp"] > 0]


def tau(points):
    return [c["threshold"] / NUM_LAYERS for c in points]


def style(fig, ax, title, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_title(title, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    fig.text(0.01, 0.01, "each point is one inlier threshold", color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout()


def plot_pr(plt, runs, title):
    """Precision against recall."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    for i, (label, curve, best_f1) in enumerate(runs):
        pts = sorted(detected(curve), key=lambda c: c["recall"])
        ax.plot([c["recall"] for c in pts], [c["precision"] for c in pts], color=COLORS[i], lw=2,
                marker="o", ms=4, mec="white", mew=1, label=f"{label} (max F1 {best_f1:.2f})")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    if len(runs) > 1:
        ax.legend(loc="lower left", frameon=False, labelcolor=TEXT)
    else:
        title = f"{title}: {runs[0][0]}"
    style(fig, ax, title, "Recall  TP / (TP + FN)", "Precision  TP / (TP + FP)")
    return fig


def plot_pr_threshold(plt, runs, title):
    """Precision (solid line, triangles) and recall (dashed line, circles) against tau."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    precision_handles, recall_handles = [], []
    for i, (label, curve, _) in enumerate(runs):
        pts = detected(curve)
        (hp,) = ax.plot(tau(pts), [c["precision"] for c in pts], color=COLORS[i], lw=2, marker="^", ms=5,
                        mec="white", mew=1, label=label)
        (hr,) = ax.plot(tau(curve), [c["recall"] for c in curve], color=COLORS[i], lw=2, ls="--",
                        marker="o", ms=4, mec="white", mew=1, label=label)
        precision_handles.append(hp)
        recall_handles.append(hr)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.03)
    # Two legends, as precision and recall share the colours of the runs.
    leg = ax.legend(handles=precision_handles, title="Precision", loc="lower left", frameon=False,
                    labelcolor=TEXT)
    ax.add_artist(leg)
    ax.legend(handles=recall_handles, title="Recall", loc="lower right", frameon=False, labelcolor=TEXT)
    style(fig, ax, title, TAU_LABEL, "Precision, recall")
    return fig


def plot_tp_threshold(plt, runs, title):
    """Number of true positives against tau."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    tp_max = 0
    for i, (label, curve, _) in enumerate(runs):
        ax.plot(tau(curve), [c["tp"] for c in curve], color=COLORS[i], lw=2, marker="o", ms=4,
                mec="white", mew=1, label=label)
        tp_max = max([tp_max] + [c["tp"] for c in curve])
    ax.set_xlim(left=0)
    ax.set_ylim(0, tp_max * 1.05 + 1)
    if len(runs) > 1:
        ax.legend(loc="lower left", frameon=False, labelcolor=TEXT)
    style(fig, ax, title, TAU_LABEL, "True positives (TP)")
    return fig


FIGURES = (("pr", plot_pr), ("pr_threshold", plot_pr_threshold), ("tp_threshold", plot_tp_threshold))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="run folders or pr_curve.csv files")
    ap.add_argument("--labels", nargs="+", help="legend labels, one per input (default: folder names)")
    ap.add_argument("--out", type=Path, help="folder to write the three figures to; default: show them")
    ap.add_argument("--format", default="png", choices=("png", "pdf", "svg"), help="image format")
    ap.add_argument("--title", default="Loop closure", help="title of the figures")
    args = ap.parse_args()

    if args.labels and len(args.labels) != len(args.inputs):
        sys.exit("plot_metrics.py: give one label per input")
    if len(args.inputs) > len(COLORS):
        sys.exit(f"plot_metrics.py: at most {len(COLORS)} runs in one plot")

    import matplotlib
    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    print(f"{'run':<28} {'max F1':>7} {'at inliers':>10} {'R@100%P':>8}")
    for i, inp in enumerate(args.inputs):
        curve, path = read_curve(inp)
        label = args.labels[i] if args.labels else (inp.name if inp.is_dir() else path.parent.name or path.stem)
        best_f1, best_t, r100 = summarize(curve)
        print(f"{label:<28} {best_f1:7.3f} {(f'{best_t:g}' if best_t is not None else '-'):>10} {r100:8.3f}")
        runs.append((label, curve, best_f1))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, plot in FIGURES:
        fig = plot(plt, runs, args.title)
        if args.out:
            out = args.out / f"{name}.{args.format}"
            fig.savefig(out)
            print(f"written {out}")
    if not args.out:
        plt.show()


if __name__ == "__main__":
    main()
