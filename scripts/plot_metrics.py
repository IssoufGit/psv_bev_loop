#!/usr/bin/env python3
"""Plot the evaluation metrics of one or more psv_eval runs (step 4 of the pipeline).

Each input is a psv_eval run folder (its pr_curve.csv is read) or a pr_curve.csv file. Three
figures are drawn, one point per inlier threshold (see docs/evaluation.md):

    pr.png            precision against recall
    pr_threshold.png  precision and recall against tau
    tp_threshold.png  number of true positives (TP) against tau

tau = inlier threshold / 3 is the threshold per BEV layer (a detection is verified on three
layers), as in the paper.

The figures are sized for one column of a two-column paper and use Computer Modern fonts.
--format pgf writes PGF files to \\input in a LaTeX document (needs a LaTeX installation).

    uv run scripts/plot_metrics.py results/Riverside02_dbow results/Riverside02_hbst \\
        --labels DBoW HBST --out results/Riverside02_plots
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

# Categorical colours, used in this fixed order (validated light-mode palette).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
GRID = "#d9d9d9"
NUM_LAYERS = 3  # BEV layers per keyframe; the inlier threshold is summed over them
TAU_LABEL = r"Inlier matches threshold per layer ($\tau$)"

# One column of a two-column paper (IFAC: 3.48 in), 6:8 aspect ratio.
WIDTH = 3.48
HEIGHT = WIDTH * 6 / 8
LINE_WIDTH = 1.2
MARKER_SIZE = 3.5
MARKER_EVERY = 2  # a marker on every other threshold keeps dense curves readable


def apply_style(mpl, pgf):
    """Computer Modern fonts at paper sizes. PGF output lets LaTeX set the text."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "legend.title_fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.edgecolor": TEXT,
        "axes.linewidth": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.framealpha": 0.9,
        "legend.edgecolor": GRID,
        "savefig.dpi": 300,
    })
    if pgf:
        mpl.use("pgf")
        mpl.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False})
    else:
        # Computer Modern shipped with matplotlib: the LaTeX look without LaTeX.
        mpl.rcParams.update({"font.serif": ["cmr10"], "mathtext.fontset": "cm",
                             "axes.formatter.use_mathtext": True})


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


def line(ax, x, y, color, marker, label, lw=LINE_WIDTH):
    (h,) = ax.plot(x, y, color=color, lw=lw, marker=marker, ms=MARKER_SIZE, markevery=MARKER_EVERY,
                   mfc=color, mec=color, alpha=0.9, label=label)
    return h


def finish(fig, ax, title, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    ax.grid(True)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)


def plot_pr(plt, runs, title):
    """Precision against recall."""
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    for i, (label, curve, best_f1) in enumerate(runs):
        pts = sorted(detected(curve), key=lambda c: c["recall"])
        # No markers: many thresholds share the same point (e.g. precision 1).
        line(ax, [c["recall"] for c in pts], [c["precision"] for c in pts], COLORS[i], None,
             f"{label} (max F1 {best_f1:.2f})", lw=1.8)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.04)
    ax.legend(loc="lower left")
    finish(fig, ax, title, "Recall", "Precision")
    return fig


def plot_pr_threshold(plt, runs, title):
    """Recall (circles) and precision (triangles) against tau, in the colour of each run."""
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    recall_handles, precision_handles = [], []
    for i, (label, curve, _) in enumerate(runs):
        pts = detected(curve)
        recall_handles.append(line(ax, tau(curve), [c["recall"] for c in curve], COLORS[i], "o", label))
        precision_handles.append(line(ax, tau(pts), [c["precision"] for c in pts], COLORS[i], "^", label))
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.04)
    # Two legends, as recall and precision share the colours of the runs.
    leg = ax.legend(handles=recall_handles, title="Recall", loc="lower left")
    ax.add_artist(leg)
    ax.legend(handles=precision_handles, title="Precision", loc="lower right")
    finish(fig, ax, title, TAU_LABEL, "Recall, precision")
    return fig


def plot_tp_threshold(plt, runs, title):
    """Number of true positives against tau."""
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    tp_max = 0
    for i, (label, curve, _) in enumerate(runs):
        line(ax, tau(curve), [c["tp"] for c in curve], COLORS[i], "^", label)
        tp_max = max([tp_max] + [c["tp"] for c in curve])
    ax.set_xlim(left=0)
    ax.set_ylim(0, tp_max * 1.05 + 1)
    ax.legend(loc="lower left")
    finish(fig, ax, title, TAU_LABEL, "True positives (TP)")
    return fig


FIGURES = (("pr", plot_pr), ("pr_threshold", plot_pr_threshold), ("tp_threshold", plot_tp_threshold))


def load_runs(inputs, labels=None):
    """(label, curve, max F1) of each run folder or pr_curve.csv; labels default to folder names."""
    runs = []
    for i, inp in enumerate(map(Path, inputs)):
        curve, path = read_curve(inp)
        label = labels[i] if labels else (inp.name if inp.is_dir() else path.parent.name or path.stem)
        runs.append((label, curve, summarize(curve)[0]))
    return runs


def draw(plt, runs, title=None):
    """The three figures, as (name, matplotlib figure) pairs. Call apply_style first."""
    return [(name, plot(plt, runs, title)) for name, plot in FIGURES]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="run folders or pr_curve.csv files")
    ap.add_argument("--labels", nargs="+", help="legend labels, one per input (default: folder names)")
    ap.add_argument("--out", type=Path, help="folder to write the three figures to; default: show them")
    ap.add_argument("--format", default="png", choices=("png", "pdf", "svg", "pgf"), help="image format")
    ap.add_argument("--title", help="title of the figures (default: none)")
    args = ap.parse_args()

    if args.labels and len(args.labels) != len(args.inputs):
        sys.exit("plot_metrics.py: give one label per input")
    if len(args.inputs) > len(COLORS):
        sys.exit(f"plot_metrics.py: at most {len(COLORS)} runs in one plot")
    pgf = args.format == "pgf"
    if pgf and not args.out:
        sys.exit("plot_metrics.py: --format pgf needs --out")
    if pgf and not shutil.which("pdflatex"):
        sys.exit("plot_metrics.py: --format pgf needs LaTeX (pdflatex); use pdf or svg without it")

    import matplotlib
    if args.out and not pgf:
        matplotlib.use("Agg")
    apply_style(matplotlib, pgf)
    import matplotlib.pyplot as plt

    runs = load_runs(args.inputs, args.labels)
    print(f"{'run':<28} {'max F1':>7} {'at inliers':>10} {'R@100%P':>8}")
    for label, curve, _ in runs:
        best_f1, best_t, r100 = summarize(curve)
        print(f"{label:<28} {best_f1:7.3f} {(f'{best_t:g}' if best_t is not None else '-'):>10} {r100:8.3f}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in draw(plt, runs, args.title):
        if args.out:
            out = args.out / f"{name}.{args.format}"
            fig.savefig(out)
            print(f"written {out}")
    if not args.out:
        plt.show()


if __name__ == "__main__":
    main()
