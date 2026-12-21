#!/usr/bin/env python3
"""Plot precision-recall curves of one or more psv_eval runs (step 4 of the pipeline).

Each input is a psv_eval run folder (its pr_curve.csv is read) or a pr_curve.csv file.
Each point of a curve is one inlier threshold; see docs/evaluation.md.

    uv run scripts/plot_pr.py results/Riverside02_dbow results/Riverside02_hbst --labels DBoW HBST --out pr.png

With --vs-threshold, precision and recall are plotted against tau = inlier threshold / 3, the
threshold per BEV layer (a detection is verified on three layers), as in the paper; with
--tp-vs-threshold, the number of true positives (TP) is plotted against the inlier threshold.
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


def read_curve(path: Path):
    """Return a list of dicts with keys threshold, tp, fp, fn, precision, recall."""
    if path.is_dir():
        path = path / "pr_curve.csv"
    if not path.is_file():
        sys.exit(f"plot_pr.py: no such file: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"plot_pr.py: {path} is empty")
    keys = ("inlier_threshold", "TP", "FP", "FN", "precision", "recall")
    if any(k not in rows[0] for k in keys):
        sys.exit(f"plot_pr.py: {path}: not a pr_curve.csv (columns {list(rows[0])})")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="run folders or CSV files")
    ap.add_argument("--labels", nargs="+", help="legend labels, one per input (default: folder names)")
    ap.add_argument("--out", type=Path, help="image to write (.png, .pdf, .svg); default: show a window")
    ap.add_argument("--title", default="Loop closure precision-recall")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--vs-threshold", action="store_true",
                      help="plot precision and recall against tau = inlier threshold / 3")
    mode.add_argument("--tp-vs-threshold", action="store_true",
                      help="plot the number of true positives (TP) against the inlier threshold")
    args = ap.parse_args()

    if args.labels and len(args.labels) != len(args.inputs):
        sys.exit("plot_pr.py: give one label per input")
    if len(args.inputs) > len(COLORS):
        sys.exit(f"plot_pr.py: at most {len(COLORS)} curves in one plot")

    import matplotlib
    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    print(f"{'curve':<28} {'max F1':>7} {'at inliers':>10} {'R@100%P':>8}")
    precision_handles, recall_handles = [], []
    tp_max = 0
    for i, inp in enumerate(args.inputs):
        curve, path = read_curve(inp)
        label = args.labels[i] if args.labels else (inp.name if inp.is_dir() else path.parent.name or path.stem)
        pts = [c for c in curve if c["tp"] + c["fp"] > 0]  # precision undefined without detections
        best_f1, best_t, r100 = summarize(curve)
        print(f"{label:<28} {best_f1:7.3f} {(f'{best_t:g}' if best_t is not None else '-'):>10} {r100:8.3f}")
        if args.vs_threshold:
            # x: tau = threshold / NUM_LAYERS. Precision: solid line, triangles. Recall: dashed line,
            # circles. One colour per run.
            (hp,) = ax.plot([c["threshold"] / NUM_LAYERS for c in pts], [c["precision"] for c in pts],
                            color=COLORS[i], lw=2, marker="^", ms=5, mec="white", mew=1, label=label)
            (hr,) = ax.plot([c["threshold"] / NUM_LAYERS for c in curve], [c["recall"] for c in curve],
                            color=COLORS[i], lw=2, ls="--", marker="o", ms=4, mec="white", mew=1, label=label)
            precision_handles.append(hp)
            recall_handles.append(hr)
        elif args.tp_vs_threshold:
            ax.plot([c["threshold"] for c in curve], [c["tp"] for c in curve], color=COLORS[i], lw=2,
                    marker="o", ms=4, mec="white", mew=1, label=label)
            tp_max = max([tp_max] + [c["tp"] for c in curve])
        else:
            pts.sort(key=lambda c: c["recall"])
            ax.plot([c["recall"] for c in pts], [c["precision"] for c in pts], color=COLORS[i], lw=2,
                    marker="o", ms=4, mec="white", mew=1, label=f"{label} (max F1 {best_f1:.2f})")

    threshold_label = "Inlier threshold (summed inliers a detection needs)"
    if args.vs_threshold:
        ax.set_ylim(0, 1.03)
        ax.set_xlim(left=0)
        ax.set_xlabel("Inlier threshold per layer  tau = threshold / 3", color=TEXT)
        ax.set_ylabel("Precision, recall", color=TEXT)
    elif args.tp_vs_threshold:
        ax.set_ylim(0, tp_max * 1.05 + 1)
        ax.set_xlim(left=0)
        ax.set_xlabel(threshold_label, color=TEXT)
        ax.set_ylabel("True positives (TP)", color=TEXT)
    else:
        ax.set_ylim(0, 1.03)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Recall  TP / (TP + FN)", color=TEXT)
        ax.set_ylabel("Precision  TP / (TP + FP)", color=TEXT)
    ax.set_title(args.title, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    if args.vs_threshold:
        # Two legends, as precision and recall share the colours of the runs.
        leg = ax.legend(handles=precision_handles, title="Precision", loc="lower left",
                        frameon=False, labelcolor=TEXT)
        ax.add_artist(leg)
        ax.legend(handles=recall_handles, title="Recall", loc="lower right", frameon=False, labelcolor=TEXT)
    elif args.tp_vs_threshold and len(args.inputs) > 1:
        ax.legend(loc="lower left", frameon=False, labelcolor=TEXT)
    elif len(args.inputs) > 1:
        ax.legend(loc="lower left", frameon=False, labelcolor=TEXT)
    elif args.labels:
        ax.set_title(f"{args.title}: {args.labels[0]}", color=TEXT, loc="left")
    fig.text(0.01, 0.01, "each point is one inlier threshold", color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout()

    if args.out:
        fig.savefig(args.out)
        print(f"written {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
