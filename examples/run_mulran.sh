#!/usr/bin/env bash
# Full pipeline on one MulRan ROS 2 bag: convert, extract, evaluate (DBoW and HBST), plot.
#
#   examples/run_mulran.sh /path/to/MulRan/bags2/Riverside02 Riverside02
#
# Uses the shipped vocabulary (vocab/sv_vocab.dbow) and config/psv_config.yaml.
# Outputs: data/<name>/ (converted scans), work/<name>/ (features),
#          results/<name>_dbow/, results/<name>_hbst/,
#          results/<name>_pr.png, results/<name>_pr_threshold.png, results/<name>_tp_threshold.png
# Set BUILD to your build folder if it is not ./build. The Python scripts run with uv (README).
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <mulran bag folder> <name>" >&2
    exit 1
fi
BAG=$1
NAME=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${BUILD:-$ROOT/build}
cd "$ROOT"

command -v uv >/dev/null || { echo "uv not found: install it first (see README)" >&2; exit 1; }
for tool in psv_extract psv_eval; do
    [ -x "$BUILD/tools/$tool" ] || { echo "$BUILD/tools/$tool not found: build first (see README)" >&2; exit 1; }
done

echo "== 1/4 convert the bag to a scan folder"
[ -f "data/$NAME/poses.csv" ] || uv run scripts/mulran_bag_to_folder.py "$BAG" "data/$NAME"

echo "== 2/4 extract keyframe features"
[ -f "work/$NAME/keyframes.csv" ] || "$BUILD/tools/psv_extract" --dataset generic --input "data/$NAME" --out "work/$NAME"

echo "== 3/4 detect loops and score"
"$BUILD/tools/psv_eval" --features "work/$NAME" --backend dbow --vocab vocab/sv_vocab.dbow \
    --out "results/${NAME}_dbow" --overwrite --quiet
"$BUILD/tools/psv_eval" --features "work/$NAME" --backend hbst \
    --out "results/${NAME}_hbst" --overwrite --quiet

echo "== 4/4 plot"
uv run scripts/plot_pr.py "results/${NAME}_dbow" "results/${NAME}_hbst" --labels DBoW HBST \
    --title "$NAME" --out "results/${NAME}_pr.png"
uv run scripts/plot_pr.py "results/${NAME}_dbow" "results/${NAME}_hbst" --labels DBoW HBST \
    --title "$NAME" --vs-threshold --out "results/${NAME}_pr_threshold.png"
uv run scripts/plot_pr.py "results/${NAME}_dbow" "results/${NAME}_hbst" --labels DBoW HBST \
    --title "$NAME" --tp-vs-threshold --out "results/${NAME}_tp_threshold.png"
