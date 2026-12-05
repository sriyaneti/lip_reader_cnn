#!/bin/sh
# Evaluate one checkpoint on GRID test and WildVSR (clean + 10 corruptions each), then rebuild report assets.
# Usage: sh src/eval_all.sh <tag> <checkpoint>      tag = b1 | b2 | aug | ours
#   sh src/eval_all.sh b2   checkpoints/baseline2_clean.pth
#   sh src/eval_all.sh aug  checkpoints/aug_corrupt.pth
#   sh src/eval_all.sh ours checkpoints/ours_consistency.pth
set -e
cd "$(dirname "$0")/.." && . ./env.sh
TAG=$1; CKPT=$2
python src/evaluate.py --ckpt "$CKPT" --data data/crops/grid_test --conditions all --out "results/${TAG}_grid_test.csv" --beam 5
python src/analyze.py "results/${TAG}_grid_test.csv"
python src/evaluate.py --ckpt "$CKPT" --data data/crops/wildvsr --conditions all --out "results/${TAG}_wildvsr.csv" --beam 5
python src/analyze.py "results/${TAG}_wildvsr.csv"
python src/make_report_assets.py
