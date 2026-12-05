#!/bin/sh
# Like eval_all.sh, but each dataset is evaluated as N parallel shards (evaluate.py --shard I/N), then merged
# into the usual results/<tag>_<set>.csv + _summary.csv, analyzed, and the report assets rebuilt.
# Usage: sh src/eval_parallel.sh <tag> <checkpoint> [nshards=5]
#   SETS="wildvsr" sh src/eval_parallel.sh b2 checkpoints/b2_clean_ft.pth 5     # skip GRID
# Env: SETS     datasets to run, subset of "grid_test wildvsr" (default both, in that order)
#      THREADS  torch CPU threads per shard (default 2)
#      LIMIT    optional --limit (first LIMIT clips, applied before sharding) -- for quick tests
#      CONDS    conditions (default all)
#      REPORT=0 skip make_report_assets.py at the end
# Shard CSVs/logs: results/<tag>_<set>.shard<I>of<N>.{csv,log}
set -e
cd "$(dirname "$0")/.." && . ./env.sh
TAG=$1; CKPT=$2; N=${3:-5}
[ -n "$TAG" ] && [ -n "$CKPT" ] || { echo "usage: sh src/eval_parallel.sh <tag> <checkpoint> [nshards]" >&2; exit 2; }
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT" >&2; exit 2; }
SETS=${SETS:-"grid_test wildvsr"}; THREADS=${THREADS:-2}; CONDS=${CONDS:-all}
LIM=""; [ -n "$LIMIT" ] && LIM="--limit $LIMIT"
mkdir -p results

for SET in $SETS; do
  OUT="results/${TAG}_${SET}.csv"
  echo "=== $SET: $N shards -> $OUT ($(date '+%H:%M:%S'))"
  PIDS=""; SHARDS=""
  i=0
  while [ $i -lt "$N" ]; do
    S="results/${TAG}_${SET}.shard${i}of${N}"
    rm -f "$S.csv"
    python src/evaluate.py --ckpt "$CKPT" --data "data/crops/$SET" --conditions "$CONDS" $LIM --beam 5 \
      --shard "$i/$N" --threads "$THREADS" --out "$S.csv" > "$S.log" 2>&1 &
    PIDS="$PIDS $!"; SHARDS="$SHARDS $S.csv"
    i=$((i + 1))
  done
  FAIL=0; i=0
  for P in $PIDS; do
    if ! wait "$P"; then echo "!!! shard $i/$N of $SET FAILED, see results/${TAG}_${SET}.shard${i}of${N}.log" >&2; FAIL=1; fi
    i=$((i + 1))
  done
  [ $FAIL -eq 0 ] || { echo "!!! $SET: shard failure(s), not merging" >&2; exit 1; }
  grep -h "decodes in" results/${TAG}_${SET}.shard*of${N}.log || true
  python src/merge_shards.py --data "data/crops/$SET" --conditions "$CONDS" $LIM --out "$OUT" $SHARDS
  python src/analyze.py "$OUT"
  echo "=== $SET done ($(date '+%H:%M:%S'))"
done
[ "${REPORT:-1}" = 0 ] || python src/make_report_assets.py
