"""Merge per-shard CSVs from `evaluate.py --shard I/N` into the normal unsharded outputs.

python src/merge_shards.py --data data/crops/wildvsr --conditions all --out results/b2_wildvsr.csv \
    results/b2_wildvsr.shard0of5.csv results/b2_wildvsr.shard1of5.csv ...

Writes <out> with rows in the same order an unsharded run writes them (manifest order, then condition order) and
<out stem>_summary.csv via evaluate.write_summary (corpus-level WER recomputed over all clips). Fails if any
(clip, condition) is missing or duplicated. --data/--conditions/--limit must match the evaluate.py runs.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import CONDITIONS, write_rows, write_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conditions", default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args()

    conds = CONDITIONS if a.conditions == "all" else a.conditions.split(",")
    with open(Path(a.data) / "manifest.csv") as f:
        ids = [it["id"] for it in list(csv.DictReader(f))[: a.limit]]

    by_key = {}
    for s in a.shards:
        with open(s) as f:
            for r in csv.DictReader(f):
                k = (r["id"], r["condition"])
                if k in by_key:
                    sys.exit(f"duplicate row {k} (in {s})")
                by_key[k] = r
    want = [(i, c) for i in ids for c in conds]
    missing = [k for k in want if k not in by_key]
    extra = set(by_key) - set(want)
    if missing or extra:
        sys.exit(f"shard rows do not match manifest x conditions: {len(missing)} missing (e.g. {missing[:3]}), "
                 f"{len(extra)} unexpected (e.g. {sorted(extra)[:3]})")

    rows = [by_key[k] for k in want]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, out)
    print(f"merged {len(a.shards)} shards, {len(rows)} rows")
    write_summary(rows, conds, out)


if __name__ == "__main__":
    main()
