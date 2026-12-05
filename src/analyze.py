"""Analyze a per-clip results CSV from evaluate.py.

Usage: python src/analyze.py results/<name>.csv [--grid] [--top 15]
Prints WER per condition, per-slot accuracy (GRID CSVs, auto-detected or --grid),
and top substitution pairs; writes results/<name>_analysis.md.
"""
import argparse
import os
from collections import Counter, defaultdict

import csv

import jiwer

SLOTS = ["command", "color", "preposition", "letter", "digit", "adverb"]


def align_pairs(ref, hyp):
    """Return list of (op, ref_word, hyp_word) from jiwer alignment."""
    r, h = ref.split(), hyp.split()
    out = jiwer.process_words(ref if ref else "<empty>", hyp if hyp else "<empty>")
    res = []
    for ch in out.alignments[0]:
        for k in range(ch.ref_end_idx - ch.ref_start_idx if ch.type != "insert" else ch.hyp_end_idx - ch.hyp_start_idx):
            ri, hi = ch.ref_start_idx + k, ch.hyp_start_idx + k
            rw = r[ri] if ch.type != "insert" and ri < len(r) else None
            hw = h[hi] if ch.type != "delete" and hi < len(h) else None
            res.append((ch.type, rw, hw))
    return res


def condition_wer(df):
    rows = []
    for cond in dict.fromkeys(r["condition"] for r in df):
        g = [r for r in df if r["condition"] == cond]
        w = jiwer.wer([r["ref"] for r in g], [r["hyp"] or "<empty>" for r in g])
        rows.append([cond, len(g), w, sum(float(r["clip_wer"]) for r in g) / len(g)])
    return ["condition", "n", "corpus_wer", "mean_clip_wer"], rows


def slot_accuracy(df):
    hits = defaultdict(Counter)  # cond -> slot -> correct
    tot = defaultdict(Counter)
    for row in df:
        r, h = row["ref"].split(), row["hyp"].split()
        if len(r) != 6:
            continue
        if len(h) == 6:
            matched = [r[i] == h[i] for i in range(6)]
        else:
            matched = []
            for op, rw, hw in align_pairs(row["ref"], row["hyp"]):
                if op == "insert":
                    continue
                matched.append(op == "equal")
            matched = (matched + [False] * 6)[:6]
        for i, s in enumerate(SLOTS):
            tot[row["condition"]][s] += 1
            hits[row["condition"]][s] += int(matched[i])
    conds = list(dict.fromkeys(r["condition"] for r in df))
    rows = [[c] + [hits[c][s] / tot[c][s] if tot[c][s] else float("nan") for s in SLOTS] for c in conds]
    return ["condition"] + SLOTS, rows


def substitutions(df, top):
    c = Counter()
    for row in df:
        for op, rw, hw in align_pairs(row["ref"], row["hyp"]):
            if op == "substitute":
                c[(rw, hw)] += 1
    return c.most_common(top)


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def md_table(t):
    cols, rows = t
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def txt_table(t):
    cols, rows = t
    return "\n".join("  ".join(f"{fmt(v):>14}" for v in r) for r in [cols] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--grid", action="store_true", help="force GRID slot analysis")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    with open(a.csv, newline="") as f:
        df = list(csv.DictReader(f))

    md = [f"# Analysis of `{os.path.basename(a.csv)}`", ""]
    w = condition_wer(df)
    print("== WER per condition ==\n" + txt_table(w))
    md += ["## WER per condition", "", md_table(w), ""]

    is_grid = a.grid or sum(len(r["ref"].split()) == 6 for r in df) > 0.9 * len(df)
    if is_grid:
        s = slot_accuracy(df)
        print("\n== Per-slot accuracy ==\n" + txt_table(s))
        md += ["## Per-slot accuracy (GRID)", "", md_table(s), ""]

    for cond in [None] + list(dict.fromkeys(r["condition"] for r in df)):
        sub = df if cond is None else [r for r in df if r["condition"] == cond]
        if cond is not None and cond != "clean":
            continue
        subs = substitutions(sub, a.top)
        title = f"Top {a.top} substitutions ({'all conditions' if cond is None else cond})"
        print(f"\n== {title} ==")
        md += [f"## {title}", "", "| count | ref | hyp |", "|---|---|---|"]
        for (rw, hw), n in subs:
            print(f"{n:5d}  {rw} -> {hw}")
            md.append(f"| {n} | {rw} | {hw} |")
        md.append("")

    out = os.path.splitext(a.csv)[0] + "_analysis.md"
    with open(out, "w") as f:
        f.write("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
