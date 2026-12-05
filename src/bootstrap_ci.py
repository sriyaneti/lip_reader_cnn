"""Bootstrap 95% confidence intervals for corpus-level WER, and paired bootstrap model differences.

Usage (after `source env.sh`):
    python src/bootstrap_ci.py [--results-dir results] [--out report/sections/significance_table.tex]
                               [--n-boot 10000] [--seed 0]

Reads <results-dir>/<model>_<dataset>.csv (columns: condition,id,ref,hyp,clip_wer) for every model
present. A clip is kept only if it has a parseable row for all 11 conditions, so a CSV that is still
being written loses only its incomplete clips. Per clip and condition we store the word-error count
(S+D+I, jiwer, upper-cased exactly as src/wer.py) and the reference length, so corpus WER over any
multiset of clips is sum(errors) / sum(ref words) -- identical to src/evaluate.py `write_summary`.

Resampling: clips are drawn with replacement (n_boot resamples, fixed seed); the SAME clip draw is
used for every condition (so the corruption average is over one clip set) and, for paired
differences, for both models (computed on the clips both models have).
"""
import argparse
import csv
import sys
from pathlib import Path

import jiwer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report_assets import MODELS, pct1  # noqa: E402
from wer import wer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DATASETS = [("GRID", "grid_test"), ("WildVSR", "wildvsr")]
CONDS = ["clean"] + [f"{c}{l}" for c in ["blur", "lowres", "occlusion", "framedrop", "jpeg"] for l in (0, 1)]
CORRUPT = CONDS[1:]
FULL_N = {"GRID": 200, "WildVSR": 100}
NAMES = {k: v for k, v in MODELS}
NAMES["ours"] = "Ours"
COMPARISONS = [("aug", "b2"), ("ours", "aug"), ("ours", "b2")]
# metric key -> (label, which datasets)
METRICS = [("clean", "Clean", ("GRID", "WildVSR")),
           ("corrupt_avg", "Corruption avg.", ("GRID", "WildVSR")),
           ("occlusion1", "Occlusion 30\\%", ("GRID",)),
           ("lowres1", "Low-res $\\times$8", ("GRID",)),
           ("framedrop1", "Frame drop 40\\%", ("GRID",))]


def clip_errors(ref, hyp):
    """(S+D+I, N) for one clip, normalised as in src/wer.py."""
    ref, hyp = ref.upper(), hyp.upper()
    n = len(ref.split())
    if not hyp.strip():
        return n, n  # all deletions
    o = jiwer.process_words(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, o.hits + o.substitutions + o.deletions


def load(path):
    """-> (ids, E [n_clips, 11], N [n_clips, 11], rows) for clips complete in all conditions, or None."""
    if not path.exists():
        return None
    by = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("condition") not in CONDS or not r.get("id") or r.get("ref") is None or r.get("hyp") is None \
                    or r.get("clip_wer") in (None, ""):  # last column empty -> truncated line
                continue
            by.setdefault(r["id"], {})[r["condition"]] = r
    ids = sorted(i for i, d in by.items() if len(d) == len(CONDS))
    if not ids:
        return None
    E = np.zeros((len(ids), len(CONDS)))
    N = np.zeros((len(ids), len(CONDS)))
    for i, cid in enumerate(ids):
        for j, c in enumerate(CONDS):
            E[i, j], N[i, j] = clip_errors(by[cid][c]["ref"], by[cid][c]["hyp"])
    rows = [by[cid][c] for cid in ids for c in CONDS]
    return ids, E, N, rows


def metrics(W, E, N):
    """W: [B, n] resample counts -> dict metric -> [B] values (fractions)."""
    wer_c = (W @ E) / (W @ N)  # [B, 11]
    out = {c: wer_c[:, j] for j, c in enumerate(CONDS)}
    out["corrupt_avg"] = wer_c[:, 1:].mean(axis=1)
    return out


def point(E, N):
    return {k: float(v[0]) for k, v in metrics(np.ones((1, E.shape[0])), E, N).items()}


def resample_counts(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    W = np.zeros((n_boot, n))
    np.add.at(W, (np.arange(n_boot)[:, None], idx), 1)
    return W


def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_ci(est, lo, hi, signed=False):
    def f(x):
        s = f"{pct1(x):.1f}"
        if signed and not s.startswith("-"):
            s = "+" + s
        return s.replace("-", "$-$") if signed else s
    return f"{f(est)} [{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(REPO / "results"))
    ap.add_argument("--out", default=str(REPO / "report/sections/significance_table.tex"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rd = Path(a.results_dir)

    data = {}  # (model, dataset) -> (ids, E, N)
    for ds, stem in DATASETS:
        for m, _ in MODELS:
            d = load(rd / f"{m}_{stem}.csv")
            if d is None:
                continue
            ids, E, N, rows = d
            data[(m, ds)] = (ids, E, N)
            # sanity: per-clip counts reproduce src/wer.py corpus WER (same function as evaluate.py)
            p = point(E, N)
            ref = wer([r["ref"] for r in rows if r["condition"] == "clean"],
                      [r["hyp"] for r in rows if r["condition"] == "clean"])
            assert abs(p["clean"] - ref) < 1e-12, (m, ds, p["clean"], ref)

    # --- per-model CIs ---
    single = {}  # (m, ds) -> metric -> (est, lo, hi, n)
    print(f"Bootstrap: {a.n_boot} resamples, seed {a.seed}; WER in %.\n")
    print("Per-model 95% CIs")
    for (m, ds), (ids, E, N) in data.items():
        W = resample_counts(len(ids), a.n_boot, a.seed)
        bs, p = metrics(W, E, N), point(E, N)
        single[(m, ds)] = {k: (p[k], *ci(bs[k]), len(ids)) for k in ("clean", "corrupt_avg")}
        for k in ("clean", "corrupt_avg"):
            e, lo, hi, n = single[(m, ds)][k]
            print(f"  {ds:8s} {NAMES[m]:12s} {k:12s} n={n:3d}  {fmt_ci(e, lo, hi)}")
        sp = rd / f"{m}_{dict(DATASETS)[ds]}_summary.csv"
        if sp.exists() and len(ids) == FULL_N[ds]:
            with open(sp) as f:
                summ = {r["condition"]: r["wer"] for r in csv.DictReader(f)}
            bad = [c for c in summ if f"{p[c]:.4f}" != summ[c]]
            print(f"    summary check vs {sp.name}: {'OK (all ' + str(len(summ)) + ' rows match)' if not bad else 'MISMATCH ' + str(bad)}")

    # --- paired differences ---
    paired = {}  # (a, b, ds, metric) -> (est, lo, hi, frac<0, n)
    print("\nPaired differences (A - B), 95% CI, fraction of resamples with diff < 0")
    for ma, mb in COMPARISONS:
        for ds, _ in DATASETS:
            if (ma, ds) not in data or (mb, ds) not in data:
                continue
            ia, Ea, Na = data[(ma, ds)]
            ib, Eb, Nb = data[(mb, ds)]
            common = sorted(set(ia) & set(ib))
            pa = [ia.index(c) for c in common]
            pb = [ib.index(c) for c in common]
            Ea, Na, Eb, Nb = Ea[pa], Na[pa], Eb[pb], Nb[pb]
            W = resample_counts(len(common), a.n_boot, a.seed)
            ba, bb = metrics(W, Ea, Na), metrics(W, Eb, Nb)
            qa, qb = point(Ea, Na), point(Eb, Nb)
            for k, _, dss in METRICS:
                if ds not in dss:
                    continue
                d = ba[k] - bb[k]
                paired[(ma, mb, ds, k)] = (qa[k] - qb[k], *ci(d), float((d < 0).mean()), len(common))
                e, lo, hi, fr, n = paired[(ma, mb, ds, k)]
                print(f"  {ds:8s} {NAMES[ma]} - {NAMES[mb]:9s} {k:12s} n={n:3d}  "
                      f"{fmt_ci(e, lo, hi)}  P(<0)={fr:.3f}")

    write_table(a.out, single, paired, a.n_boot)
    print("\nwrote", a.out)


def write_table(path, single, paired, n_boot):
    L = ["% Auto-generated by src/bootstrap_ci.py -- do not edit by hand.",
         "\\begin{table}[h]", "  \\centering",
         f"  \\caption{{Uncertainty of WER (percentage points): 95\\% confidence intervals from {n_boot:,} "
         "bootstrap resamples of test clips (the same resampled clips for every condition and, for "
         "differences, for both models); $P(\\Delta<0)$ is the fraction of resamples in which the first model "
         "has the lower WER.}",
         "  \\label{tab:significance}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
         "  \\begin{tabular}{lcccc}", "    \\toprule"]
    L.append("    & \\multicolumn{2}{c}{GRID} & \\multicolumn{2}{c}{WildVSR} \\\\")
    L.append("    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    L.append("    Model & Clean & Corruption avg. & Clean & Corruption avg. \\\\")
    L.append("    \\midrule")
    for m, _ in MODELS:
        if not any((m, ds) in single for ds, _ in DATASETS):
            continue
        cells = []
        for ds, _ in DATASETS:
            for k in ("clean", "corrupt_avg"):
                cells.append(fmt_ci(*single[(m, ds)][k][:3]) if (m, ds) in single else "--")
        part = [f"{ds} $n={single[(m, ds)]['clean'][3]}$" for ds, _ in DATASETS
                if (m, ds) in single and single[(m, ds)]["clean"][3] != FULL_N[ds]]
        name = NAMES[m] + (f" ({', '.join(part)})" if part else "")  # flag a partially evaluated model
        L.append(f"    {name} & " + " & ".join(cells) + " \\\\")
    if paired:
        L.append("    \\midrule")
        L.append("    Difference $\\Delta$ & GRID $\\Delta$ & $P(\\Delta<0)$ & WildVSR $\\Delta$ & $P(\\Delta<0)$ \\\\")
        for ma, mb in COMPARISONS:
            keys = [k for k, _, _ in METRICS if any((ma, mb, ds, k) in paired for ds, _ in DATASETS)]
            if not keys:
                continue
            L.append("    \\midrule")
            L.append(f"    \\multicolumn{{5}}{{l}}{{\\textit{{{NAMES[ma]} $-$ {NAMES[mb]}}}}} \\\\")
            for k, lab, _ in METRICS:
                if k not in keys:
                    continue
                cells = []
                for ds, _ in DATASETS:
                    v = paired.get((ma, mb, ds, k))
                    cells += [fmt_ci(*v[:3], signed=True), f"{v[3]:.3f}"] if v else ["--", "--"]
                L.append(f"    \\quad {lab} & " + " & ".join(cells) + " \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    Path(path).write_text("\n".join(L))


if __name__ == "__main__":
    main()
