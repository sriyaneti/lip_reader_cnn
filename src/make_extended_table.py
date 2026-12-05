"""Appendix table: original checkpoints vs. the same runs extended by 250 steps.
Reads results/{b2,aug,ours}_*_summary.csv and results/{b2x,augx,oursx}_*_summary.csv."""
import csv, os, sys
from decimal import Decimal, ROUND_HALF_UP
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def pct1(x): return str((Decimal(str(x)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
def load(tag, ds):
    p = os.path.join(ROOT, "results", f"{tag}_{ds}_summary.csv")
    if not os.path.exists(p): return None
    return {r["condition"]: float(r["wer"]) for r in csv.DictReader(open(p))}
MODELS = [("b2", "Clean FT"), ("aug", "Aug FT"), ("ours", "Ours")]
ROWS = [("clean", "Clean"), ("occlusion1", "Occlusion 30\\%"), ("corrupt_avg", "Corruption avg.")]
out = [r"\begin{table}[h]", r"  \centering",
       r"  \caption{WER (\%) of the selected checkpoints (``sel.'', used in the main text) and of the same checkpoints trained for 250 further steps (``+250''; fresh AdamW, peak learning rate $2\times10^{-5}$, 50 warm-up steps, same data settings). The extension was run after the first test results were available and is reported for completeness; Aug FT is extended from its selected step 2,000, the other two from step 2,500.}",
       r"  \label{tab:extended}", r"  \small", r"  \begin{tabular}{lcccccc}", r"    \toprule",
       "    & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in MODELS) + r" \\",
       "    Condition" + " & sel. & +250" * 3 + r" \\", r"    \midrule"]
for ds, name in [("grid_test", "GRID"), ("wildvsr", "WildVSR")]:
    out.append(rf"    \multicolumn{{7}}{{l}}{{\textit{{{name}}}}} \\")
    for c, label in ROWS:
        cells = []
        for t, _ in MODELS:
            for tag in (t, t + "x"):
                s = load(tag, ds); cells.append(pct1(s[c]) if s and c in s else "--")
        out.append(f"    {label} & " + " & ".join(cells) + r" \\")
    if ds == "grid_test": out.append(r"    \midrule")
out += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
open(os.path.join(ROOT, "report", "sections", "extended_table.tex"), "w").write("\n".join(out))
print("\n".join(out))
