"""SI S4.4: default SynRFP against D-MPNN on each barrier dataset, with reaction similarity and tests.

Similarity is the mean Tanimoto similarity of each reaction to its nearest neighbor
(data/barrier_diversity, from code/analysis/barrier_diversity.py). RMSE means and SDs come from the released barrier
cells, and p-values from code/analysis/neural_significance.py (Friedman and Conover, Holm-corrected over 21 pairs).

The similarity input uses pooled tables that differ in size from the benchmark for SNAr (443 against 503
rows) and GDB7 (11,961 against 11,926).

Writes data/neural_comparison/dmpnn_table.tex.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/benchmark_refresh/source_data"
NAMES = dict(b97xd3="B97-D3", cyclo="Cyclo", e2="E2", e2sn2="E2/SN2", gdb7="GDB7", rdb7="RDB7", rgd1="RGD1",
             sn2="SN2", snar="SNAr")

cells = pd.read_csv(SRC / "barrier_eval_cells.csv")
ours = cells[cells.method.eq("synrfp_default")]
grouped = ours[ours.protocol.str.endswith("group_kfold")].groupby("dataset").rmse.agg(["mean", "std"])
per = pd.read_csv(SRC / "barrier_random_per_repeat.csv").groupby(["dataset", "method"]).rmse.agg(["mean", "std"])
random = per.xs("synrfp_default", level="method")
dmr = per.xs("dmpnn", level="method").rename(columns=dict(mean="rmse_mean", std="rmse_sd"))
dm = pd.read_csv(SRC / "dmpnn_matched.csv")
dmg = dm[dm.protocol.str.contains("group")].set_index("dataset")
tests = pd.read_csv(ROOT / "data/neural_comparison/barrier_conover.csv").set_index(["task", "protocol"])
sim = pd.read_csv(ROOT / "data/barrier_diversity/diversity.csv").set_index("dataset").nn_sim


def score(mean, sd, best):
    value = rf"\mathbf{{{mean:.3f}}}" if best else f"{mean:.3f}"
    return rf"\({value}\)\,{{\color{{gray}}\scriptsize\(\pm{sd:.3f}\)}}"


def pvalue(p):
    return r"\(<\)0.001" if p < .001 else f"{p:.3f}"


rows = []
for k in sim.sort_values().index:
    row = [NAMES[k], f"{sim[k]:.2f}"]
    for kind, a, b in (("barrier_random", random, dmr), ("barrier_grouped", grouped, dmg)):
        x, y = a.loc[k], b.loc[k]
        row += [score(x["mean"], x["std"], x["mean"] < y.rmse_mean), score(y.rmse_mean, y.rmse_sd, y.rmse_mean < x["mean"])]
        if kind == "barrier_grouped":
            row.append(f"{x['mean'] / y.rmse_mean:.2f}")
        row.append(pvalue(tests.loc[(kind, k)].p_holm))
    rows.append(" & ".join(row) + r" \\")
head = r"""\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & Neighbor & \multicolumn{3}{c}{Random CV} & \multicolumn{4}{c}{Grouped CV} \\
\cmidrule(lr){3-5}\cmidrule(l){6-9}
Dataset & similarity & \texttt{SynRFP} & \texttt{D-MPNN} & \(p\) & \texttt{SynRFP} & \texttt{D-MPNN} & Ratio & \(p\) \\
\midrule
"""
(ROOT / "data/neural_comparison/dmpnn_table.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
