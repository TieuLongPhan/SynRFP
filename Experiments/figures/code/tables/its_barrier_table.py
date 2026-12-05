"""SI S3.3.2: change, pooled context and atom-mapped context on the barrier datasets (SynRFP request 97).

Same tokenizer, sketch, 2,048-bit width, learner and splits for every input. Reads data/its_barriers/cells.csv.
On the 25 random-CV splits, ITS and D+ITS are each compared with D+U by Wilcoxon signed-rank tests,
Holm-corrected over the 16 contrasts. The five grouped folds are too few for this test, so folds won against
D+U are counted. SNAr has no author atom maps and was not fitted.

Writes data/its_barriers/tests.csv and its_table.tex.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import holm  # noqa: E402

OUT = HERE.parents[1] / "data/its_barriers"
ARMS = ["D", "DU", "ITS", "ITS_center", "D_ITS"]
COMPARED = ["ITS", "D_ITS"]
NAMES = dict(b97xd3="B97-D3", cyclo="Cyclo", e2="E2", e2sn2="E2/SN2", gdb7="GDB7", rdb7="RDB7", rgd1="RGD1",
             sn2="SN2")

cells = pd.read_csv(OUT / "cells.csv")
cells = cells[cells.scope.eq("full")]
tables = {p: cells[cells.protocol.eq(p)].pivot_table(index=["dataset", "repeat", "fold"], columns="arm",
                                                     values="rmse")[ARMS] for p in ("random", "reactant_grouped")}
rows = []
for protocol, n in (("random", 25), ("reactant_grouped", 5)):
    for dataset, g in tables[protocol].groupby(level="dataset"):
        assert len(g) == n and not g.isna().any().any(), (dataset, protocol)
        for arm in COMPARED:
            rows.append(dict(dataset=dataset, protocol=protocol, arm=arm, n_splits=n, rmse=g[arm].mean(),
                             rmse_du=g.DU.mean(), wins=int((g[arm] < g.DU).sum()),
                             p=stats.wilcoxon(g[arm], g.DU).pvalue if n == 25 else float("nan")))
tests = pd.DataFrame(rows)
m = tests.protocol.eq("random")
tests.loc[m, "p_holm"] = holm(tests.loc[m, "p"].to_numpy())
tests.to_csv(OUT / "tests.csv", index=False)
print(tests.round(4).to_string(index=False))
key = tests.set_index(["protocol", "dataset", "arm"])

lines = []
for protocol, title in (("random", r"Random CV, \(p\) against \(D\)+\(U\)"),
                        ("reactant_grouped", r"Grouped CV, folds lower than \(D\)+\(U\)")):
    if lines:
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    means = tables[protocol].groupby(level="dataset").mean()
    for dataset in NAMES:
        v = means.loc[dataset]
        row = [NAMES[dataset]] + [rf"\(\mathbf{{{v[a]:.3f}}}\)" if v[a] == v.min() else f"{v[a]:.3f}" for a in ARMS]
        for arm in COMPARED:
            r = key.loc[(protocol, dataset, arm)]
            if protocol == "random":
                row.append(r"\(<\)0.001" if r.p_holm < .001 else f"{r.p_holm:.3f}")
            else:
                row.append(f"{int(r.wins)} of 5")
        lines.append(" & ".join(row) + r" \\")
head = r"""\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{RMSE} & \multicolumn{2}{c}{Against \(D\)+\(U\)} \\
\cmidrule(lr){2-6}\cmidrule(l){7-8}
Dataset & \(D\) & \(D\)+\(U\) & ITS & ITS center & \(D\)+ITS & ITS & \(D\)+ITS \\
\midrule
"""
(OUT / "its_table.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
