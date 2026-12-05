"""SI S7.5: the nonparametric workflow of Ash et al. 2025 on the reactant-grouped folds of reagent and
condition prediction. Friedman test over the seven fingerprints with the five folds as blocks (condition
scores averaged over the five optimizer seeds of each fold), then Conover's post hoc test, Holm-corrected
over the 21 pairs. Writes data/method_comparison/grouped_folds_conover.csv and prints the text numbers.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import conover_friedman, holm  # noqa: E402

METHODS = ["synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
rows = []
for task in ("reagent", "condition"):
    t = pd.read_csv(SRC / f"{task}_eval_cells.csv")
    g = t[t.protocol == "group_disjoint"].copy()
    g["fold"] = g.split.str.extract(r"(group_fold\d)", expand=False)
    Y = g.groupby(["fold", "method"]).micro_f1.mean().unstack()[METHODS]
    fr = stats.friedmanchisquare(*[Y[m] for m in METHODS]).pvalue
    P = conover_friedman(Y.to_numpy())
    iu = np.triu_indices(len(METHODS), 1)
    adj = np.ones_like(P); adj[iu] = holm(P[iu]); adj[(iu[1], iu[0])] = adj[iu]
    for ours in METHODS[:2]:
        for other in METHODS[2:]:
            i, j = METHODS.index(ours), METHODS.index(other)
            rows.append({"task": task, "synrfp": ours, "other": other, "n_folds": len(Y), "friedman_p": fr,
                         "mean_diff": float((Y[ours] - Y[other]).mean()), "p_holm": adj[i, j]})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/method_comparison/grouped_folds_conover.csv", index=False)
print(out.round(4).to_string())
