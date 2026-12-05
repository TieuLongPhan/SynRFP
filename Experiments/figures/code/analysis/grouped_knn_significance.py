"""SI S4: Friedman and Conover tests that complement the repeated cross-validation of MLP MCC and random-CV RMSE.

Activation-barrier RMSE on the five reactant-grouped folds of the nine datasets, and 5-nearest-neighbor MCC
on the 25 splits of the 14 classification benchmarks. Exact repeats of a design (default and selected on
barriers) are tested once. Writes data/method_comparison/{barrier_grouped,knn}_conover.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import conover_friedman, distinct_columns, holm  # noqa: E402

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
OUT = ROOT / "data/method_comparison"
METHODS = ["synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]


def analyse(task, frame, value, unit, higher_better, n_units):
    rows = []
    for ds, g in frame.groupby("dataset"):
        Y = g.pivot(index=unit, columns="method", values=value)[METHODS]
        assert len(Y) == n_units and not Y.isna().any().any(), (task, ds, Y.shape)
        A, column = distinct_columns(Y)
        k = A.shape[1]
        friedman = stats.friedmanchisquare(*A.T).pvalue
        P = conover_friedman(A)
        iu = np.triu_indices(k, 1)
        adj = np.ones((k, k))
        adj[iu] = holm(P[iu])
        adj.T[iu] = adj[iu]
        for ours in METHODS[:2]:
            for other in METHODS[2:]:
                diff = Y[ours].mean() - Y[other].mean()
                p = adj[column[METHODS.index(ours)], column[METHODS.index(other)]]
                better = (diff > 0) == higher_better
                verdict = "equivalent" if p >= .05 or friedman >= .05 else ("better" if better else "worse")
                rows.append(dict(task=task, dataset=ds, synrfp=ours, other=other, n_blocks=len(Y),
                                 friedman_p=friedman, mean_diff=diff, p_holm=p, verdict_np=verdict))
    return pd.DataFrame(rows)


barrier = pd.read_csv(SRC / "barrier_eval_cells.csv")
barrier = barrier[barrier.protocol.str.endswith("group_kfold")]
knn = pd.read_csv(SRC / "classification_eval_cells.csv")
knn = knn[knn.model.eq("knn")].assign(unit=lambda x: x.repeat.astype(str) + "_" + x.fold.astype(str))
for name, table in (("barrier_grouped", analyse("barrier_grouped", barrier, "rmse", "split", False, 5)),
                    ("knn", analyse("knn", knn, "mcc", "unit", True, 25))):
    table.to_csv(OUT / f"{name}_conover.csv", index=False)
    print(name)
    print(table.groupby(["synrfp", "other"]).verdict_np.value_counts().unstack(fill_value=0).to_string())
    print("Friedman p max", table.friedman_p.max())
