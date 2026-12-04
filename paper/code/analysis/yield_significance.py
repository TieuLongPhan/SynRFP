"""SI S4: within-panel comparison of the seven fingerprints on yield (R2).

Friedman test followed by Conover's post hoc test, Holm-corrected over the 21 pairs, as for the other
resampled scores. Blocks are the splits of each panel; the expanded Buchwald-Hartwig cluster holdouts use
the ten iteration means of four holdouts. The same tests are applied to the random forest of request 93,
where the SynRFP default column is D+U from request 105
(data/yield_default/rf_cells.csv). Also prints the Default against Selected
p-values and the MLP tests with all 40 cluster holdouts as blocks. Writes
data/method_comparison/yield_conover.csv and yield_rf_conover.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import conover_friedman, holm  # noqa: E402

ROOT = HERE.parents[1]
METHODS = ["synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]


def tests(cells, task, label):
    """Rows for each SynRFP column against each other fingerprint, and the Default against Selected p-value."""
    rows, pairs = [], {}
    for protocol, g in cells.groupby("protocol"):
        Y = g.pivot_table(index="split", columns="method", values="r2")[METHODS]
        assert not Y.isna().any().any()
        A = Y.to_numpy()
        friedman = stats.friedmanchisquare(*A.T).pvalue
        P = conover_friedman(A)
        iu = np.triu_indices(len(METHODS), 1)
        adj = np.ones_like(P)
        adj[iu] = holm(P[iu])
        adj.T[iu] = adj[iu]
        pairs[protocol] = adj[0, 1]
        for ours in METHODS[:2]:
            for other in METHODS[2:]:
                diff = (Y[ours] - Y[other]).mean()
                p = adj[METHODS.index(ours), METHODS.index(other)]
                verdict = "equivalent" if p >= .05 else ("better" if diff > 0 else "worse")
                rows.append(dict(task=task, dataset=protocol, synrfp=ours, other=other, n_blocks=len(Y),
                                 friedman_p=friedman, mean_diff=diff, p_holm=p, verdict_np=verdict))
    out = pd.DataFrame(rows)
    print(label, "\n", out.groupby(["synrfp", "verdict_np"]).size(), sep="")
    print("first against second SynRFP column, Holm p:", {k: round(v, 4) for k, v in pairs.items()})
    return out


def iteration_means(cells, column):
    """Relabel the 40 cluster holdouts by their iteration, so that the pivot averages four holdouts."""
    cells = cells.copy()
    cluster = cells[column].str.contains("cluster")
    cells.loc[cluster, "split"] = cells.loc[cluster, "split"].str.split("_").str[0]
    return cells


mlp = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/yield_eval_cells.csv")
out = tests(iteration_means(mlp, "protocol"), "yield", "MLP")
out.to_csv(ROOT / "data/method_comparison/yield_conover.csv", index=False)
tests(mlp[mlp.protocol.str.contains("cluster")], "yield", "MLP, 40 cluster holdouts as blocks")

forest = pd.read_csv(ROOT / "data/yield_learner/cells.csv")
forest = forest[forest.learner.eq("rf_regressor") & forest.representation.isin(METHODS[1:])]
default = pd.read_csv(ROOT / "data/yield_default/rf_cells.csv").assign(representation="synrfp_default")  # D+U
forest = pd.concat([forest, default[forest.columns]], ignore_index=True)
forest = forest.rename(columns={"panel": "protocol", "representation": "method"})
rf = tests(iteration_means(forest, "protocol"), "yield_rf", "Random forest")
rf.to_csv(ROOT / "data/method_comparison/yield_rf_conover.csv", index=False)
