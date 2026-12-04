"""SI S4.1, S4.3 and S7: paired tests that the main text relies on.

1. Yield R2, D+U against D at the default design, from the paired refit of SynRFP request 98
   (data/default_context/yield_cells.csv). The 40 expanded Buchwald-Hartwig holdouts enter as ten iteration
   means. Wilcoxon signed-rank, Holm-corrected over the five panels.
2. Classification MLP MCC, D+U (the selected classification design, WL radius 2, parity) against D (default)
   on the 25 shared grouped partitions. Wilcoxon signed-rank, Holm-corrected over the 14 benchmarks.
3. Condition ranking within held-out Buchwald-Hartwig substrate pairs. Per-holdout results are averaged to ten
   iteration means weighted by pairs. Wilcoxon signed-rank tests compare top-1 success with ranking recipes by
   their training mean (success rate for classifiers), and mean within-pair Spearman correlation with zero,
   each Holm-corrected over the 15 model and learner combinations.

4. Yield R2, D+U against D at the default radius under the random forest (D from request 93, D+U from
   request 105), with the units and correction of 1.

Writes data/default_context/{yield,forest_yield,classification,ranking}_tests.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import holm  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "data/default_context"


def finish(rows, name):
    t = pd.DataFrame(rows)
    for column in [c for c in t.columns if c.startswith("p_")]:
        t[column + "_holm"] = holm(t[column].to_numpy())
    t.to_csv(OUT / f"{name}_tests.csv", index=False)
    print(t.round(4).to_string(index=False))


cells = pd.read_csv(OUT / "yield_cells.csv")
rows = []
for panel, g in cells.groupby("panel"):
    w = g.pivot_table(index="split", columns="arm", values="r2")
    if panel == "ncs_cluster_ood":
        w = w.groupby(w.index.str.split("_").str[0]).mean()
    assert not w.isna().any().any(), panel
    rows.append(dict(panel=panel, n=len(w), r2_d=w.D.mean(), r2_du=w.DU.mean(), du_wins=int((w.DU > w.D).sum()),
                     p_value=stats.wilcoxon(w.DU, w.D).pvalue))
assert len(rows) == 5
finish(rows, "yield")

forest = pd.read_csv(ROOT / "data/yield_learner/cells.csv").query("learner == 'rf_regressor' and representation == 'synrfp_default'")
pooled = pd.read_csv(ROOT / "data/yield_default/rf_cells.csv")
rows = []
for panel, g in pooled.groupby("panel"):
    w = pd.DataFrame({"DU": g.set_index("split").r2, "D": forest[forest.panel == panel].set_index("split").r2})
    assert not w.isna().any().any(), panel
    if panel == "ncs_cluster_ood":
        w = w.groupby(w.index.str.split("_").str[0]).mean()
    rows.append(dict(panel=panel, n=len(w), r2_d=w.D.mean(), r2_du=w.DU.mean(), du_wins=int((w.DU > w.D).sum()),
                     p_value=stats.wilcoxon(w.DU, w.D).pvalue))
assert len(rows) == 5
finish(rows, "forest_yield")

c = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/classification_eval_cells.csv")
c = c[c.model.eq("mlp") & c.method.isin(["synrfp_default", "synrfp_optimal"])]
rows = []
for dataset, g in c.groupby("dataset"):
    w = g.pivot_table(index=["repeat", "fold"], columns="method", values="mcc")
    assert len(w) == 25 and not w.isna().any().any(), dataset
    diff = w.synrfp_optimal - w.synrfp_default
    rows.append(dict(dataset=dataset, n=25, du_minus_d=diff.mean(), du_wins=int((diff > 0).sum()),
                     p_value=stats.wilcoxon(diff).pvalue))
assert len(rows) == 14
finish(rows, "classification")

mlp = pd.read_csv(ROOT / "data/yield_ood/condition_ranking.csv").assign(learner="released_mlp")
clf = pd.read_csv(ROOT / "data/yield_learner/classifier_ranking.csv")
# D+U, the default yield design, from request 105
du_reg = pd.read_csv(ROOT / "data/yield_default/condition_ranking.csv").query("method == 'DU'").assign(learner="released_mlp")
du_clf = pd.read_csv(ROOT / "data/yield_default/classifier_ranking.csv").query("method == 'DU'")
both = pd.concat([mlp, clf, du_reg[mlp.columns], du_clf[clf.columns]], ignore_index=True)
both = both[both.split.ne("all_40_holdouts")].assign(iteration=lambda d: d.split.str.split("_").str[0])


def by_iteration(frame, value, weight):
    f = frame.dropna(subset=[value])
    f = f[f[weight] > 0]
    return f.groupby("iteration").apply(lambda g: np.average(g[value], weights=g[weight]), include_groups=False)


rows = []
for (learner, method), g in both[~both.method.str.startswith("training")].groupby(["learner", "method"]):
    baseline = "training_recipe_mean" if learner == "released_mlp" else "training_recipe_success"
    b = both[both.method.eq(baseline) & both.learner.isin(["released_mlp" if learner == "released_mlp" else "train_baseline"])]
    top, base = by_iteration(g, "top1_success_rate", "n_pairs"), by_iteration(b, "top1_success_rate", "n_pairs")
    rho = by_iteration(g, "spearman_mean", "n_spearman_defined")
    assert len(top) == 10 and top.index.equals(base.index), (learner, method, len(top), len(base))
    rows.append(dict(learner=learner, method=method, n=len(top), top1=g.top1_success_rate.mul(g.n_pairs).sum() / 609,
                     top1_baseline=b.top1_success_rate.mul(b.n_pairs).sum() / 609, spearman=rho.mean(),
                     p_top1=stats.wilcoxon(top - base).pvalue, p_spearman=stats.wilcoxon(rho).pvalue))
assert len(rows) == 15
finish(rows, "ranking")
