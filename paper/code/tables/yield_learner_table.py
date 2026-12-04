"""SI S7.3: yield with a random forest instead of the MLP, from request 93 (data/yield_learner).

Random forest regressor, 500 trees, square-root feature sampling, minimum leaf size one, seed 42, on the
same splits and fit-train rows as the released MLP results. Units and SDs follow Table si_tab:yield_r
(for the expanded BH cluster holdouts, the ten iteration means of four holdouts). Writes
data/yield_learner/yield_rf.tex and prints the numbers quoted in the text (ranks, Kendall tau, context
contrasts, success classifiers).
"""
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/yield_learner"
cells = pd.read_csv(D / "cells.csv")
cells = cells[cells.learner == "rf_regressor"]
# The default yield design is D+U (request 105); "synrfp_default" in request 93 is the signed delta alone
default = pd.read_csv(ROOT / "data/yield_default/rf_cells.csv").assign(representation="synrfp_default")
cells = pd.concat([cells[cells.representation != "synrfp_default"], default[cells.columns]], ignore_index=True)
PANELS = {"bh_random": "BH random", "bh_published_ood": "BH OOD", "suzuki_random": "Suzuki",
          "ncs_cluster_ood": "BH cluster OOD", "uspto_grouped": "USPTO grouped"}
METHODS = {"synrfp_default": r"\texttt{SynRFP} default", "synrfp_optimal": r"\texttt{SynRFP} selected",
           "drfp": r"\texttt{DRFP}", "crxnfp": r"\texttt{cRXNFP}", "rdkit_diff": r"\texttt{RDKit-d}",
           "rdkit_struct": r"\texttt{RDKit-s}", "rxnfp_mlm": r"\texttt{RXNFP-MLM}"}

# Evaluation unit: the split, except the ten iteration means of the cluster holdouts
cells["unit"] = cells.split.where(cells.panel != "ncs_cluster_ood", cells.split.str.split("_").str[0])
units = cells.groupby(["panel", "representation", "unit"]).r2.mean().reset_index()
mean = units.groupby(["representation", "panel"]).r2.mean().unstack()[list(PANELS)]
sd = units.groupby(["representation", "panel"]).r2.std().unstack()[list(PANELS)]
mean["mean5"], sd["mean5"] = mean.mean(axis=1), mean[list(PANELS)].std(axis=1)


def cell(m, s, style):
    core = {"bold": rf"\mathbf{{{m:.3f}}}", "under": rf"\underline{{{m:.3f}}}"}.get(style, f"{m:.3f}")
    return rf"\({core}\)\,{{\color{{gray}}\scriptsize\(\pm{s:.3f}\)}}"


lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         "Method & " + " & ".join(PANELS.values()) + r" & Mean of 5 \\", r"\midrule"]
sub = mean.loc[list(METHODS)]
order = {c: sub[c].round(3).sort_values(ascending=False).unique() for c in sub}
for m, label in METHODS.items():
    cs = []
    for c in sub:
        v = round(sub.at[m, c], 3)
        cs.append(cell(sub.at[m, c], sd.at[m, c], "bold" if v == order[c][0] else "under" if v == order[c][1] else None))
    lines.append(f"{label} & " + " & ".join(cs) + r" \\")
mlp = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/yield_eval_cells.csv")
mlp["panel"] = mlp.protocol.map({"bh_random": "bh_random", "bh_published_ood": "bh_published_ood",
                                 "suzuki_random": "suzuki_random", "ncs_cluster_ood": "ncs_cluster_ood",
                                 "uspto_patent_publication_duplicate_connected": "uspto_grouped"})
assert not mlp.panel.isna().any(), sorted(mlp.protocol.unique())
mlp["unit"] = mlp.split.where(mlp.panel != "ncs_cluster_ood", mlp.split.str.split("_").str[0])
mlp_mean = mlp.groupby(["panel", "method", "unit"]).r2.mean().groupby(["method", "panel"]).mean().unstack()
tau = pd.Series({p: stats.kendalltau(mean.loc[list(METHODS), p], mlp_mean.loc[list(METHODS), p]).statistic
                 for p in PANELS})
lines += [r"\midrule", r"Kendall \(\tau\) with MLP order & " + " & ".join(f"{t:.2f}" for t in tau) + r" & \\",
          r"\bottomrule", r"\end{tabular}"]
(D / "yield_rf.tex").write_text("\n".join(lines) + "\n")
print("RF mean R2\n", sub.round(3))

print("RF ranks\n", sub[list(PANELS)].rank(ascending=False))
ctx = pd.read_csv(D / "context.csv")
print(ctx[["panel", "learner", "contrast", "n_matched", "mean_delta_r2", "wins"]].round(3).to_string())
ctx_wide = units[units.representation.isin(["wl_r3_delta", "synrfp_optimal", "wl_r3_delta_union"])]
print("RF mean over 5 panels: D, D+S, D+U",
      mean.loc[["wl_r3_delta", "synrfp_optimal", "wl_r3_delta_union"], "mean5"].round(3).to_dict())

cr = pd.read_csv(D / "classifier_ranking.csv")
print(cr[cr.split == "all_40_holdouts"][["learner", "method", "spearman_mean", "top1_success_rate",
                                         "top4_success_rate"]].round(3).to_string())
cm = pd.read_csv(D / "classifier_metrics.csv")
print(cm[cm.split == "all_40_holdouts"][["method", "learner", "roc_auc", "balanced_accuracy",
                                         "roc_auc_split_mean"]].round(3).to_string())
print("wrote", D / "yield_rf.tex")
