"""SI S5: paired tests of adding context to the signed delta.

S5.2  Pooled context against two delta sketches on the ten random splits of the classic Buchwald-Hartwig
      and Suzuki-Miyaura screens, Wilcoxon signed-rank, Holm over the 12 contrasts (2 screens x 3
      placements x 2 indicator settings). Five grouped folds cannot reach 0.05 and are not tested here.
S5.3  Reduction in squared yield-gap error against the zero-gap delta control within each joint holdout,
      paired bootstrap over matched recipes (10,000 draws, seed 0), Holm over the nine holdouts.
S5.1  Shared and pooled context added to the delta of the yield configuration with a random forest on the
      five panels, Wilcoxon over splits, Holm over the ten contrasts. D+U against D+S on the same
      splits, Holm over the five panels.

Writes data/context_attribution/random_split_tests.csv, data/context_attribution/e3/gap_tests.csv and
data/yield_learner/context_tests.csv and context_pair_tests.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
from nonparametric import holm  # noqa: E402

ROOT = HERE.parents[1]
DATA = ROOT / "data"


def save(rows, path):
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_value.to_numpy())
    t.to_csv(path, index=False)
    print(t.round(5).to_string(index=False))


p = pd.read_csv(DATA / "context_attribution/source_data/paired.csv")
p = p[(p.right == "d_rehash") & (p.split_type == "random")]
save([{"dataset": k[0], "placement": k[1], "indicators": k[2], "n_splits": len(g), "mean_delta_r2": g.delta_r2.mean(),
       "wins": int((g.delta_r2 > 0).sum()), "p_value": wilcoxon(g.delta_r2).pvalue}
      for k, g in p.groupby(["dataset", "placement", "conditions"])],
     DATA / "context_attribution/random_split_tests.csv")

q = pd.read_csv(DATA / "chemistry_cases/case_d.csv")
rng = np.random.default_rng(0)
rows = []
for holdout, g in q.groupby("holdout"):
    pairs = g.groupby("recipe_id")
    assert (pairs.size() == 2).all()
    first, second = pairs.nth(0).set_index("recipe_id"), pairs.nth(1).set_index("recipe_id")
    second = second.loc[first.index]
    gap = (first.measured_yield - second.measured_yield).to_numpy()
    pred = (first.pred_pooled_arm - second.pred_pooled_arm).to_numpy()
    red = gap ** 2 - (gap - pred) ** 2
    means = rng.choice(red, (10000, len(red))).mean(axis=1)
    pv = (1 + (np.abs(means - red.mean()) >= abs(red.mean())).sum()) / 10001
    rows.append({"holdout": holdout, "n_recipes": len(red), "mean_reduction": red.mean(), "p_value": pv})
save(rows, DATA / "context_attribution/e3/gap_tests.csv")

c = pd.read_csv(DATA / "yield_learner/cells.csv").pivot_table(index=["panel", "split"], columns="representation",
                                                              values="r2")
rows = []
for panel, g in c.groupby(level=0):
    for channel, col in (("S", "synrfp_optimal"), ("U", "wl_r3_delta_union")):
        d = g[col] - g.wl_r3_delta
        rows.append({"panel": panel, "channel": channel, "n_splits": len(d), "mean_delta_r2": d.mean(),
                     "wins": int((d > 0).sum()), "p_value": wilcoxon(d).pvalue})
save(rows, DATA / "yield_learner/context_tests.csv")

rows = []
for panel, g in c.groupby(level=0):
    d = g.wl_r3_delta_union - g.synrfp_optimal
    rows.append({"panel": panel, "contrast": "D+U minus D+S", "n_splits": len(d), "mean_delta_r2": d.mean(),
                 "wins": int((d > 0).sum()), "p_value": wilcoxon(d).pvalue})
save(rows, DATA / "yield_learner/context_pair_tests.csv")
