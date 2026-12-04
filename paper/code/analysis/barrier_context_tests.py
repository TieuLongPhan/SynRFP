"""SI S3.3.2 and S4.4: paired tests on the barrier datasets.

1. D+U against D at the default design (WL radius 2, parity, 2,048 bits) on identical splits. D scores come
   from the barrier cells released before D+U became the barrier default (commit 7615e4d~1) and are saved in
   data/barrier_context/. Wilcoxon signed-rank over the 25 random-CV splits, Holm-corrected over the nine
   datasets. The five grouped folds are too few for this test, so only the number of folds won is recorded.
2. Grouped against random-CV mean RMSE of each fingerprint, Wilcoxon signed-rank over the nine datasets,
   Holm-corrected over the six distinct fingerprints.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
import io
import subprocess

import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import holm  # noqa: E402

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data/barrier_eval_cells.csv"
OUT = ROOT / "data/barrier_context"
RANDOM = ("random_kfold", "cyclo_random_kfold", "gdb7_random_kfold")
GROUPED = ("reactant_direction_group_kfold", "cyclo_group_kfold", "gdb7_group_kfold")
FINGERPRINTS = ["synrfp_default", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]

saved = OUT / "delta_cells.csv"
if not saved.exists():
    old = pd.read_csv(io.BytesIO(subprocess.check_output(
        ["git", "-C", str(ROOT), "show", f"7615e4d~1:{SRC.relative_to(ROOT)}"])))
    old = old[old.method.eq("synrfp_default") & old.protocol.isin(RANDOM + GROUPED)]
    old.to_csv(saved, index=False)
delta = pd.read_csv(saved)
cells = pd.read_csv(SRC)

rows = []
for kind, protocols, n in (("random", RANDOM, 25), ("grouped", GROUPED, 5)):
    d = delta[delta.protocol.isin(protocols)]
    u = cells[cells.protocol.isin(protocols) & cells.method.eq("synrfp_default")]
    both = d.merge(u, on=["dataset", "protocol", "split"], suffixes=("_d", "_du"), validate="one_to_one")
    for dataset, g in both.groupby("dataset"):
        assert len(g) == n, (dataset, kind, len(g))
        rows.append(dict(dataset=dataset, split=kind, n_splits=n, rmse_d=g.rmse_d.mean(), rmse_du=g.rmse_du.mean(),
                         reduction_pct=100 * (1 - g.rmse_du.mean() / g.rmse_d.mean()),
                         du_wins=int((g.rmse_du < g.rmse_d).sum()),
                         p=stats.wilcoxon(g.rmse_du, g.rmse_d).pvalue if n == 25 else float("nan")))
context = pd.DataFrame(rows)
m = context.split.eq("random")
context.loc[m, "p_holm"] = holm(context.loc[m, "p"].to_numpy())
context.to_csv(OUT / "context_tests.csv", index=False)
print(context.round(4).to_string(index=False))

mean = {k: cells[cells.protocol.isin(p)].groupby(["method", "dataset"]).rmse.mean()
        for k, p in (("random", RANDOM), ("grouped", GROUPED))}
rows = []
for method in FINGERPRINTS:
    r, g = mean["random"][method], mean["grouped"][method]
    g = g.loc[r.index]
    assert len(r) == 9
    rows.append(dict(method=method, median_increase_pct=(100 * (g / r - 1)).median(),
                     datasets_higher=int((g > r).sum()), p=stats.wilcoxon(g, r).pvalue))
split = pd.DataFrame(rows)
split["p_holm"] = holm(split.p.to_numpy())
split.to_csv(OUT / "split_tests.csv", index=False)
print(split.round(4).to_string(index=False))
