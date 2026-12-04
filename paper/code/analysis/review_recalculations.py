"""Two recalculations from released summary tables (no model fits).

1. Share of between-configuration score variance per factor, with and without the context-only mode U, over
   the factorial configuration means of SynRFP commit 37cc5e64. Native single splits are excluded, as in the
   main figure.
2. Barrier association between resolved within-group variance and RMSE change, raw and degrees-of-freedom
   adjusted, with and without the two datasets sharing the identity substitutions (SN2 and E2/SN2).

  python code/analysis/review_recalculations.py /path/to/SynRFP
Writes data/review_recalculations/{variance_share.csv,barrier_association.csv,values.tex}.
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import permutation_test, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/review_recalculations"
RELEASE = "Experiments/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/configuration_summary.csv"
FACTORS = ["tokenizer", "radius", "sketch", "mode"]


def shares(t):
    rows = []
    for key, g in t.groupby(["task", "dataset", "protocol"]):
        total = ((g["mean"] - g["mean"].mean()) ** 2).sum()
        row = dict(zip(("task", "dataset", "protocol"), key))
        for f in FACTORS:
            level = g.groupby(f)["mean"].agg(["size", "mean"])
            row[f] = (level["size"] * (level["mean"] - g["mean"].mean()) ** 2).sum() / total
        row["interactions"] = 1 - sum(row[f] for f in FACTORS)
        rows.append(row)
    return pd.DataFrame(rows).groupby("task")[FACTORS + ["interactions"]].mean()


def main():
    repo = sys.argv[1]
    raw = subprocess.check_output(["git", "-C", repo, "show", f"37cc5e64:{RELEASE}"])
    t = pd.read_csv(io.BytesIO(raw))
    t = t[t.protocol != "native"].copy()
    parts = t.config.str.extract(r"synrfp-(?P<tokenizer>\w+?)-(?P<radius>r\d)-b2048-(?P<sketch>\w+?)-(?P<mode>\w+)$")
    assert parts.notna().all().all()
    t[FACTORS] = parts[FACTORS]
    assert set(t["mode"]) == {"delta", "union", "delta_union", "roles"} or print(sorted(set(t["mode"])))
    OUT.mkdir(parents=True, exist_ok=True)
    full, kept = shares(t), shares(t[t["mode"] != "union"])
    released = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/construction_variance.csv").set_index("task")
    assert np.allclose(full.loc[released.index, released.columns], released, atol=1e-6), full
    pd.concat({"four_modes": full, "without_U": kept}, names=["modes"]).to_csv(OUT / "variance_share.csv")
    print(full.round(3), kept.round(3), sep="\n")

    d = pd.read_csv(ROOT / "data/clustering_barrier/barrier_groups.csv")
    rows = []
    for scope, g in (("all", d), ("without_sn2_e2sn2", d[~d.dataset.isin(["sn2", "e2sn2"])])):
        y = g.published_mean_rmse_reduction_pct.to_numpy()
        for measure, column in (("raw", "within_variance_reduction_fraction_of_dataset"),
                                ("adjusted", "pooled_variance_reduction_fraction_of_dataset")):
            x = g[column].to_numpy()
            p = permutation_test((x,), lambda s: spearmanr(s, y).statistic, permutation_type="pairings",
                                 n_resamples=np.inf).pvalue
            rows.append(dict(scope=scope, measure=measure, datasets=len(g), rho=spearmanr(x, y).statistic, p=p))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "barrier_association.csv", index=False)
    print(a.round(4))
    mode_wins = int((kept[FACTORS + ["interactions"]].idxmax(axis=1) == "mode").sum())
    values = {"NoUModeWins": mode_wins,
              "NoUModeLow": f"{100 * kept['mode'].min():.0f}", "NoUModeHigh": f"{100 * kept['mode'].max():.0f}"}
    (OUT / "values.tex").write_text("".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
    print(values)


if __name__ == "__main__":
    main()
