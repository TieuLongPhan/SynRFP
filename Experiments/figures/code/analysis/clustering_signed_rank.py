"""SI S4.2: Wilcoxon signed-rank tests across the clustering benchmarks (mean AMI per benchmark, the three
ECReact levels averaged into one, ten blocks),
selected and default SynRFP configurations against each other fingerprint, Holm-corrected over five."""
from pathlib import Path

import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nonparametric import merge_ecreact  # noqa: E402
SRC = ROOT / "data/benchmark_refresh/source_data"
OTHERS = ["drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


known = pd.read_csv(SRC / "clustering.csv")
known = known[known.population.eq("all_rows")].pivot_table(index="dataset", columns="method", values="ami_mean")
blind = pd.read_csv(SRC / "class_count_blind.csv").pivot_table(index="dataset", columns="method", values="ami_mean")
rows = []
for name, t in (("known_count", known), ("count_withheld", blind)):
    t = merge_ecreact(t)
    for m in ("synrfp_default", "synrfp_optimal"):
        ps = [stats.wilcoxon(t[m] - t[o]).pvalue for o in OTHERS]
        for o, p, pa in zip(OTHERS, ps, holm(ps)):
            rows.append({"protocol": name, "synrfp": m, "other": o, "median_diff": float(np.median(t[m] - t[o])),
                         "p": p, "p_holm": pa})
out = pd.DataFrame(rows)
(ROOT / "data/method_comparison").mkdir(exist_ok=True)
out.to_csv(ROOT / "data/method_comparison/clustering_signed_rank.csv", index=False)
print(out.round(4).to_string())
