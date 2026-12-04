"""Paired contrasts for E1. usage: python analyze.py ablation.csv OUT_DIR
Contrast = score(arm_a) - score(arm_b), matched on dataset, placement, one-hot, split.
Intervals: bootstrap over splits within each split family (random/group). Descriptive only."""
import sys, numpy as np, pandas as pd
from pathlib import Path
CONTRASTS = [("d_pooled", "d2048", "context vs same-width delta"),
             ("d_pooled", "d_rehash", "context vs independent delta rehash"),
             ("d2048", "d1024", "extra delta bits"),
             ("d_rehash", "d1024", "second delta block")]
df = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
df["family"] = df.split.str.extract(r"^([a-z]+)")
key = ["dataset", "place", "cond_multihot", "family", "split"]
wide = df.pivot_table(index=key, columns="arm", values="r2").reset_index()
rng = np.random.default_rng(2026); rows = []
for (a, b, label) in CONTRASTS:
    wide["diff"] = wide[a] - wide[b]
    for k, g in wide.groupby(["dataset", "place", "cond_multihot", "family"]):
        v = g["diff"].to_numpy()
        boot = [rng.choice(v, len(v)).mean() for _ in range(5000)]
        rows.append(dict(dataset=k[0], place=k[1], cond_multihot=k[2], family=k[3], contrast=f"{a}-{b}",
                         label=label, mean=v.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                         n_splits=len(v), n_positive=int((v > 0).sum())))
res = pd.DataFrame(rows); res.to_csv(out / "paired.csv", index=False)
df.groupby(["dataset", "place", "cond_multihot", "family", "arm"]).r2.agg(["mean", "std"]).to_csv(out / "arm_means.csv")
print(res[res.contrast == "d_pooled-d_rehash"].round(4).to_string(index=False))
