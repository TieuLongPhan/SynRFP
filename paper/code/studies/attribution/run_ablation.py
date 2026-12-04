"""Fixed-learner attribution ablation (E1).
usage: python run_ablation.py FEATDIR OUT.csv [--smoke] [--jobs N]
Writes one row per fit; split indices are saved next to OUT.csv as splits_<dataset>.npz."""
import os, sys, argparse
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
from features import ARMS, PLACES

VARIANTS = [(p, x) for p in PLACES for x in (0, 1)]  # placement, condition multi-hot appended


def splits(y, g, n_random=10, n_group=5):
    out = []
    for s in range(n_random):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=s)
        out.append((f"random{s}", tr, te))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_group).split(y, groups=g)):
        out.append((f"group{k}", tr, te))
    return out


def fit(name, p, x, arm, sp, tr, te, X, H, y):
    F = X.astype(np.float32)
    if x: F = np.hstack([F, H.astype(np.float32)])
    mu, sd = y[tr].mean(), y[tr].std()
    m = MLPRegressor(hidden_layer_sizes=(512,), solver="adam", learning_rate_init=1e-3, alpha=1e-4, batch_size=256,
                     max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                     tol=1e-4, random_state=42)
    m.fit(F[tr], (y[tr] - mu) / sd)
    pred = m.predict(F[te]) * sd + mu
    return dict(dataset=name, place=p, cond_multihot=x, arm=arm, split=sp,
                n_test=len(te), r2=r2_score(y[te], pred), rmse=mean_squared_error(y[te], pred) ** .5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("feat"); ap.add_argument("out")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    outp = Path(a.out); jobs = []
    for name in ("bh", "suzuki"):
        d = np.load(f"{a.feat}/{name}.npz")
        y, g, H = d["y"], d["group"], d["H"]
        sps = splits(y, g)
        np.savez_compressed(outp.parent / f"splits_{name}.npz",
                            **{f"{s}_{k}": v for s, tr, te in sps for k, v in (("train", tr), ("test", te))})
        if a.smoke: sps = sps[:1] + sps[10:11]
        for sp, tr, te in sps:
            for (p, x) in VARIANTS:
                for arm in ARMS:
                    if a.smoke and (p, x) not in [("R", 0), ("S", 1)]: continue
                    jobs.append((name, p, x, arm, sp, tr, te, d[f"{p}_{arm}"], H, y))
    print(len(jobs), "fits", flush=True)
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(fit)(*j) for j in jobs)
    pd.DataFrame(res).to_csv(outp, index=False)
