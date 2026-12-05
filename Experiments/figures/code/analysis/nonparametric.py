import numpy as np
from scipy import stats


def holm(ps):
    ps = np.asarray(ps, float)
    order, m = np.argsort(ps), len(ps)
    adj, running = np.empty(m), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * ps[idx])
        adj[idx] = min(1.0, running)
    return adj


def conover_friedman(Y):
    Y = np.asarray(Y, float)
    b, k = Y.shape
    R = np.apply_along_axis(stats.rankdata, 1, Y)
    Rj = R.sum(0)
    se = np.sqrt(2 * (b * (R ** 2).sum() - (Rj ** 2).sum()) / ((b - 1) * (k - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        P = 2 * stats.t.sf(np.abs(Rj[:, None] - Rj[None, :]) / se, (b - 1) * (k - 1))
    np.fill_diagonal(P, 1.0)
    return P


def distinct_columns(Y):
    kept, index = [], []
    values = Y.to_numpy()
    for j in range(values.shape[1]):
        same = [k for k, i in enumerate(kept) if np.array_equal(values[:, i], values[:, j])]
        if same:
            index.append(same[0])
        else:
            index.append(len(kept))
            kept.append(j)
    return values[:, kept], index


def merge_ecreact(table):
    import pandas as pd
    ec = table.index.str.startswith("ecreact")
    assert ec.sum() == 3, list(table.index)
    return pd.concat([table[~ec], table[ec].mean().to_frame("ecreact").T])
