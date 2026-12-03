"""Two controls on the Buchwald-Hartwig and Suzuki-Miyaura matched yield screens (SI S5).

A. Unsigned-delta control. The pooled block sketches which tokens occur on either side, which includes the
   tokens that survive subtraction. d_unsigned gives the second 1,024-bit block, with the same hash and seed,
   only the unsigned keys of the signed delta. d_pooled minus d_unsigned is then the effect of the shared keys.
   Five grouped folds, recipe indicators supplied, reaction graphs of substrates and intended products.
B. Substituent-identity baseline for the nine joint precursor holdouts (Buchwald-Hartwig). Inputs are one-hot
   halide and arene identity plus the recipe indicators, with the same learner and holdouts as d_pooled.

Usage:
  python yield_controls.py SYNRFP_TREE DATA_DIR OUT
SYNRFP_TREE is a clean export holding Experiments/73_context_attribution and synrfp (see REQUEST.md).
DATA_DIR holds bh_classic.csv.gz and suzuki_native_reference.csv.gz.
Writes OUT/{unsigned_cells,unsigned_tests,identity_gaps}.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

TREE, DATA = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(TREE / "Experiments/73_context_attribution"))
import features  # noqa: E402
from run_ablation import fit_cell, partitions  # noqa: E402
from run_exact_delta_pairs import make_plan  # noqa: E402
from synrfp.sketchers.parity_fold import ParityFold  # noqa: E402

OUT = Path(sys.argv[3]).resolve()
ARMS = ("d2048", "d_rehash", "d_unsigned", "d_pooled")
JOBS, DRAWS = 20, 10_000


def build(name):
    filename = features.DATASETS[name][0]
    records = features.read_records(name, DATA / filename)
    data = features.feature_arrays(records)
    block = np.zeros((len(records), 2048), np.uint8)
    for i, r in enumerate(records):
        left, right = features.side_counts(r.substrates), features.side_counts(r.products)
        changed = [t for t in left.keys() | right.keys() if left[t] != right[t]]
        extra = ParityFold(bits=1024, seed=1).build(changed) if changed else np.zeros(1024, np.uint8)
        block[i] = np.concatenate((data["S_d1024"][i], extra))
    data["S_d_unsigned"] = block
    return records, data


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def unsigned_control():
    cells, tests = [], []
    for name in ("bh", "suzuki"):
        _, data = build(name)
        folds = [p for p in partitions(data["group"]) if p.kind == "grouped"]
        fitted = Parallel(n_jobs=JOBS)(delayed(fit_cell)(name, data, p, "S", True, a) for p in folds for a in ARMS)
        pred = {a: np.full(len(data["y"]), np.nan) for a in ARMS}
        for (p, a), (metrics, rows, values) in zip([(p, a) for p in folds for a in ARMS], fitted):
            pred[a][rows] = values
            cells.append(dict(dataset=name, fold=p.name, arm=a, r2=r2(data["y"][rows], values)))
        y, group = data["y"], data["group"]
        names = np.unique(group)
        index = [np.flatnonzero(group == g) for g in names]
        rng = np.random.default_rng(2026)
        draws = [np.concatenate([index[k] for k in rng.integers(0, len(names), len(names))]) for _ in range(DRAWS)]
        boot = {a: np.array([r2(y[d], pred[a][d]) for d in draws]) for a in ARMS}
        for left, right in (("d_pooled", "d_unsigned"), ("d_unsigned", "d_rehash"), ("d_unsigned", "d2048"),
                            ("d_pooled", "d_rehash"), ("d_pooled", "d2048")):
            low, high = np.quantile(boot[left] - boot[right], (.025, .975))
            tests.append(dict(dataset=name, left=left, right=right, r2_left=r2(y, pred[left]),
                              r2_right=r2(y, pred[right]), difference=r2(y, pred[left]) - r2(y, pred[right]),
                              ci_low=low, ci_high=high))
    pd.DataFrame(cells).to_csv(OUT / "unsigned_cells.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "unsigned_tests.csv", index=False)
    print(pd.DataFrame(tests).round(3).to_string(index=False))


def identity(aryl):
    halide = next(h for h in ("Cl", "Br", "I") if aryl.startswith(h) or f"({h})" in aryl or f"ccc({h})" in aryl)
    if aryl.startswith("CCc1"):
        arene = "4-ethylphenyl"
    elif aryl.startswith("COc1"):
        arene = "4-methoxyphenyl"
    elif aryl.startswith("FC(F)(F)"):
        arene = "4-trifluoromethylphenyl"
    else:
        arene = {"ccccn1": "2-pyridyl", "cccnc1": "3-pyridyl"}[aryl[-6:]]
    return halide, arene


def identity_baseline():
    records, data = build("bh")
    labels = [identity(r.group) for r in records]
    forms = {r.group: identity(r.group) for r in records}
    assert len(set(forms.values())) == 15, forms
    halides, arenes = sorted({h for h, _ in labels}), sorted({a for _, a in labels})
    data["S_identity"] = np.array([[h == x for x in halides] + [a == x for x in arenes] for h, a in labels], np.uint8)
    holdouts = make_plan(records)
    arms = ("identity", "d_pooled")
    fitted = Parallel(n_jobs=JOBS)(delayed(fit_cell)("bh", data, h.partition, "S", True, a) for h in holdouts for a in arms)
    rows = []
    for (h, a), (_, test, values) in zip([(h, a) for h in holdouts for a in arms], fitted):
        first, second = h.matched.T
        at = np.searchsorted(test, h.matched)
        observed = data["y"][first] - data["y"][second]
        predicted = values[at[:, 0]] - values[at[:, 1]]
        rows.append(dict(delta_class=h.delta_class, split=h.partition.name, arm=a, matched=len(first),
                         gap_mse=np.mean((observed - predicted) ** 2), gap_mse_zero=np.mean(observed ** 2)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "identity_gaps.csv", index=False)
    classes = t.groupby(["arm", "delta_class"])[["gap_mse", "gap_mse_zero"]].mean()
    print(classes.round(2).to_string())
    macro = classes.groupby("arm").mean()
    macro["reduction_pct"] = 100 * (1 - macro.gap_mse / macro.gap_mse_zero)
    print(macro.round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    unsigned_control()
    identity_baseline()
