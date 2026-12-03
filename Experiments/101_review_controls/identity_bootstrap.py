"""Complete Request 101 B using the archived learner and the nine E3 holdouts."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import yield_controls as controls

DRAWS = 10_000
SEED = 2026


def main():
    output = controls.OUT
    output.mkdir(parents=True, exist_ok=True)
    records, data = controls.build("bh")
    pairs = [controls.identity(row.group) for row in records]
    assert len(set(pairs)) == 15
    halides, arenes = (sorted(set(column)) for column in zip(*pairs, strict=True))
    data["S_identity"] = np.asarray([[h == x for x in halides] + [a == x for x in arenes]
                                     for h, a in pairs], dtype=np.uint8)
    holdouts = controls.make_plan(records)
    models = ("d_pooled", "identity")
    jobs = [(holdout, arm) for holdout in holdouts for arm in models]
    fits = Parallel(n_jobs=15)(delayed(controls.fit_cell)("bh", data, h.partition, "S", True, arm)
                               for h, arm in jobs)
    rows, tests, private = [], [], {}
    rng = np.random.default_rng(SEED)
    for index, holdout in enumerate(holdouts):
        first, second = holdout.matched.T
        target = data["y"][first] - data["y"][second]
        losses, gaps = [], []
        split = holdout.partition.name
        for arm, (_, test, prediction) in zip(models, fits[2*index:2*index+2], strict=True):
            at = np.searchsorted(test, holdout.matched)
            np.testing.assert_array_equal(test[at], holdout.matched)
            gaps.append(prediction[at[:, 0]] - prediction[at[:, 1]])
            losses.append(np.square(target - gaps[-1]))
            rows.append(dict(delta_class=holdout.delta_class, split=split, arm=arm,
                matched=len(target), gap_mse=losses[-1].mean(), gap_mse_zero=np.mean(target**2)))
            private[f"{split}__{arm}__rows"] = test
            private[f"{split}__{arm}__prediction"] = prediction
        diff = losses[1] - losses[0]
        draws = diff[rng.integers(0, len(target), (DRAWS, len(target)))].mean(axis=1)
        observed = float(diff.mean())
        lo, hi = np.quantile(draws, (.025, .975))
        p = (1 + np.count_nonzero(np.abs(draws-observed) >= abs(observed))) / (DRAWS+1)
        tests.append(dict(delta_class=holdout.delta_class, split=split, matched=len(target),
                          identity_minus_pooled_gap_mse=observed, ci_low=lo, ci_high=hi, p_value=p))
        private[f"{split}__matched"] = holdout.matched
        private[f"{split}__observed_gap"] = target
        private[f"{split}__draws"] = draws

    result = pd.DataFrame(rows)
    tests = pd.DataFrame(tests)
    permutation = np.argsort(tests.p_value.to_numpy(), kind="stable")
    adjusted = np.empty(len(tests), dtype=float)
    adjusted[permutation] = np.clip(np.maximum.accumulate(
        tests.p_value.to_numpy()[permutation] * np.arange(len(tests), 0, -1)), 0, 1)
    tests["p_holm"] = adjusted
    classes = result.groupby(["arm", "delta_class"], as_index=False)[["gap_mse", "gap_mse_zero"]].mean()
    classes = pd.concat([classes, classes.groupby("arm", as_index=False)[["gap_mse", "gap_mse_zero"]]
                        .mean().assign(delta_class="equal_class_mean")], ignore_index=True)
    classes["reduction_from_zero_pct"] = 100 * (1 - classes.gap_mse/classes.gap_mse_zero)
    result.to_csv(output/"identity_gaps.csv", index=False)
    tests.to_csv(output/"identity_bootstrap.csv", index=False)
    classes.to_csv(output/"identity_classes.csv", index=False)
    np.savez_compressed(output/"local_predictions.npz", **private)
    print(classes.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
