# Request 105: finish the yield analyses at the default design (D+U, radius 2)

Written 4 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/105-yield-default-completion`. This is parts B and C of request 98,
which were never run (exp/98 covers part A only).

## Why

The default `SynRFP` design on yield is D+U (WL radius 2, parity, fingerprint seed 1, 2,048 bits as two
1,024-bit blocks). The MLP yield tables use it (request 98 part A). Three yield results in the
supplement were produced while the default was the signed delta D and have no D+U arm:

| Supplement item | What it shows now | Source |
|---|---|---|
| Random-forest yield table | D at radius 2, and D+U only at radius 3 | request 93 A |
| MAE by quintile of similarity to training | D at radius 2 | request 92 B |
| Ranking conditions of 609 held-out substrate pairs, regression and success classifiers | D at radius 2 | requests 92 C and 93 C |

All results are reported in the paper as they come out, including where D+U is worse than D.

## Arm

`DU`: exactly the D+U arm of request 98 part A. Check that train, validation and test feature arrays have
the hashes of that run (rebuild with `98_continuous_default/prepare98.py` if the cache is gone, including
the corrected literal-source USPTO input). No other tokenizer, radius, sketch or tuning.

## A. Random forest

The learner and splits of request 93 part A (500 trees, `max_features="sqrt"`, `min_samples_leaf=1`,
seed 42, no tuning) for `DU` on all 69 split instances of the five yield panels.

Replay check: refit the request 93 `synrfp_default` arm (D, radius 2) on the first split of every panel
in the same environment. If any R2 differs from `93_yield_learner/.../cells.csv` by more than 0.003,
refit all seven request 93 benchmark representations on all splits in the new environment and report
both sets.

## B. Distance strata (request 92 part B)

On the 40 expanded Buchwald-Hartwig cluster holdouts and the five grouped USPTO folds:

1. `DU` MLP test predictions per reaction, with the request 98 learner, settings and seeds. Request 98 did
   not keep predictions, so refit. Report the per-split R2 difference from `98_continuous_default/cells.csv`.
2. Reuse the per-reaction maximum similarities and the pooled quintile cutoffs of request 92 in the common
   space (author DRFP for expanded Buchwald-Hartwig, benchmark DRFP for USPTO), so the bins hold the same
   rows as the released ones. Also report `DU` in its own space.
3. Per bin: the columns of `92_yield_ood_analysis/.../distance_bins.csv`. Confirm that bin edges and row
   counts equal the released ones.

## C. Condition ranking (requests 92 C and 93 C)

On the same 609 pair-by-holdout instances, with the same recipe definition, replicate averaging, success
threshold, tie order and baselines:

1. Regression ranking from the `DU` MLP predictions of part B.
2. Success classifiers with `DU`: the request 93 MLP classifier and random-forest classifier (500 trees,
   balanced class weights) on the 40 holdouts with the same fit-train and validation selectors.

Report the same metrics as the released `condition_ranking.csv`, `classifier_ranking.csv` and
`classifier_metrics.csv`. In addition write `ranking_by_iteration.csv`: for every method and learner,
released arms and `DU`, the pair-weighted first-condition success and mean within-pair Spearman of each of
the ten iterations, together with the training-set ranking baseline, so that the paper's iteration-level
tests can be repeated with `DU`.

## Outputs (Experiments/105_yield_default_completion/publication_metadata)

`rf_cells.csv` (panel, split, representation, learner, R2, MAE, RMSE, n_train, n_test, runtime),
`rf_replay.csv`, `mlp_replay.csv`, `distance_bins.csv`, `condition_ranking.csv`,
`classifier_ranking.csv`, `classifier_metrics.csv`, `ranking_by_iteration.csv`, `COMPLETE.json` with
commits, input, code and result hashes, package versions and runtime, and a short `note.md`. No weights or
per-reaction prediction dumps. A partial push after part A is welcome, marked partial in `STATUS.json`.

## Constraints

As in requests 92 to 103: pinned commits and hashes, do not change existing results, report negative
results as they are. Request 92 and 93 branches are kept as tags `archive/exp/92-yield-ood-analysis` and
`archive/exp/93-yield-learner`. Request 104 is unrelated and not a prerequisite.
