# Request 108: fingerprint width, the 1% rule inside training folds, EnzymeMap disagreements

Written 4 December 2026 by the paper agent. Do not edit the manuscript. Results go to a new branch
`exp/108-width-rule-enzymemap`. Report the branch and commit.

Three independent parts. Only Part A fits models. Order: B and C first (no fits), then A. Each part
can be published as soon as it is complete.

| Part | New fits | Replay fits | Input |
|---|---|---|---|
| A. Width | 120 | 60 | Request 73 (E1) features and splits |
| B. Rule inside training folds | 0 | 0 | Request 102 tables and released fold scores |
| C. EnzymeMap disagreements | 0 | 0 | Request 74 EnzymeMap test predictions |

## A. Does context help when every delta bit is kept?

### Why

In E1 context always displaces delta bits. `d_pooled` (1,024 D + 1,024 U) cannot tell a gain from
context apart from the loss of delta width.

### Design

Exactly E1 (`Experiments/73_context_attribution`, release `publication_metadata/e1-e2712ad3`):
both datasets (`bh`, `suzuki`), the five grouped folds only, all three placements (S, R, A), with and
without condition indicators, the same fit, validation and test rows, `FIT_OPTIONS`, `MAX_EPOCHS`,
`PATIENCE`, `TOLERANCE`, `MODEL_SEED` and target standardization. Radius-2 WL parity, same tokens.

Arms:

- `d2048`: replay of the E1 arm (60 fits);
- `d4096`: delta, parity, 4,096 bits, seed 1 (60 fits);
- `d2048_u2048`: `d2048` concatenated with union, parity, 2,048 bits, seed 1 (60 fits).

Do not refit `d1024`, `d_pooled` or `d_rehash`. Take them from the E1 release.

Checks before fitting: folding `d4096` by XOR of its halves equals `d2048`, and folding the union
2,048-bit block equals the E1 pooled 1,024-bit block, row for row.

Replay check: report the largest absolute difference in R2 and RMSE between the 60 replayed `d2048`
cells and the release. If any R2 differs by more than 0.01, still finish, and report both the
replayed and the released `d2048` contrasts.

### Contrasts, fixed now

1. `d2048_u2048` minus `d2048`: does context help when every original delta bit is kept?
2. `d2048_u2048` minus `d4096`: with 4,096 bits, is context better than more delta width?
3. `d4096` minus `d2048`: what does width alone add?

Primary: contrast 1 on grouped Buchwald-Hartwig, placement S, with condition indicators. All other
cells are secondary. As in E1, report pooled grouped out-of-fold R2 and RMSE, per-fold values, and
95% intervals from 10,000 bootstraps over precursor groups (`BOOTSTRAP_SEED`). Also report the same
three contrasts against the released `d_pooled`.

Report whatever the outcome. Do not add widths, seeds or random splits.

### Outputs

`results.csv`, `paired.csv`, `grouped_oof.csv` in the E1 column layout, `manifest.json`,
`COMPLETE.json`, row-level predictions, and a short `note.md` with wall time and the replay check.

## B. The 1% rule computed without held-out rows

### Why

The released rule computes its statistic from each whole external table, including rows later held
out.

### Design

Sources, tables, outer folds and fit scores: Request 102 part A, primary placement
(`Experiments/102_frozen_selection`, release `publication_metadata/frozen_results_v1/A/primary`).
For each of the 8 sources and each of its 25 outer folds, compute the same statistic as
`frozen_evaluation.py::encode` using only that fold's training rows (fit plus validation, never
test): `mixed_label_share` for classification and `resolved_within_d_variance_share` for regression.
Apply the unchanged threshold, `D+U` if the share is at least 0.01. Score the choice on the existing
held-out `d_score` and `du_score`. No refit. Repeat for the sources of the both-sides sensitivity.

Check: computed on all rows, the statistic must equal the released `frozen_statistics.csv`.

### Report

- per fold: source, repeat, fold, training rows, share, choice, and the released
  `nested_pick_du`, `d_score`, `du_score`;
- per source: range of the share, folds choosing `D+U` (rule and cross-validation), agreement with
  the better fingerprint per fold, and mean shortfall for the rule, cross-validation, always `D` and
  always `D+U`, with the shortfall definition of `outer_policy_cells.csv`;
- per source: whether the majority choice has the direction of the mean `du_minus_d`, the definition
  behind the published 5 of 8.

## C. EnzymeMap disagreements without the large scaffold group

### Why

One scaffold group holds 8,060 of the 9,631 test reactions. The counts of reactions assigned by only
one fingerprint are unweighted and were not broken down by group.

### Design

Saved test predictions of Request 74 EnzymeMap (`publication_metadata/enzymemap_v1` and its runtime),
target EC level 2, arms `d2048` (D) and `d_pooled` (D+U), seeds 17, 29 and 43, and the "correct in at
least two of three seeds" definition of `Experiments/77_case_audit/external_audit.py`, which reads
`blind_predictions.npz` under `enzymemap-replication-v1/fits`. No fit. If the row-level predictions no
longer exist, stop this part and report it. Do not refit.

Check: on all test rows the counts must reproduce 546 reactions correct only with `D+U` (436
transferases) and 236 correct only with `D` (98 isomerases, 79 of them EC 5.1.3).

### Report

- the same counts by EC main class, separately inside and outside the 8,060-reaction group, with
  the number of scaffold groups that contribute outside it;
- group-weighted shares of each EC main class among the two disagreement sets;
- for the EC 5.1.3 reactions correct only with `D`: how many have an all-zero signed count vector,
  and how many an all-zero 2,048-bit `D` fingerprint; the predicted subclass under `D` and under
  `D+U` per seed; the training class frequencies among rows with an all-zero `D` fingerprint;
- the per-reaction table with identifier, group identifier, true and predicted subclass per arm and
  seed.
