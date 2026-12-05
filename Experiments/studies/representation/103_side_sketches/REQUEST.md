# Request 103: separate reactant and product sketches at the default design

Written 3 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/103-side-sketches`. Run after request 102 A and request 101 G_expanded.
All rules below are fixed now.

## Why

On the 40 expanded Buchwald-Hartwig holdouts, separate reactant and product sketches beat D+U
(request 102 B, f1888fa1: mean R2 0.393 against 0.370). Before this run, that panel and the two matched
screens are the only places where this input has been compared. The question is whether keeping the two
sides separately does as well as, or better than, the default side combination on the benchmark.

## Arm

`sides`: WL radius 2, parity, fingerprint seed 1, one 1,024-bit sketch of the reactant tokens followed by
one 1,024-bit sketch of the product tokens. Token support per side, as in the concatenated comparator of
requests 101 and 102 (`Experiments/101_review_controls/yield_comparators.py`, 5fc14b64). No other change
and no tuning.

## Tasks, splits and learners

Exactly the saved splits, fit and validation rows, input fields, preprocessing and learner settings of the
released benchmark for the default design.

| Family | Datasets and splits | Learner | Default arm |
|---|---|---|---|
| Classification | 14 benchmarks, 25 scaffold-grouped splits | MLP (primary), 5-NN (secondary) | D |
| Barriers, grouped | 9 datasets, reactant-grouped folds | benchmark MLP | D+U |
| Barriers, random | 9 datasets, 25 random-CV splits | benchmark MLP | D+U |
| Yield | classic BH random, classic BH published holdouts, Suzuki random, USPTO grouped, expanded BH cluster holdouts | benchmark MLP | D+U (request 98) |

Clustering, feasibility, reagents and conditions are not part of this request.

## Comparator scores

Use released per-split scores of D and D+U at this design wherever they exist on the same saved splits.
First replay them in the current environment on one repeat (or the first five splits) of every dataset.
If a replayed mean differs from the release by more than 0.003 MCC, 0.003 R2 or 0.5% RMSE, refit that arm
on all splits of that dataset in the same environment as `sides` and use the refit. Where no released score
exists, fit it. Report which was used per dataset in `replay.csv`.

## Reading rules

For each dataset report mean `sides`, D and D+U, and the paired difference `sides` minus the default arm.
Express barrier differences as percent RMSE reduction relative to the default arm, positive favoring
`sides`.

* Tests: Wilcoxon signed-rank over splits, Holm-corrected within each family. Grouped barriers, the
  published holdouts and USPTO have at most five blocks, so report their differences without claiming
  significance. Expanded BH uses ten iteration means.
* Family summary: the mean difference over datasets, the number of datasets favoring each side, and the
  number significant each way.
* Family verdict, applied in this order:
  1. `equivalent in practice` if the absolute mean difference is below 0.005 MCC, 1% RMSE or 0.005 R2;
  2. `default supported` if the mean favors the default and more than half of the datasets do;
  3. `sides preferred` if the mean favors `sides` and more than half of the datasets do;
  4. `mixed` otherwise.
* The expanded BH panel was already seen in request 102 B. Report it, but compute the yield verdict from
  the other four panels only.
* Secondary, no verdict: `sides` minus D+U for classification, and `sides` minus D for barriers and yield.

## Outputs (Experiments/103_side_sketches/publication_metadata)

`cells.csv` (family, dataset, split, arm, learner, metrics, n_train, n_test, runtime), `replay.csv`,
`datasets.csv`, `families.csv` with the verdicts, `COMPLETE.json` with commits, versions and hashes, and a
short `note.md`. No weights, features or prediction arrays. A partial push after the classification family
is welcome, marked partial in `STATUS.json`.

## Amendment 1, 4 December 2026: smaller run

Written by the paper agent while only comparator replay fits were running (8 of 280 complete at 00:01 on
4 December, Vietnam time) and before any `sides` result had been reported. The primary question, datasets,
splits, learner, margins and family verdicts are unchanged.

1. Drop the 5-NN classification family. No 5-NN fits are needed for `sides`.
2. Classification replays only D with the MLP, which is the default arm and the only one in the verdict.
   Use the released D+U scores for the secondary `sides` minus D+U comparison and mark them
   `released, not replayed` in `replay.csv`. If D is refitted on a dataset, do not refit D+U for it.
3. Barriers and yield keep both D and D+U as written above.
4. Order after classification: yield, then grouped barriers, then random-fold barriers. Push each family
   when it is complete, marked partial in `STATUS.json`.
5. Replay fits already completed for 5-NN or D+U may be kept and reported, but they change no rule.

If any `sides` result had been computed before this amendment was read, say so in `note.md`.
