# Request 98: pooled context at the default design on the five yield panels

Written 2 December 2026 by the paper agent. The manuscript is in `~/Documents/TACsy/paper/synrfp_paper`;
do not edit it. Report the branch and commit. Results go to a new branch `exp/98-continuous-default`.

## Why

The paper may adopt one design (WL radius 2, parity, fingerprint seed 1, 2,048 bits) with the side
combination set by the target type, D for categorical targets and D+U for continuous ones. D+U at this
design is the selected barrier configuration, so barriers already have grouped and random-fold results.
On yield, D+U at this design was fitted only inside the factorial on four panels. Grouped USPTO has
never been run, and the factorial D scores differ from the benchmark default by up to 0.003 R2. This
choice was made after the benchmark and factorial scores were seen, so it is exploratory.

## Panels and splits

The five yield panels of the benchmark release (classic BH random, classic BH published holdouts,
Suzuki random, expanded BH 40 cluster holdouts, USPTO grouped), with exactly the saved splits,
fit-train and validation rows, input fields and preprocessing of the released results
(`Experiments/65_default_optimal`). USPTO uses the corrected literal-source input, preserving the
study 57 information boundary for the three invalid source records.

## Representations

| Arm | Input |
|---|---|
| `D` | WL r2, parity, seed 1, signed delta, 2,048 bits (the released default) |
| `DU` | same tokenizer, radius, sketch and seed, D+U as two 1,024-bit blocks |

## A. MLP

Benchmark yield MLP, unchanged seeds and settings. Fit `DU` on every split. For `D`, first replay:
refit on every split and compare with the released `synrfp_default` per split. Report the largest
absolute R2 difference per panel. Keep released baseline and selected-configuration scores unchanged.

## B. Random forest

The learner of request 93 part A (500 trees, max_features sqrt, min_samples_leaf 1, seed 42, no tuning)
on the same splits for `D` and `DU`.

## C. Distance strata and condition ranking

- For the 40 expanded BH cluster holdouts and the five USPTO folds, pooled MAE of `DU` in the same
  quintiles of maximum DRFP Tanimoto similarity to training that the release used, per split.
- On the 609 held-out pair instances of request 92, the same ranking metrics for `DU` with the MLP, and
  the success classifiers of request 93 part C for `DU` with both learners.

## Predictions (written before the USPTO D+U fingerprint was fitted)

- P1. Replayed `D` differs from the release by at most 0.003 mean R2 on every panel.
- P2. On grouped USPTO, MLP `DU` has higher mean R2 than `D`.
- P3. Over the five panels, mean MLP R2 of `DU` exceeds that of `DRFP` (0.571 in the release).
- P4. MLP `DU` has higher mean R2 than `D` on all five panels.

Report each as held or not held. Do not change them.

## Outputs (Experiments/98_continuous_default)

- `cells.csv`: panel, split, arm, learner, R2, MAE, RMSE, n_train, n_test, runtime.
- `replay.csv`: per split, released and replayed `D`.
- `summary.csv`: per panel, arm and learner, mean and SD, with released MLP values of all seven benchmark
  fingerprints joined on the same splits (the expanded BH panel also as ten iteration means), and request
  93 forest values where available.
- `distance.csv`, `ranking.csv`, `classifier_metrics.csv`.
- `note.md` with the verdicts and anything unusual. `COMPLETE.json` with commit, input, code and result
  hashes, package versions and runtime. No weights or full prediction dumps.

## Constraints

Same as requests 74 to 97: pinned commits and hashes, package versions. Do not change existing results.
Report negative results as they are.
