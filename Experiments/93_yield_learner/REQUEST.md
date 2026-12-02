# Request 93: yield with a second learner (random forest, optional XGBoost)

**Status 30 November 2026: parts A, B and C are done (exp/93-yield-learner, 3e81301c) and integrated
in the paper. Only part D below is still open. Run part D alone, from the saved benchmark-release
predictions on the workstation (no refits), and add its outputs to the existing branch
`exp/93-yield-learner` as a new commit. Do not rerun A to C.**

Written 27 November 2026 by the paper agent. The manuscript is in
`~/Documents/TACsy/paper/synrfp_paper`; do not edit it. Report the branch and commit.

## Why

Every yield result in the paper uses one learner, the 512-unit MLP. Two claims depend on it:
1. SI S7.3: the yield configuration (WL radius 3, parity, D+S) ranks first among the seven
   fingerprints on the five yield panels.
2. SI S4: adding context to the signed delta raises yield R2 (D against D+S and D+U).
Neves et al. 2026 (Nat. Comput. Sci.) found that the representation mattered more than the model on
out-of-distribution Buchwald-Hartwig prediction, comparing RF, XGBoost, LR and MLP. We want to know
whether our ranking and our context effect survive a change of learner.

## Panels and splits

The five yield panels of the benchmark release (classic BH random, classic BH published holdouts,
Suzuki random, expanded BH 40 cluster holdouts, USPTO grouped), with exactly the saved splits and
fit-train rows used for the released MLP results. Same input fields and preprocessing.

## Representations

1. The seven benchmark fingerprints: SynRFP standard, SynRFP yield configuration, DRFP, cRXNFP,
   RDKit difference, RDKit structural, RXNFP-MLM (cached vectors, no re-encoding).
2. SynRFP context variants at the yield settings (WL radius 3, parity, 2,048 bits, seed 1): D only,
   D+S and D+U. D+S is the yield configuration above; reuse it.

## Learners

1. Random forest regressor (scikit-learn): 500 trees, max_features = sqrt, min_samples_leaf = 1,
   n_jobs as available, seed 42. No tuning on test data. If you tune at all, use only the fit-train
   rows (e.g. an inner split) and report the grid.
2. Optional: XGBoost regressor with default settings plus early stopping on an inner validation split
   of the fit-train rows. Skip and say so if it is not installed or too slow on USPTO.

## C. Ranking conditions with a success classifier (Neves et al. route)

Request 92 ranked the conditions of held-out substrate pairs by predicted yield and found no gain over
the training mean. Neves et al. instead trained classifiers of reaction success. Test that route on the
same data.

- Panel: the 40 released cluster holdouts of the expanded BH set (`ncs_bh`), same fit-train rows.
- Label: the released binary success label (`labels`, yield above 10%), exactly as released.
- Representations: SynRFP default, SynRFP yield configuration, DRFP, RDKit structural.
- Learners: the MLP of the yield protocol with a sigmoid output and binary cross-entropy, and the random
  forest classifier of part A (500 trees, class_weight balanced). No tuning on test rows.
- Scoring: the 609 held-out pair instances of request 92 (at least eight test recipes, pair absent from
  train and validation). Rank each pair's recipes by predicted success probability and report, per
  method and learner, top-1 and top-4 success rates, mean Spearman between predicted probability and
  observed yield, and ROC AUC and balanced accuracy over all held-out rows. Use the same tie rule,
  replicate averaging and training-mean and global-mean baselines as request 92, and add the training
  success rate per recipe as a classifier baseline.

Output on the same branch: `classifier_ranking.csv`, `classifier_metrics.csv`, and a section in
`note.md`.

## D. Paired tests on single test sets (feasibility, reagents, conditions)

These tasks have five seeds or folds, too few for a signed-rank test across units (the smallest
two-sided p with n = 5 is 0.0625). Test on the reactions instead, with the saved predictions of the
benchmark release (no refits).

- Feasibility, fixed 751-reaction expert test: for SynRFP default and selected against each other
  fingerprint, per training seed, DeLong test for paired AUROC and McNemar test on the thresholded
  decisions; then combine the five seeds (report per seed and the median p).
- Reagents and conditions, native test sets: paired bootstrap over test reactions (2,000 resamples,
  seed 0) of the micro-F1 difference between each SynRFP configuration and each other fingerprint,
  per seed or fold; report the mean difference and the 95% percentile interval.
- Holm correction over the comparisons within each task.

Output on the same branch: `paired_tests_single_test.csv` and a section in `note.md`.

## Output

On a new branch `exp/93-yield-learner`:
- `cells.csv`: panel, split, representation, learner, R2, MAE, RMSE, n_test, runtime.
- `summary.csv`: mean and SD per panel, representation and learner, with the released MLP values
  joined for comparison (same splits).
- `ranking.csv`: per panel and learner, the rank of each fingerprint and the Kendall correlation with
  the MLP ranking.
- `context.csv`: per panel and learner, paired differences D+S minus D and D+U minus D over splits
  (mean, SD, wins).
- `note.md`: what ran, skips, runtime, hardware, package versions.

## Constraints

Same as requests 74 to 92: pinned commits and hashes, package versions, no weights or full prediction
dumps. Do not change existing results. Report negative results as they are.
