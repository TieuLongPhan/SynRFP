# Request 94: out-of-sample test of the mixed-label rule

Written 30 November 2026 by the paper agent. The manuscript is in `~/Documents/TACsy/paper/synrfp_paper`;
do not edit it. Report the branch and commit. Results go to a new branch `exp/94-rule-validation`.

## Why

The paper's central claim is that whether pooled context (D+U) beats the signed delta (D) can be read before
training, from reactions that share their exact signed counts but not their label (SI S3.4). In the benchmark
this holds on 14 classification endpoints and 9 barrier datasets, but those are the data the rule was found
on. This request tests it on seven endpoints that appear nowhere in the benchmark, with predictions fixed
before any model is fitted.

## Predictions are already fixed. Do not change them.

`inputs/predictions.json` was committed in the paper repository (commit 4b1d414, 30 Nov 2026 19:52 +0100)
before any fingerprint was encoded or any model fitted. Primary rule: classification, mixed-label share >= 1%
predicts that D+U beats D; regression, resolved variance share >= 1% predicts that D+U lowers RMSE.
Secondary rule (classification): majority-label ceiling gain >= 0.1 percentage points.

| Endpoint | Task | Rows | Statistic | Primary | Secondary |
|---|---|---|---|---|---|
| synepd_reaction_name | classification, 24 classes | 1,027 | mixed 0.0% | no gain | no gain |
| ehreact_activity | classification, binary | 1,943 | mixed 32.0%, ceiling +0.72 pp | gain | gain |
| ehreact_system | classification, 9 classes | 1,943 | mixed 0.0% | no gain | no gain |
| hitea_reaction_class | classification, 8 classes | 290 | mixed 1.4%, ceiling 0.0 pp | gain | no gain |
| rad6re_enthalpy | regression | 10,000 | resolved 0.002% | no gain | |
| hitea_yield | regression, recipe indicators | 10,000 | resolved 0.03% | no gain | |
| phosphatase_conversion | regression, enzyme one-hot | 10,000 | resolved 17.7% | gain | |

## Inputs

`inputs/<endpoint>.parquet` (columns `rxn`, `y`, `group`, and `ind_*` indicator columns for hitea_yield and
phosphatase_conversion), built by `prepare.py` from the SynRXN 1.5.0 release (seed 0 subsample to 10,000
rows). Use these tables as they are. `predict.py` reproduces the statistics above (optional check).

## A. Encode

`encode.py` uses `Experiments/20_focused_factorial/encode_factorial.py` unchanged and keeps the 18 matched
D (`-delta`) and D+U (`-delta_union`) variants: tokenizers wl, morgan, path; radii 2, 3; sketches parity,
minhash, cw; 2,048 bits, seed 1. Adjust the absolute paths at the top of the scripts to the workstation.
Rows that fail to parse keep zero vectors and are not removed (as in the benchmark).

## B. Fit

For every endpoint, configuration (18), mode (D, D+U) and fold:
- Folds: 5-fold `GroupKFold` on the `group` column (Murcko scaffold of the largest product), one repeat;
  if time allows, five repeats with shuffled group order (seeds 0-4), as in the benchmark.
- Model: the benchmark classification MLP (one hidden layer of 512 ReLU units, Adam, learning rate 1e-3,
  weight decay 1e-4, batch 256, up to 200 epochs, 10% of the training fold held out for early stopping on
  validation loss). Regression uses the same network on standardized targets with MSE loss, as for barriers.
- Inputs: the 2,048 fingerprint bits, plus the `ind_*` columns appended unchanged for hitea_yield and
  phosphatase_conversion (identical in both modes).
- Scores: classification MCC (multiclass), also balanced accuracy; regression RMSE and R2 in target units.
  Labels absent from a training fold count as errors.

## Output (on `exp/94-rule-validation`)

- `cells.csv`: endpoint, configuration, mode, repeat, fold, n_train, n_test, score columns.
- `summary.csv`: per endpoint, mean over folds of D and D+U for each configuration, the paired difference
  (D+U minus D; for regression the RMSE reduction in percent of D), the mean over the 18 configurations, the
  number of configurations favoring D+U, and the primary and secondary predictions from `predictions.json`
  with a column saying whether each held (observed mean difference > 0 counts as gain).
- `note.md` with the hit counts of both rules and anything unusual. `COMPLETE.json` with commit, input
  hashes and runtime.
