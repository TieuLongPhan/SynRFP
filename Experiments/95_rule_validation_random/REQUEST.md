# Request 95: request 94 with random folds (post hoc arm)

## Why
Request 94 (exp/94-rule-validation, 9db5b2f9) tested the frozen mixed-label rule on seven endpoints with
5-fold GroupKFold on scaffolds. The rule called the direction on 2 of 7. The benchmark that produced the
rule used random folds, where reactions with identical signed counts appear on both sides of a split.
This arm asks whether the rule holds under the benchmark protocol on the same new data. It is post hoc
and will be reported as such. The predictions in Experiments/94_rule_validation/predict.py output stay as
frozen in request 94 (commit 753ef5b6); do not recompute or change them.

## What to run
Copy Experiments/94_rule_validation to Experiments/95_rule_validation_random and change only the outer
split. Everything else is identical to request 94: same inputs/*.parquet, same encodings (reuse the
request 94 fingerprints if they are still on disk, otherwise re-encode with encode.py unchanged), same
18 configurations, D and D+U, same MLP and PARAMS, same inner 10% validation split, same indicators.

- Outer split: 5-fold, shuffled, random_state=0, one repeat.
  - Classification: StratifiedKFold(n_splits=5, shuffle=True, random_state=0). If a class has fewer
    than five members, fall back to KFold(5, shuffle=True, random_state=0) for that endpoint and record
    the fallback in note.md.
  - Regression: KFold(5, shuffle=True, random_state=0).
- Drop the scaffold disjointness check in make_folds. Keep the check that every row is tested once.
- If time allows, repeats with random_state 1-4 as a secondary phase, as in request 94.

## Outputs (Experiments/95_rule_validation_random, branch exp/95-rule-validation-random)
- cells.csv, summary.csv and note.md in the same schema as request 94, with primary_hit and
  secondary_hit computed against the frozen request 94 predictions.
- In note.md, also give a two-sided Wilcoxon signed-rank p over the 18 configuration means per endpoint.
- COMPLETE.json with input, code and result hashes.
