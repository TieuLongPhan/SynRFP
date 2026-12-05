# Request 107: paired tests of the MCC difference on the expert feasibility test

Written 4 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/107-feasibility-mcc-tests`. No model is fitted or refitted.

## Why

The supplement figure on feasibility, reagents and conditions now shows MCC on the 751 expert
reactions. The test shown beside it is exact McNemar from Request 93 Part D, which compares accuracy
on the same thresholded predictions, not MCC. This request tests the MCC difference directly. The MCC
tests replace McNemar in that panel whatever the outcome.

## Inputs

Exactly those of Request 93 Part D (`Experiments/93_yield_learner/paired93.py`, `feasibility()`):
the 35 sealed models (seven fingerprints, training seeds 0 to 4), their `probabilities.npz` expert
probabilities, their own calibration cutoffs (`probability >= cutoff`) and the expert labels. Reuse its
hash, row-order and selection checks.

Replay check: for each of the 35 models, the confusion counts must equal the released `tn, fp, fn, tp`
and the recomputed MCC must equal the released `mcc` in
`65_default_optimal/publication_metadata/default_optimal_v1/feasibility/cells.csv` to 1e-12. Stop and
report if any does not.

## Test

For each seed and each of the ten comparisons (`synrfp_default` and `synrfp_optimal` against `drfp`,
`crxnfp`, `rdkit_diff`, `rdkit_struct`, `rxnfp_mlm`), 50 tests in all:

- observed delta = MCC(SynRFP) minus MCC(other) on the 751 reactions;
- paired bootstrap over reactions, B = 100,000, `numpy.random.default_rng(0)`, multinomial
  reaction-count weights, the same weights for all 35 models. Compute each draw's MCC from its
  weighted confusion counts, with MCC = 0 if a denominator is 0 (report how often);
- 95% percentile interval of the delta;
- two-sided p = (1 + #{|delta* - delta| >= |delta|}) / (1 + B), as in Part D;
- Holm correction over the 50 tests.

B is larger than the 2,000 of Part D so that the smallest attainable adjusted p (about 0.0005) is well
below 0.05.

Also report, without a further correction, the exact McNemar p already released for the same pairs, so
the two verdicts can be compared.

## Outputs

In `Experiments/107_feasibility_mcc_tests/publication_metadata/feasibility_mcc_v1/`:

- `paired_mcc_tests.csv` with columns `task, split, seed, n_test, fingerprint, baseline, test`
  (`bootstrap_mcc`), `score_fingerprint, score_baseline, observed_delta, bootstrap_mean_delta,
  ci_lower, ci_upper, p_value, p_holm, holm_family_size, bootstrap_draws, threshold_fingerprint,
  threshold_baseline`;
- `COMPLETE.json` with the request commit, runner and output hashes, input hashes, bootstrap settings,
  package versions and the replay result;
- a short `note.md`: for each of the ten comparisons the number of seeds significantly better, not
  different and significantly worse, and every seed where the verdict differs from McNemar.

Commit the runner with the outputs. Do not publish reaction-level predictions.

## Amendment 1 (4 December 2026, before any bootstrap draw or test)

The first run stopped at the replay check (`exp/107-feasibility-mcc-tests`, 6cd96558). All 35 MCC
values matched, but in the Study 65 `feasibility/cells.csv` the five `synrfp_optimal` rows carry the
`tn, fp, fn, tp` and `threshold` of the corresponding `synrfp_default` rows. Their `mcc` values agree
with the selected models. This amendment changes only the replay check. The inputs, test, draws,
correction, outputs and the rule that these tests replace McNemar in the figure stay as written above.

Replay check, replacing the one above:

- all 35 models: the recomputed MCC equals the released `mcc` to 1e-12;
- all 35 models: the confusion counts and cutoff recomputed from the sealed `probabilities.npz` equal
  those in the model's own sealed result and calibration receipt;
- the 30 rows other than `synrfp_optimal`: they also equal the released `tn, fp, fn, tp` and
  `threshold`;
- the five `synrfp_optimal` rows: confirm that the released counts and threshold equal the default
  rows of the same seed, and that the sealed values equal those in `replay_audit.csv` of 6cd96558.
  Stop and report on any other difference.

Do not edit the frozen Study 65 export. Record the five faulty rows and their sealed values as an
erratum in the Request 107 outputs. If any other released file or script reads the confusion counts or
thresholds of these five rows, list it in `note.md`.

Publish the results as a further commit on `exp/107-feasibility-mcc-tests`.
