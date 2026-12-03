# Request 101: controls raised in review of the context claims

Written 3 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/101-review-controls`. All rules below are fixed now. A preview of parts A to C
was run on the paper machine, in a different environment, while these scripts were being written. Those
outputs are not part of the record and are not given here. Do not change a rule after seeing results.

## A. Unsigned-delta control on the matched yield screens

The pooled block sketches which tokens occur on either side, and that set includes the tokens surviving
subtraction. The control gives the second 1,024-bit block, with the same hash and seed, only the unsigned keys
of the signed delta.

    python yield_controls.py <export> <data dir> <out>

`<export>` is a clean export of `Experiments/73_context_attribution` and `synrfp` at the E3 runner revision
(branch `exp/exact-delta-e3`). Use the E1 package environment. `<data dir>` holds the pinned
`bh_classic.csv.gz` and `suzuki_native_reference.csv.gz`.

* Primary comparison: d_pooled minus d_unsigned, grouped out-of-fold R2 on Buchwald-Hartwig, with a paired
  95% bootstrap over the 15 precursor groups (10,000 draws). Suzuki-Miyaura is secondary.
* Check: d_pooled, d2048 and d_rehash must reproduce the released E1 grouped values for placement S with
  recipe indicators. Report any difference.

## B. Substituent-identity baseline for the matched yield gaps

Same script. One-hot halide and arene identity plus recipe indicators, same learner and nine joint holdouts
as E3.

* Primary quantity: equal-class mean squared gap error of d_pooled and of the identity baseline, and each
  relative to the zero-gap control. Report all three classes and all nine holdouts.
* Add paired bootstraps over matched recipes per holdout (10,000 draws), Holm-corrected over the nine, for
  d_pooled against identity. Save row predictions for this on the workstation.
* Check: d_pooled must reproduce E3.

## C. Numeric yield on substrates absent from training

    PYTHONPATH=<export of 89f3fb0b> python unseen_yield.py <BH_HTE_Curated_Dataset_v20260219.csv> Yield <out>

Primary comparison: R2 on unseen-substrate rows, D+U against D, Wilcoxon signed-rank over the ten
iterations. RMSE and all test rows are secondary.

## D. Splitting the paired-target gains into two terms (no new fits)

From the stored group-level losses of the QuantumPioneer and EnzymeMap releases, with the same groups and
bootstrap draws, report for each target with paired 95% intervals:

1. the benefit of adding context to the narrow delta, L(d1024) minus L(D+U);
2. the cost of narrowing the delta, L(d1024) minus L(d2048);
3. the net gain, L(d2048) minus L(D+U), which must reproduce the released value;
4. for each of 1 to 3, the difference between the two targets.

## E. Row membership behind the D-MPNN comparison (no new fits)

For all nine barrier datasets and both protocols, compare the test-row identities (not only fold names and
sizes) of the D-MPNN runs with those of the fingerprint runs. Report per dataset and fold the number of rows
in each and in their intersection.

## F. SNAr cohort (no new fits)

The paper cites both 443 and 503 SNAr reactions. Report which table each count comes from, any filtering
between them, and the number of distinct radius-2 WL signed-count vectors in each.

## G. Role-aware Morgan comparator

On the E1 grouped folds of both screens and on the 40 expanded Buchwald-Hartwig cluster holdouts, fit the same
learners on a 2,048-bit role-aware Morgan descriptor (radius 2): 1,024 bits of summed reactant fingerprints and
1,024 bits of the product-minus-reactant difference, with recipe indicators where the other encodings have
them. Follow the role-aware preprint (Mirji et al., 2026) if it fixes these choices differently, and state
which was used. Primary comparison: D+U minus this descriptor in R2, with the bootstrap or Wilcoxon test
already used for that panel.

## H. Barrier gain without the identity substitutions (added before any result)

Remove the 636 identity substitutions (empty radius-2 signed delta with matching unmapped sides) from SN2 and
E2/SN2, and keep every other row of both datasets.

* No fits: recompute the resolved within-group variance share, raw and degrees-of-freedom adjusted, and the exact
  permutation Spearman correlation with RMSE reduction over the nine barrier datasets.
* Fits: D and D+U over the 18 matched designs on the released grouped splits restricted to the kept rows, same
  learner. Primary quantity: percent RMSE reduction with D+U per dataset, averaged over designs and folds.

## Outputs (publication_metadata/review_controls_v1)

Scalar CSV files, `COMPLETE.json` with commits, package versions and file hashes, and a short `note.md` per
part with checks and anything unusual. No weights, features or prediction arrays.

## Constraints

Same as requests 74 to 100: pinned commits and hashes, no change to existing results. Report a part that cannot
be run as such, with the reason.
