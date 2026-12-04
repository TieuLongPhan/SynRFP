# Request 104: EHreact activity and HiTEA reaction class under the Request 102 protocol

Written 4 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to new branches `exp/104a-uniform-sources` (stage 1) and `exp/104b-uniform-results` (stage 2).

## Why

The paper reports the external test of the 1% rule in two rounds with different protocols (Request 94 over 18
designs, Request 102A at the default design). The authors want one protocol. The proposal is to report the
eight Request 102A sources together with two Request 94 tasks, `ehreact_activity` and `hitea_reaction_class`,
both refitted exactly as in Request 102A. No other source is refitted.

## Disclosure that travels with the results

* The two tasks were chosen after their Request 94 results were seen. These fits are not a blind test.
* On the existing results, the rule was right on 7 of 15 tasks and always predicting a gain on 10. On the
  proposed ten (old Request 94 calls for the two tasks) the counts would be 6 and 7. The selection narrows
  the gap, so the manuscript must say how the ten were chosen.
* Left out: `synepd_reaction_name` (authors judge the table not clean enough), `phosphatase_conversion`
  (activity depends on enzyme information that the reaction does not carry), `ehreact_system` (same reaction
  table as `ehreact_activity`), `hitea_yield` (needs recipe indicators, unlike the other sources) and
  `rad6re_enthalpy` (radical reactions, 9,124 of 10,000 tokenized). The authors still have to confirm these
  reasons. All Request 94 and 95 results stay in the repository unchanged.
* Neither added task meets the Request 102A admission criteria: `ehreact_activity` has two classes (at least
  five were required) and `hitea_reaction_class` has 290 rows (at least 500 were required).

## Stage 1: audit, no model fits (push `exp/104a-uniform-sources`, then stop)

Source tables: SynRXN 1.5.0, as in `Experiments/94_rule_validation` (same files, same hashes).

1. Build each table with the Request 102A conventions for record cleaning, reagents (separate middle field,
   if any, on the reactant side in the primary analysis) and Bemis-Murcko scaffold groups. State every
   difference from the Request 94 table (rows, canonical reactions, labels).
2. Do not add `reagents`, `solvent`, `catalyst` or `base` columns of HiTEA to the primary table, since they
   can reveal the reaction class.
3. Report overlap with the 14 classification benchmarks, the barrier and yield panels and the eight 102A
   sources, after removing atom maps and canonicalizing.
4. Label conflicts: for all ten tasks, report the number and share of rows whose identical canonical reaction
   carries different labels or values. A preliminary check on the Request 94 `ehreact_activity` table found
   65 reactions with both activity labels, covering 510 of 1,943 rows. In the SynRXN source these differ by the
   `assay` column (43 values), and only one (reaction, system, assay) triple conflicts. This is the same kind
   of missing enzyme information that excludes `phosphatase_conversion`. Verify and report.
5. Recompute the radius-2 WL mixed-label share on each of the two rebuilt tables and commit the prediction
   (gain if at least 1%).

Stop after pushing. The authors confirm whether `ehreact_activity` stays, and in which form, before any fit.

## Stage 2: fits, only after confirmation (push `exp/104b-uniform-results`)

Exactly Request 102A stage 2, same code, learner and settings:

* WL radius 2, parity, 2,048 bits, seed 1, D and D+U.
* Five Bemis-Murcko scaffold-grouped folds, five repeats (25 outer folds).
* Policies: always D, always D+U, D+U if the share is at least 1%, and the better of D and D+U in grouped
  five-fold cross-validation inside each training fold.
* Per source: MCC and balanced accuracy for D and D+U on every outer fold, the paired difference, and the
  shortfall of each policy against the better of the two.
* `ehreact_activity`: primary arm uses the reaction only. A second arm appends one-hot `assay` indicators,
  identical for D and D+U. Report both. Do not choose between them from the scores.
* `hitea_reaction_class`: report class counts and any class missing from a training fold (counted as errors).

## Output

Scalar CSV files, `COMPLETE.json` with commits, versions and hashes, and a short `note.md`, under
`Experiments/104_uniform_external/publication_metadata/`. Include one table with all ten sources in the same
columns, taking the eight 102A rows unchanged from `exp/102b-frozen-results` (commit 69124dd8). No weights,
features or prediction arrays. Same rules as requests 74 to 103: pinned commits and hashes, rules fixed before
results, no change to existing results.
