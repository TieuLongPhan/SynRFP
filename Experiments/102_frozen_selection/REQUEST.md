# Request 102: frozen external evaluation of choosing between D and D+U

Written 3 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to new branches `exp/102a-frozen-sources` and `exp/102b-frozen-results`. This request is separate from
request 101 and can run after it.

## A. Frozen evaluation on independent sources

Question: does any rule for choosing between D and D+U beat always using one of them on data never used here?

### Stage 1, before any fit (push `exp/102a-frozen-sources`)

Commit a source list with file hashes, and stop for the paper agent to confirm it.

* A source is a reaction collection with its own provenance that shares no reactions, after removing atom maps
  and canonicalizing, with the 14 classification benchmarks, the barrier and yield panels or the seven
  endpoints of request 94. Report the overlap counts.
* At least eight sources, at least three classification and three regression. One endpoint per source.
* At least 500 reactions and, for classification, at least five classes.
* Select by these criteria only. Do not compute any fingerprint, mixed-label share or score while selecting.
  List every source considered and why it was excluded.
* Keep each record as released (same reaction side for agents). Write down the convention per source.

For each source commit, still before any fit: the radius-2 WL mixed-label share (or resolved within-D variance
share) on the whole source, as in request 94.

### Stage 2 (push `exp/102b-frozen-results`)

* Fingerprints: WL radius 2, parity, 2,048 bits, D and D+U. Learner: the MLP of the benchmark with the same
  settings. Five Bemis-Murcko scaffold-grouped folds, five repeats.
* Policies: (1) always D, (2) always D+U, (3) D+U if the share is at least 1%, otherwise D, (4) the one with the
  better score in grouped five-fold cross-validation inside each training fold.
* Primary quantity: per source, the score of each policy minus the better of D and D+U on the outer test folds
  (a loss of at most zero), in MCC or in percent of the D RMSE. Report the mean over sources with a bootstrap over
  sources, and every per-source value with a paired fold-and-repeat summary.
* Secondary: sign accuracy of policy 3, and the share of sources where D and D+U differ by more than 0.005 MCC or
  1% RMSE.

## B. Concatenated side counts as a control

On the E1 grouped folds of both matched screens (placement S with recipe indicators) and the 40 expanded
Buchwald-Hartwig cluster holdouts, add a fingerprint with a 1,024-bit parity sketch of reactant tokens and a
1,024-bit sketch of product tokens, same tokenizer. At full counts it holds the same information as (D, U), so
any difference from D+U arises in compression or learning. Compare with D+U using the test already used on each
panel.

## C. Uncertainty over independent sources for the default design (no new fits)

From the released per-split scores of the seven-task comparison, report for the default design against the best
of the five established fingerprints, per task: the mean difference per source family (not per split), and a
bootstrap interval over source families where there are at least five. State where there are fewer.

## D. Tokenizer backends (no new fits)

Confirm from the released configurations that no reported result used the Nauty-style tokenizer. Separately,
check at the current commit whether it distinguishes a carbon from an oxygen one-atom graph at radius 0, and
report the outcome without changing code.

## Outputs and constraints

Scalar CSV files, `COMPLETE.json` with commits, versions and hashes, and a short `note.md` per part, under
`publication_metadata/`. No weights, features or prediction arrays. Same rules as requests 74 to 101: pinned
commits and hashes, rules fixed before results, no change to existing results.
