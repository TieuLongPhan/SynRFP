# Request 106: do BitBIRCH clusters recover reaction classes well enough to propose rules?

Written 4 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/106-bitbirch-rule-discovery`.

## Why

The supplement compares fingerprints under BitBIRCH (request 91) by AMI, ARI, NMI and cluster sizes.
Those scores do not say whether a cluster is coherent enough to be read as a candidate reaction type.
This request measures that. All results are reported in the paper as they come out. The decision rule
below is fixed now, before any of these measures has been computed.

## Representations

Six, built and binarized exactly as in request 91: SynRFP default (`synrfp-wl-r2-b2048-parity-delta`),
the k-means selected configuration (`synrfp-path-r2-b2048-parity-delta`), `drfp`, `rdkit_struct`,
`rdkit_diff` (binarized) and `rxnfp_mlm` (binarized). cRXNFP stays excluded for BitBIRCH. Use the
cached fingerprints of the benchmark release.

## Endpoints

The 12 clustering endpoints of request 91, plus `syntemp_r1` and `syntemp_r2` (template classes at
radius 1 and 2, all records, same refusal rule). The three ECReact levels share one clustering. If the
three SynTemp levels share their records and order, they may share one clustering too. Say whether
they do.

## Runs

Same BitBIRCH settings, software and five input orders (20260924 to 20260928) as request 91. Thresholds
0.10, 0.15 and 0.20 to 0.80 in steps of 0.05. 0.10 and 0.15 are new and extend the range below the
released lower limit. Save the assignments locally (do not publish them) so that further measures do not
need a refit.

Replay check: for every released representation, endpoint, threshold and order, compare
`partition_sha256` (or, if the hash cannot match across environments, AMI) with
`91_bitbirch_factorial/.../cells.csv`. Report the number of exact matches and the largest AMI
difference. If any AMI differs by more than 0.005, say so first in the note.

Operating points, both label-free: (a) threshold 0.35; (b) the threshold whose mean cluster count is
closest to the row-count rule k, reported twice, over the released range 0.20 to 0.80 and over the
extended range 0.10 to 0.80.

## k-means reference

The released row-count k-means (class count withheld) of the same six representations and of native
cRXNFP, on all 14 endpoints, with its released settings and seeds. Refit if assignments were not kept,
and report the AMI difference from the released values.

## Measures (every partition, both methods)

For a minimum cluster size m and a purity level t, a cluster is *coherent* if it has at least m records
and its most frequent class holds at least a share t of them. Primary: m = 10, t = 0.9. Also report
m in {5, 10, 50} crossed with t in {0.8, 0.9, 1.0}.

1. Coverage: share of all records that lie in coherent clusters.
2. Number of coherent clusters, number of clusters with at least m records, and the number of clusters.
3. Class recovery: share of reference classes that are the majority class of at least one coherent
   cluster. Report it for all classes and separately for classes below and at or above the median class
   size of the endpoint (list the sizes). Count only classes with at least m records.
4. Homogeneity, completeness and V-measure.
5. Chance level: measures 1 and 3 after permuting the class labels across records with the cluster sizes
   unchanged (20 permutations, seed 20261204, mean and SD).

Placeholder (refused) records count in denominators and cannot make a cluster coherent. Report their
number.

## Decision rule (fixed in advance)

Primary comparison: coverage at m = 10, t = 0.9, threshold 0.35, averaged over the five input orders.
Blocks are the 12 endpoints of request 91 with the three ECReact levels averaged into one (10 blocks).
`syntemp_r1` and `syntemp_r2` are secondary and not in the blocks.

The paper may describe default SynRFP with BitBIRCH as useful for proposing candidate reaction types only
if all three hold:

1. its coverage is higher than that of each of `drfp`, `rdkit_struct`, `rdkit_diff` and `rxnfp_mlm`
   (two-sided Wilcoxon signed-rank over the 10 blocks, Holm-corrected over the four, p < 0.05);
2. its mean coverage exceeds its permutation level by at least 0.10;
3. its mean class recovery is not lower than that of any of those four.

Report the same three quantities for the selected configuration and for operating point (b), which are
descriptive. Report negative results as they are.

## Examples

For default SynRFP at threshold 0.35, order seed 20260924, on `schneider_ub` and `syntemp_r1`: the five
largest coherent clusters and the three largest clusters with at least m = 10 records whose top class
share is below 0.5. For each: size, class shares (top five), and the first ten member reaction SMILES by
original row index. Do not pick clusters by hand.

## Output

`Experiments/106_bitbirch_rule_discovery/publication_metadata/`:
- `cells.csv`: method, representation, endpoint, threshold or k, order or init seed, m, t, coverage,
  coherent clusters, clusters at least m, clusters, class recovery (all, small, large), homogeneity,
  completeness, V, AMI, refused records.
- `permutation.csv`: the chance levels.
- `summary.csv`, `operating_points.csv`, `decision.csv` (the three quantities with p values).
- `examples.csv`.
- `replay.csv`, `note.md` (what ran, skips, runtime, hardware).

Request 91 recorded about one hour of fit-and-score time for these six representations at the two released
operating points and about 7.3 hours for their whole released sweep.

## Constraints

Same as requests 74 to 105: pinned commits and hashes, package versions, no weights, no assignments or
full predictions in the repository. Do not change existing results.
