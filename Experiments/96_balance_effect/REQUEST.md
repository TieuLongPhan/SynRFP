# Request 96: what balancing does to the fingerprint (Schneider, with USPTO50K as control)

Written 2 December 2026 by the paper agent. The manuscript is in `~/Documents/TACsy/paper/synrfp_paper`;
do not edit it. Report the branch and commit. Results go to a new branch `exp/96-balance-effect`.

## Why

A reviewer can ask how balanced and unbalanced reaction records change the fingerprint. The benchmark
already has both variants, with the same rows and labels:

| Schneider (benchmark release) | D | D+U |
|---|---|---|
| balanced, MLP MCC (WL r2 parity) | 0.956 | 0.977 |
| unbalanced, MLP MCC (WL r2 parity) | 0.980 | 0.979 |
| mixed-label row share, exact WL r2 D | 1.867% | 0.010% (D of the unbalanced record) |

The proposed explanation is that reagents recorded only on the reactant side survive in D, whereas the
balanced record carries them on both sides, where they cancel in D and remain only in U. Balancing also
adds by-products and rewrites some salts (for example `[Na+].[OH-]` becomes `O[Na]`). This request
separates these effects on identical rows.

## Inputs (already built, use as they are)

`inputs/schneider.parquet` and `inputs/uspto50k.parquet`, built by `prepare.py` from the local SynCat
copies of the four raw files (hashes in `inputs/metadata.json`). Columns `row`, `y`, one `rxn_*` per arm
and per-row flags. Rows and labels align one to one between the balanced and unbalanced files.

| Arm | Record |
|---|---|
| `ub` | unbalanced as released |
| `ub_copy` | `ub` with its recorded reagents also written on the product side |
| `ub_removed` | `ub` with those reagents deleted from the reactant side |
| `b_shared` | balanced without its added by-products |
| `b` | balanced as released |

Reagents are matched as exact component strings. Schneider: 75% of rows have matched reagents, and in
78% every unbalanced reactant string occurs in the balanced record (the rest are mostly rewritten salts).
USPTO50K: matched reagents occur in almost no row, so run only `ub`, `b_shared` and `b` there. It serves
as the control where balancing mainly adds by-products.

Before fitting, check that the rows equal the benchmark release panels (study 65) by label and record.
Note any difference in note.md.

## Predictions (written before any fit on the new arms)

The `ub` and `b` scores above were known. The intermediate arms were never encoded.

- P1. Under D, `ub_copy` scores below `ub` on Schneider by at least 0.01 MCC.
- P2. Under D+U, `ub_copy` is within 0.005 MCC of `ub`.
- P3. `ub_removed` scores below `ub` under both D and D+U.
- P4. Under D, `b` is within 0.005 MCC of `b_shared` on both datasets.

Report each as held or not held. Do not change them.

## A. Encode and count (no fitting)

WL radius 2, benchmark node and edge labels, parity, 2,048 bits, seed 1, modes `delta` and `delta_union`,
encoder and refusal handling as in the benchmark. Per dataset and arm:

- refused rows;
- median L1 norm of exact signed counts D, and the per-row share of the `ub` D norm that comes from the
  matched reagents;
- share of rows whose exact D equals that of `ub`;
- mixed-label row share and majority-label ceiling for exact D and exact (D, U);
- among rows mixed under `b`, the number not mixed under `ub`, and the reverse.

## B. Fit

- Benchmark classification MLP and 5-NN, unchanged (as in `Experiments/94_rule_validation/fit.py` for the
  MLP settings).
- Folds: the saved 25 grouped partitions of `schneider_ub` for all five Schneider arms, and those of
  `uspto50k_ub` for the USPTO50K arms, so every arm is scored on the same test rows.
- Primary: WL radius 2 parity, D and D+U, all arms. Refused rows keep zero vectors.
- Secondary, if time allows: the 18 matched configurations.
- Optional last: DRFP and RDKit difference on the same arms and partitions.

## C. Outputs (Experiments/96_balance_effect)

- `counts.csv` (part A), `cells.csv` (dataset, arm, mode, configuration, learner, repeat, fold, MCC),
  `summary.csv` (mean and SD over five repeat means; paired differences for P1 to P4 with a paired
  95% interval over the 25 partitions).
- The same summary restricted at test time to rows with `ub_reactants_in_b`, where `ub_copy` matches the
  balanced reactant side without salt rewriting.
- `class_recall.csv`: per class and arm, recall under D and D+U for the primary configuration (Schneider
  class names are in the paper repository, `data/class_names/schneider_class_names.csv`).
- `examples.csv`: up to 30 rows classified correctly under `ub` D and wrongly under `ub_copy` D in at
  least three of five appearances, with the matched reagents, both predictions, and the nearest training
  row with identical exact D under `ub_copy` if one exists.
- `note.md` with the P1 to P4 verdicts and anything unusual. `COMPLETE.json` with commit, input, code and
  result hashes and runtime.
