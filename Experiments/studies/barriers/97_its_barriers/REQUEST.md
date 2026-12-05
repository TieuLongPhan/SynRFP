# Request 97: atom-mapped ITS fingerprint against pooled context on the barrier datasets

Written 2 December 2026 by the paper agent. The manuscript is in `~/Documents/TACsy/paper/synrfp_paper`;
do not edit it. Report the branch and commit. Results go to a new branch `exp/97-its-barriers`.

## Why

The paper explains the barrier gains from pooled context by remote substituents that cancel in the
signed delta D (SI, "Why context helps some barriers"). Pooled counts restore them without saying where
they sit relative to the reaction center. A reviewer can ask whether an atom-mapped encoding, which
keeps context anchored to the center, does better. `D-MPNN` cannot answer this because it differs in
learner as well as encoding. This request keeps tokenizer, sketch, width, learner and folds fixed and
changes only the representation.

## Datasets

The nine benchmark barrier datasets (B97XD3, Cyclo, E2, E2/SN2, GDB7, RDB7, RGD1, SN2, SNAr), with the
mapped records, graph parsing and refusal handling of the benchmark (see
`Experiments/78_clustering_barrier_ceiling/barrier78.py` for the loaders and the D and D+U replay check).

## ITS graph

Superimpose the reactant and product graphs on the atom map (SynKit `ITSConstruction` or an equivalent,
state which and its version). Node label: the ordered pair (before, after) of element, aromatic, charge
and hcount. Edge label: the ordered pair (before, after) of bond order, with 0 for an absent bond. A
changed atom is one whose node pair differs or that touches an edge whose pair differs. No stereo labels.

First audit each dataset: share of rows with a complete one-to-one map, unmapped or duplicated map
numbers, and how explicit hydrogens are handled. Rows without a usable map keep zero ITS vectors and are
counted. Do not repair maps by hand. If a dataset has no usable maps, report that and skip it.

## Arms (WL radius 2, parity, fingerprint seed 1, 2,048 bits in total)

| Arm | Input |
|---|---|
| `D` | published signed delta, 2,048 bits |
| `DU` | published D+U, two 1,024-bit blocks |
| `ITS` | WL tokens of the whole ITS graph, 2,048 bits |
| `ITS_center` | only ITS tokens rooted within 2 bonds of a changed atom, 2,048 bits |
| `D_ITS` | D (1,024 bits) and ITS (1,024 bits) |

A reaction with identical sides has no changed atom. Its `ITS_center` vector is zero. Count these rows.

## A. Counts, no fitting

Per dataset and for exact counts (no sketch) of D, (D, U), ITS and ITS_center: share of rows in repeated
classes, pooled within-class sum of squares as a share of total, and variance resolved relative to D, as
in request 78 experiment B.

## B. Fit

Benchmark barrier MLP and preprocessing, unchanged. Use the saved reactant-grouped five folds (primary)
and the saved 5x5 random folds (secondary), so every arm is scored on identical rows. Reuse published D
and D+U scores only if the replay check passes; otherwise refit them and report the difference.

## Predictions (written before any ITS fingerprint was encoded)

Evaluate on reactant-grouped folds, mean RMSE.

- P1. `ITS` is below `D` on SN2, E2/SN2, SNAr and RGD1.
- P2. `ITS_center` is above `ITS` on those four datasets.
- P3. `ITS` is below `DU` on at least three of B97XD3, GDB7, RDB7 and Cyclo.

Report each as held or not held per dataset. Do not change them.

## Outputs (Experiments/97_its_barriers)

- `map_audit.csv`, `counts.csv`, `cells.csv` (dataset, arm, protocol, repeat, fold, n_train, n_test,
  RMSE, MAE, R2), `summary.csv` (per dataset and arm, mean and SD, paired differences against D and DU
  in percent of the comparator RMSE).
- The same summary restricted at test time to rows with a complete map.
- `examples.csv`: up to 20 test reactions where `ITS` and `DU` absolute errors differ most in each
  direction on SNAr and SN2, with the reaction, target and both predictions.
- `note.md` with the verdicts and anything unusual. `COMPLETE.json` with commit, input, code and result
  hashes, package versions and runtime.
