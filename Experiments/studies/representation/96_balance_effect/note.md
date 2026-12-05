# Request 96 balance-effect analysis

The primary WL-r2 parity grid covers 800 cells across the two learners. Both
use the 25 archived unbalanced partitions per dataset. The restricted scores
select test rows with every unbalanced reactant component present in the
balanced record. Both scopes reuse the same fits.

| Scope | Learner | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| full | mlp | held | held | held | did not hold |
| full | knn | did not hold | did not hold | did not hold | held |
| ub_reactants_in_b | mlp | held | held | held | held |
| ub_reactants_in_b | knn | did not hold | did not hold | did not hold | held |

P3 requires both modes and P4 requires both datasets. The summary reports each
component contrast as arm minus comparator. The 95% intervals use a paired t
interval on 25 partition differences. Repeated folds share rows, so the intervals
are descriptive. Score SD is computed over five fold-averaged repeat means.

The aligned tables preserve every row. The Schneider labels use a bijective
numeric recoding into the Study 65 class IDs. USPTO50K labels already match.
Records were checked as text and then as canonical isomeric SMILES with map
numbers removed. The counts below refer to the pinned benchmark records.

| Dataset | Arm | Same text | Same sorted components | Same canonical isomeric SMILES | Other |
|---|---|---:|---:|---:|---:|
| schneider | ub | 46364 | 0 | 3636 | 0 |
| schneider | b | 36610 | 18 | 13372 | 0 |
| uspto50k | ub | 48345 | 0 | 1671 | 0 |
| uspto50k | b | 46524 | 1 | 3491 | 0 |

Exact-count statistics use the successfully encoded subset of each arm.
Equality with the unbalanced record and the mixed-label transitions use common
successfully encoded rows. All refusal rows use zero fingerprints for prediction.
Per-row matched reagent attribution is the L1 norm of D(ub_copy) minus D(ub),
divided by the unbalanced D norm. It is undefined for zero unbalanced norm
and can exceed one when signed counts cancel. USPTO50K attribution uses the
standalone token mass of its three nonempty matched reagent multisets.

| Dataset | Matched-reactant rows | Matched rows with added balanced reactants | b_shared product outside balanced multiset | Emptied-reactant fallback rows |
|---|---:|---:|---:|---:|
| schneider | 39029 / 50000 | 10619 | 1801 | 3 |
| uspto50k | 50016 / 50016 | 14906 | 2 | 2 |

The subset is a component-containment check. It includes records with additional
balanced reactants. The frozen b_shared construction adds the balanced shared
component multiset to the unbalanced products. The table records where its
products fall outside the balanced multiset.

The primary MLP yields 1064 qualifying Schneider examples. Up to 30
are included in ascending source position. Each example must flip from correct
under unbalanced D to wrong under copied-reagent D in at least three of its
five held-out appearances. Exact signed-count training matches tie at similarity
one for a nonempty fingerprint. The witness uses the lowest fitting row position
among exact matches in the earliest qualifying appearance with a witness.

Encoding took 94.0 seconds. MLP and kNN wall times were 14715.6 and 8290.1 seconds.
The release covers the primary WL-r2 parity protocol.

61 unbalanced kNN cells reuse Study 65 predictions.
The verifier matched fingerprint bytes, refusal masks, held-out rows, split
hashes and published MCC for 100 archive cells. It also matched
every prediction in 37 overlap cells computed in this run.
The balanced release used different folds. The historical MLP selected its
checkpoint by validation accuracy. All MLP cells were fitted with Request 94's
validation-loss selection and the common unbalanced partitions.

The CPU assist lane fitted 20 cells using the
same sealed MLP inputs, training driver and prediction checks.
