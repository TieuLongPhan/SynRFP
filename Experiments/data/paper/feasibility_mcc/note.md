# Request 107 expert feasibility paired MCC tests

All 35 model confusion matrices and cutoffs match their sealed results. The maximum absolute difference from the 35 published MCC values was 0. All 30 unaffected rows match the original export, and the five task-selected rows reproduce the exact discrepancy logged before Amendment 1. The 751 expert reactions were resampled together across all 35 models with their original calibration cutoffs.

Every comparison uses 100,000 paired reaction-count bootstrap draws. There were 0 zero-denominator model-draw instances. The MCC verdict uses Holm correction over 50 comparisons. The McNemar verdict in the comparison uses its released Holm value from Request 93’s 100-test feasibility family. The table includes both the original exact and released adjusted McNemar p-values.

| SynRFP arm | Baseline | Higher | No significant difference | Lower |
|---|---|---:|---:|---:|
| synrfp_default | drfp | 2 | 3 | 0 |
| synrfp_default | crxnfp | 1 | 4 | 0 |
| synrfp_default | rdkit_diff | 1 | 4 | 0 |
| synrfp_default | rdkit_struct | 4 | 1 | 0 |
| synrfp_default | rxnfp_mlm | 1 | 4 | 0 |
| synrfp_optimal | drfp | 5 | 0 | 0 |
| synrfp_optimal | crxnfp | 5 | 0 | 0 |
| synrfp_optimal | rdkit_diff | 4 | 1 | 0 |
| synrfp_optimal | rdkit_struct | 5 | 0 | 0 |
| synrfp_optimal | rxnfp_mlm | 4 | 1 | 0 |

## Seed-level changes from the released McNemar verdict

- Seed 0, synrfp_default vs rdkit_struct. McNemar no significant difference (adjusted p=0.05197). MCC SynRFP higher (adjusted p=0.04389, ΔMCC=+0.12100).
- Seed 1, synrfp_default vs drfp. McNemar no significant difference (adjusted p=0.068656). MCC SynRFP higher (adjusted p=0.0396, ΔMCC=+0.11634).
- Seed 1, synrfp_default vs rdkit_struct. McNemar SynRFP higher (adjusted p=0.039275). MCC no significant difference (adjusted p=0.068339, ΔMCC=+0.11358).
- Seed 4, synrfp_optimal vs rxnfp_mlm. McNemar no significant difference (adjusted p=0.068656). MCC SynRFP higher (adjusted p=0.03234, ΔMCC=+0.11359).

## Study 65 erratum

The published task-selected feasibility cells retain default-model confusion counts and cutoffs. Study 65’s auxiliary export starts from each default row and overwrites a metric allowlist that includes MCC and AUROC. The five counts-and-cutoff corrections are in `study65_feasibility_erratum.csv`. The frozen Study 65 file and its receipt remain at their original hashes.

| Seed | Released TN, FP, FN, TP | Sealed TN, FP, FN, TP | Released cutoff | Sealed cutoff |
|---:|---|---|---:|---:|
| 0 | 305, 105, 96, 245 | 304, 106, 66, 275 | 0.536053360 | 0.430686444 |
| 1 | 320, 90, 110, 231 | 297, 113, 76, 265 | 0.540526092 | 0.504908681 |
| 2 | 305, 105, 101, 240 | 317, 93, 78, 263 | 0.509945095 | 0.537438929 |
| 3 | 321, 89, 95, 246 | 312, 98, 73, 268 | 0.535727859 | 0.533138931 |
| 4 | 297, 113, 90, 251 | 311, 99, 76, 265 | 0.474317133 | 0.507234633 |

## Downstream read audit

- `Experiments/93_yield_learner/paired93.py` reads the affected Study 65 rows for their identities, source receipts and AUROC. Its counts and cutoffs come from the sealed models. All 50 released McNemar p-values replayed.
- `Experiments/65_default_optimal/report.py` aggregates evaluation scores. `Experiments/synrfp_exp/releases.py` checks the original CSV digest. `Experiments/89_benchmark_examples/feasibility89.py` reads model artifacts directly.
- The initial Request 107 runner read the five affected fields in its replay gate. That historical run stopped before any tests.
- In the accessible paper source, `code/paired_single_test_figure.py` and `code/significance_table.py` read the Request 93 test table. The released paper branch contains the rendered feasibility figures and the associated description.

The reviewed SynRFP release scripts contain no further analysis that uses those exported confusion counts or cutoffs. The scope of this audit is the accessible release files and scripts.
