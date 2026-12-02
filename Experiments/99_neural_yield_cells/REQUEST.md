# Request 99: per-split scores of the neural yield models

Written 2 December 2026 by the paper agent. The manuscript is in `~/Documents/TACsy/paper/synrfp_paper`;
do not edit it. Report the branch and commit. Results go to a new branch `exp/99-neural-yield-cells`.

## Why

The Supplementary Information compares the SynRFP yield scores with four task-trained neural models by
panel means only. Paired tests need every model's score on every split. The release in
`Experiments/72_completed_references/publication_metadata/20261123/yield` exports means and SDs.
`Experiments/17_yield_baselines/.../unattended_v4/cells.csv` is an earlier partial run (no RXNFP-FT, no
USPTO, few Suzuki and expanded BH splits) and must not be used to fill gaps.

## Task: export only, no new fits

For `rxnfp` (RXNFP-FT), `yieldbert`, `yieldbert_da` and `gnan`, export the per-split test scores behind
`yield/summary.csv` of request 72 (SHA-256 fea77494c63ef4636a4ff9689b132ff957cbc257289c1dd3818b3499f395490a)
on all five panels: `bh_random` (10), `bh_published_ood` (4), `suzuki_random` (10), `ncs_cluster_ood` (40)
and `uspto_patent_publication_duplicate_connected` (5). That is 69 splits and 276 rows.

- Use the same saved evaluations that produced the request 72 summary, with the numerically stabilized
  G-NAN profile (`gnan69-fp64-variance-floor1e-8-v1`) on USPTO and the original recipe elsewhere.
- Use the `dataset`, `protocol` and `split` identifiers of
  `Experiments/65_default_optimal/publication_metadata/default_optimal_v1/yield/cells.csv`, so that the
  rows pair with the fingerprint scores. If a source uses another name, give the mapping.

## Checks

- Aggregate the exported rows (expanded BH as ten iteration means of four holdouts) and compare mean and
  sample SD of R2, MAE and RMSE with request 72 for all 20 model and panel pairs. Report the largest
  absolute difference. It should be below 1e-9.
- Per split, check that the test row count equals `yield/split_counts.csv` of request 72, and that test
  row identifiers and outcomes match those used for the fingerprints where they are available. State
  where they could not be checked.
- If any split or model is missing, or a saved evaluation cannot be traced to the summary, report it.
  Do not refit, impute or substitute.

## Outputs (Experiments/99_neural_yield_cells/publication_metadata/neural_yield_cells_v1)

- `cells.csv`: dataset, protocol, split, method, r2, mae, rmse, n_test, source result SHA-256.
- `reproduction.csv`: the comparison with request 72.
- `note.md` with anything unusual. `COMPLETE.json` with commit, input, code and result hashes and package
  versions. No weights or prediction arrays.

## Constraints

Same as requests 74 to 98: pinned commits and hashes. Do not change existing results. The statistical
tests are run on the paper side.
