# SynRFP experiments

- [Figures](figures/README.md) holds the Python analysis, plotting scripts and rendered PDFs. The [manuscript repository](https://github.com/tieulongphan8995/synrfp_paper) holds the LaTeX and schematic sources.
- [Studies](studies/) groups scientific evidence by task, with one representation folder for analyses that cross tasks.
- [Releases](releases/) holds the corrected factorial, seven-task benchmark, specialist references and release inventory.
- [Support](support/) holds shared input preparation and workstation pipelines. [Data](data/README.md) contains Mech31k, saved paper inputs and their provenance.

## Benchmark by task

| Task | Study folders | Main results |
| --- | --- | --- |
| Reaction classification | [Classification](studies/classification/) | [MCC and per-fold scores](releases/65_default_optimal/publication_metadata/default_optimal_v1/classification/) |
| Reaction clustering | [Clustering](studies/clustering/) | [Known-K](releases/65_default_optimal/publication_metadata/default_optimal_v1/clustering/) and [class-count-blind](releases/65_default_optimal/publication_metadata/default_optimal_v1/clustering_blind/) |
| Yield prediction | [Yield](studies/yield/) | [R² and MAE](releases/65_default_optimal/publication_metadata/default_optimal_v1/yield/) |
| Activation-barrier prediction | [Barriers](studies/barriers/) | [RMSE and per-fit scores](releases/65_default_optimal/publication_metadata/default_optimal_v1/barrier/) |
| Reaction feasibility | [Feasibility](studies/feasibility/) | [AUROC and seed scores](releases/65_default_optimal/publication_metadata/default_optimal_v1/feasibility/) |
| Reagent prediction | [Reagents and conditions](studies/reagents_conditions/) | [Micro-F1](releases/65_default_optimal/publication_metadata/default_optimal_v1/reagent/) |
| Condition prediction | [Reagents and conditions](studies/reagents_conditions/) and [held-out alcohol ranking](https://github.com/tieulongphan8995/synrfp_paper) | [Micro-F1](releases/65_default_optimal/publication_metadata/default_optimal_v1/condition/) |

The [benchmark release](releases/65_default_optimal/publication_metadata/default_optimal_v1/README.md) has 9,691 comparison cells. The [corrected factorial](releases/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/README.md) contains 20,448 primary cells and a [separate kNN analysis](releases/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/knn_aux/). The [specialist reference release](releases/72_completed_references/README.md) covers neural yield, D-MPNN and SynCat comparisons.

[Representation studies](studies/representation/) cover locality, invariance, reaction recording, and context effects on the same reactions. The external comparison has [pinned source inputs](https://github.com/TieuLongPhan/SynRFP/tree/a8c9cb543a990ce1964f1074b087db9306af87dc/Experiments/102_frozen_selection) and [released fit scores](https://github.com/TieuLongPhan/SynRFP/tree/69124dd803d4e370454bf433f5e14a51891f89b6/Experiments/102_frozen_selection).

## Original workstation runs

Numbered study folders retain their original files, including runbooks and receipts. Their source hashes and relative paths refer to the layout at the recorded Git revision. For commands that assume paths such as `Experiments/73_context_attribution`, use the revision named by the receipt, or open the [pre-layout snapshot](https://github.com/TieuLongPhan/SynRFP/tree/55eeb178f4b77af3ede5a282ff7d037af809a05b/Experiments) to access the original folder tree.

```bash
git worktree add --detach ../SynRFP-study-snapshot 55eeb178
```

The [release inventory](releases/110_release_inventory/publication_metadata/inventory_v1/inventory_note.md) records the source revisions, split selectors, environment evidence and workstation run inputs. [Shared configuration](config.yaml) defaults to SynRXN v1.2.1, with its cache under `work/synrxn_cache`.

## Verify the releases

From the SynRFP repository root, check the released scalar data against the pinned Git revisions.

```bash
python -m Experiments.synrfp_exp.releases --verify
```

The checksum verifier checks the factorial and main releases against `37cc5e64`, and the specialist reference exports and barrier corrections against `6cc8e7fb`. The [cleanup manifest](CLEANUP_MANIFEST.md) identifies exploratory runs removed from the production tree and the Git snapshot that preserves them.
