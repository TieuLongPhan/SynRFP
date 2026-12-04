# Paper source data and scripts

Source data and plotting scripts for "How chemical context shapes the performance of reaction
fingerprints". Experiment code and fold-level results are in [`../Experiments`](../Experiments).

## Running the scripts

Install the package from the repository root and the pinned analysis packages listed in
`code/analysis-requirements-lock.txt`. TikZ figures also need a LaTeX installation. Run from the
repository root.

```bash
export PYTHONPATH=$PWD
python paper/code/schematics/fig1.py                              # Fig. 1a-e
python paper/code/schematics/fig1_locality.py                     # Fig. 1f
python paper/code/figures/recording_external_figure.py            # Fig. 2
python paper/code/figures/run_construction.py                     # Fig. 3
python paper/code/figures/generate_context_attribution.py .       # Fig. 4
python paper/code/figures/generate_target_dependence.py .         # Fig. 5
python paper/code/studies/condition_ranking/run.py --plot-only    # Fig. 6
python paper/code/figures/generate_refresh.py --synrfp .          # benchmark tables and SI figures
```

Figures are written to `paper/figures/`. Scripts that read result commits need a full clone.
Some scripts in `code/analysis/` and `code/studies/` also read sibling checkouts of SynRXN, SynProp,
SynCat or SynKit. Set `SYNECO_DIR` to the folder that holds them.

## Main paper

| Item | Script in `code/` | Folders in `data/` |
|---|---|---|
| Fig. 1 | `schematics/fig1.py`, `schematics/fig1_locality.py` | `locality` |
| Fig. 2 | `figures/recording_external_figure.py` | `balance_effect`, `external_sources` |
| Fig. 3 | `figures/run_construction.py` | `benchmark_refresh`, `clustering_barrier`, `delta_ceiling`, `review_recalculations`, `selection_replay` |
| Fig. 4 | `figures/generate_context_attribution.py` | `context_attribution` |
| Fig. 5 | `figures/generate_target_dependence.py` | `target_dependence`, `chemistry_cases`, `case_composition` |
| Fig. 6 | `studies/condition_ranking/run.py` | `condition_ranking` |

## Supplementary figures

| Item | Script in `code/` | Folders in `data/` |
|---|---|---|
| S1 | `figures/rebuild_locality.py` | `locality` |
| S2 | `schematics/si_tasks.py` | none |
| S3 | `figures/factor_figure.py` | `benchmark_refresh` |
| S4, S9, S14 | `figures/generate_refresh.py` | `benchmark_refresh` |
| S5, S6, S27 | `figures/chemistry_cases_figures.py` | `chemistry_cases` |
| S7 | `figures/sn2_examples_figure.py` | none |
| S8 | `figures/external_sources_figure.py` | `external_sources` |
| S10, S11, S16 | `figures/classification_endpoints_figure.py` | `benchmark_refresh`, `bitbirch_factorial` |
| S12 | `figures/bitbirch_sweep_figure.py` | `bitbirch_coherence`, `bitbirch_factorial` |
| S13 | `figures/bitbirch_examples.py` | `bitbirch_coherence` |
| S15 | `figures/yield_paired.py` | `benchmark_refresh`, `yield_default`, `yield_ood` |
| S17, S19, S29 | `figures/witness_figures.py` | `witness_examples`, `benchmark_examples` |
| S18 | `figures/paired_single_test_figure.py` | `paired_single_test`, `feasibility_mcc`, `method_comparison` |
| S20, S21 | `figures/yield_context_si_figures.py` | `context_attribution`, `default_context`, `unseen_substrate`, `yield_learner` |
| S22 | `figures/chemistry_cases_yield_figures.py` | `chemistry_cases` |
| S23, S24 | `figures/target_figures.py` | `target_dependence`, `chemistry_cases`, `review_controls` |
| S25, S26, S28, S30 | `schematics/si_tokenizers.py`, `si_combination.py`, `si_sketching.py`, `si_stereo.py` | `stereo_example` (S30) |

## Supplementary tables

| Item | Script in `code/` | Folders in `data/` |
|---|---|---|
| S1 | none (typed from the summaries) | `balance_effect` |
| S2 | `tables/barrier_groups_table.py` | `clustering_barrier` |
| S3 | `tables/its_barrier_table.py` | `its_barriers` |
| S4 | `figures/external_sources_figure.py` | `external_sources` |
| S5 | `tables/benchmark_overview.py` | none |
| S6 | `tables/significance_table.py` | `method_comparison`, `paired_single_test`, `feasibility_mcc` |
| S7 to S9, S11, S13 to S15, S25 | `figures/generate_refresh.py` | `benchmark_refresh`, `neural_comparison` |
| S10 | `tables/bitbirch_table.py` | `bitbirch_factorial`, `benchmark_refresh` |
| S12 | `tables/yield_learner_table.py` | `yield_learner`, `yield_default` |
| S16, S18, S20 | `figures/generate_context_attribution.py` | `context_attribution` |
| S17 | `tables/width_table.py` | `width_control` |
| S19 | none (typed from the summaries) | `../Experiments/103_side_sketches` |
| S21 | `studies/condition_ranking/run.py` | `condition_ranking` |
| S22 | `tables/target_tests_table.py` | `target_dependence`, `ecreact_target_pairs` |
| S23 | `tables/invariance_table.py` | `invariance` |
| S24 | `tables/stagewise_ceiling_table.py` | `stagewise_ceiling` |

## Where each data folder came from

Each folder keeps its own record of the source commit in `SOURCE_COMMIT*`, `metadata.json`,
`provenance.json` or `COMPLETE.json` where one exists. Folders without such a file hold
recalculations made from other folders or from released tables.

## Models

No trained weights are distributed. `SynRFP` fingerprints are deterministic and need no training.
The downstream learners are refitted for each data split by the scripts in `../Experiments`.
Pretrained baseline encoders are available from their original publications.
