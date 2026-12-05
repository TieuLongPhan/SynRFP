# SynRFP experiments

Use the [paper reproduction guide](../paper/README.md) to regenerate the manuscript figures and tables from released scores. The numbered study paths below keep the identities used in the published data, completion receipts and Git-pinned analysis scripts.

## Benchmark by task

The main comparison evaluates seven tasks on matched partitions. Each task folder contains a per-cell `cells.csv` and an aggregate `summary.csv`.

| Task | Main results | Study code and evidence |
| --- | --- | --- |
| Reaction classification | [MCC and per-fold scores](65_default_optimal/publication_metadata/default_optimal_v1/classification/) | [Classification runners](03_classification/), [MLP worker](16_modes/classification_worker.py), [chemistry cases](75_chemistry_cases/), [ECReact stereochemistry](76_stereo_ecreact/), [lost neighbours](80_lost_case_neighbours/) and [class labels](81_class_names/) |
| Reaction clustering | [Known-K](65_default_optimal/publication_metadata/default_optimal_v1/clustering/) and [class-count-blind](65_default_optimal/publication_metadata/default_optimal_v1/clustering_blind/) | [Clustering runner](05_clustering/), [native SynCluster reference](35_specialist_references/), [representative selection](37_ncs_clustering_utility/), [matched SynCluster comparison](90_syncluster_matched/), [BitBIRCH factorial](91_bitbirch_factorial/) and [cluster coherence and rule discovery](106_bitbirch_rule_discovery/) |
| Yield prediction | [R² and MAE](65_default_optimal/publication_metadata/default_optimal_v1/yield/) | [Yield runners](13_yield/), [baselines](17_yield_baselines/), [fixed-budget attribution and exact-delta tests](73_context_attribution/), [out-of-distribution analysis](92_yield_ood_analysis/), [learner and context controls](93_yield_learner/), [unseen-substrate success](100_unseen_substrates/) and [yield default completion](105_yield_default_completion/) |
| Activation-barrier prediction | [RMSE and per-fit scores](65_default_optimal/publication_metadata/default_optimal_v1/barrier/) | [Barrier variance and clustering ceiling](78_clustering_barrier_ceiling/), [paired barrier targets](82_barrier_target_pairs/), [D-MPNN reference](72_completed_references/) and [atom-mapped ITS controls](97_its_barriers/) |
| Reaction feasibility | [AUROC and seed scores](65_default_optimal/publication_metadata/default_optimal_v1/feasibility/) | [SynCat reference](72_completed_references/), [benchmark examples](89_benchmark_examples/) and [paired MCC tests](107_feasibility_mcc_tests/) |
| Reagent prediction | [Micro-F1](65_default_optimal/publication_metadata/default_optimal_v1/reagent/) | [Matched neural references](85_neural_reagent_condition/) and [paired test analysis](../paper/code/figures/paired_single_test_figure.py) |
| Condition prediction | [Micro-F1](65_default_optimal/publication_metadata/default_optimal_v1/condition/) | [Matched neural references](85_neural_reagent_condition/), [published Parrot checkpoint evaluation](109_parrot_published/) and [held-out alcohol ranking](../paper/code/studies/condition_ranking/) |

The [main release](65_default_optimal/publication_metadata/default_optimal_v1/README.md) contains 9,691 comparison cells, [preset decisions](65_default_optimal/publication_metadata/default_optimal_v1/DECISIONS.json) and 840 class-count-blind clustering scores. The [specialist reference release](72_completed_references/README.md) provides 55 yield method-panel summaries, 396 matched D-MPNN fits, 70 SynCat classification fits and five SynCat feasibility fits, with later barrier corrections documented alongside them.

## Studies across tasks

| Question | Studies |
| --- | --- |
| How do tokenizer, radius, sketch and side combination affect results? | [Corrected factorial](56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/README.md) with 20,448 primary cells and a separate [5,040-cell classification kNN analysis](56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/knn_aux/). See the [factorial protocol](56_factorial_refresh/PROTOCOL.md), [four-mode encoder](20_focused_factorial/encode_factorial.py), [corrected Morgan protocol](43_morgan_ecfp_correction/PROTOCOL.md), [side-sketch controls](103_side_sketches/) and [continuous-task default](98_continuous_default/). |
| Where does reaction context help? | [Locality calculation](../paper/code/studies/locality/run.py), [delta ceiling](74_delta_ceiling/), [case audits](77_case_audit/), [alternative clustering channels](79_clustering_channels/), [witness examples](88_witness_examples/) and [review controls](101_review_controls/) |
| How do reaction recording and evaluation splits affect context gains? | [Placement of reagents](96_balance_effect/), [initial external validation and shared fitter](94_rule_validation/), [external evaluation protocol](102_frozen_selection/REQUEST.md), [frozen source inputs](https://github.com/TieuLongPhan/SynRFP/tree/a8c9cb543a990ce1964f1074b087db9306af87dc/Experiments/102_frozen_selection) and [released external fit scores](https://github.com/TieuLongPhan/SynRFP/tree/69124dd803d4e370454bf433f5e14a51891f89b6/Experiments/102_frozen_selection). See also [width, rule replay and EnzymeMap controls](108_width_rule_enzymemap/) |
| Does the target matter on the same reactions? | [QuantumPioneer and EnzymeMap target dependence](74_context_dependence/), [paired ECReact targets](83_ecreact_target_pairs/) and [partial-support ECReact analysis](84_ecreact_partial/) |
| Which invariances hold? | [Serialization and reversal controls](86_invariance_all_fps/) and [TPL-UB extension](87_invariance_tpl_ub/) |

The factorial calls signed change plus pooled context `delta_union` and signed change plus shared support `roles`. Both split the available bits equally across the two channels. The Morgan rows use the [pinned corrected count implementation](https://github.com/TieuLongPhan/SynRFP/tree/54cebc43c5814370c1be26220df76bbb1454f1fc).

## Shared inputs and release provenance

- [Data and split preparation](01_data/), [feature generation](02_featurize/), [common experiment library](synrfp_exp/), [settings](config.yaml) and [RXNFP environment](external/rxnfp/).
- [Validation and full-cohort cRXNFP](12_validation/), [earlier perturbation measurements](07_robustness/) and [reaction-center code reused by validation](08_reaction_center/). The [EHReact study](10_enzyme_activity/) provides inputs for the earlier full-endpoint factorial.
- [Full-endpoint producer](22_all_endpoint_factorial/), [cross-task factorial](30_cross_task_factorial/), [historical yield factorial](21_yield_factorial_closure/), [NCS evidence](31_ncs_evidence/), [shortlist](32_shared_preset_review/) and [frozen preset decision](33_shared_preset_decision/).
- [Earlier main comparison](34_final_comparison/), [task-preset comparison](44_task_preset_comparison/), [corrected publication tooling](46_publish_corrected_results/), [scheduler](25_followup_scheduler/), [yield controller](26_ncs_continuous/), [NCS execution controller](39_ncs_execution/) and [kNN factorial controller](42_knn_factorial/).
- [Release inventory](110_release_inventory/publication_metadata/inventory_v1/inventory_note.md) for historical code, inputs, split selectors, environment records and workstation artifact locations.

The default data configuration uses SynRXN v1.2.1 and caches it in `work/synrxn_cache`. Set `synrxn.source: local` in a copied configuration to use a local checkout. The tracked [Mech31k input](data/mech31k.csv.gz) provides the published `labels_lv1` grouping and the 63 mechanism classes.

## Verify the releases

From the repository root, run the scalar checksum check or regenerate the paper in a new directory. Both commands use released data and require the Git history.

```bash
python -m Experiments.synrfp_exp.releases --verify
python paper/reproduce.py all --output /tmp/synrfp-paper
```

The checksum verifier checks the factorial and main releases against `37cc5e64`, and the specialist reference exports and barrier corrections against `6cc8e7fb`. The [cleanup manifest](CLEANUP_MANIFEST.md) identifies exploratory runs removed from the production tree and the Git snapshot that preserves them.
