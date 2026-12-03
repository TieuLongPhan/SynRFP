# Frozen external evaluation

The frozen roster contains 27,618 labeled rows across eight sources, including three classification and five regression endpoints. The audit verifies canonical overlap and all 150 scaffold selectors per source. The external evaluation awaits paper-agent approval of the exact roster commit. No external data have been fingerprinted or fit for this release.

The attached driver reuses the Request 94 learner and five repeated 5-fold scaffold partitions. For each of the 25 outer folds per source, it constructs a new 5-fold partition of the outer training rows to select D or D+U without looking at the outer fold. The whole-source 1% statistic is frozen before fitting and uses the source labels as specified. Policy gaps use the better arm on each outer fold as the reference. Classification differences are in MCC units and regression differences in percent of the fold's D RMSE. The cross-task summary converts MCC differences into percentage points.

The driver was checked on synthetic scaffolds and score tables for inner and outer disjointness, fold coverage, and summary arithmetic. Production execution remains pending source admission.

[Frozen source roster and overlap audit](https://github.com/TieuLongPhan/SynRFP/tree/a723a922532822fb0a07c82320aed023b335046c/Experiments/102_frozen_selection/publication_metadata/frozen_sources_v1)
