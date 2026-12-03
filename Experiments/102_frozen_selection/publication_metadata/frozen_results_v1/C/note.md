# Source-family comparison

Scores come from the manuscript's released per-evaluation tables. The published default is D for classification, clustering, feasibility, reagent and condition and D+U for yield and barriers. The analysis uses classification MLP, all-row known-K clustering, all five yield protocols, grouped barrier folds, the FREA expert panel and the group-disjoint reagent and condition protocols. It uses one equally weighted score per protocol within each endpoint and one equally weighted endpoint score within each family. Expanded BH contributes the mean of ten iteration means.

B97XD3 and GDB7 share a small-molecule exploration family. E2, SN2 and E2/SN2 share their reaction collection. Both Buchwald–Hartwig yield releases share a family. Classification and clustering group variants and label levels of each source. The family mapping is in the companion CSV.

Each family's comparator is the best of DRFP, cRXNFP, RDKit-d, RDKit-s and RXNFP-MLM on that family's released scores. Positive differences favor SynRFP. Barrier RMSE is expressed as a percentage of the default RMSE on each endpoint before pooling. Percentile intervals use 10,000 resamples of the observed family differences. Classification, clustering and barrier each have six families. Yield has three, and feasibility, reagent and condition each have one.
