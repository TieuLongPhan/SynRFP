# Request 98 Part A

D and D+U each use 69 released partitions across five yield panels.
The original train, validation and test selectors, unscaled bits,
target standardization and MLP settings were replayed. Both new arms
use the native CUDA loop on GPU 0. The release used GPU 1. The current
PyTorch release is 2.13.0+cu130. The classical benchmark
panels were originally fitted with a different PyTorch version.
Feature preflight matched the released D training, validation and test
arrays exactly, including all 143,535 USPTO rows and three literal-source records.
The seven published benchmark scores remain as released in the summary.
The selection of D+U for continuous targets is exploratory.

| Prediction | Verdict |
|---|---|
| P1 | held |
| P2 | held |
| P3 | held |
| P4 | held |

| Panel | DU minus replayed D R² | Mean D replay minus release | Largest absolute split difference |
|---|---:|---:|---:|
| bh_published_ood | +0.050168 | -0.001764 | 0.015161 |
| bh_random | +0.118147 | +0.002143 | 0.009516 |
| ncs_cluster_ood | +0.045702 | +0.000000 | 0.000000 |
| suzuki_random | +0.002409 | +0.000115 | 0.014644 |
| uspto_grouped | +0.038838 | +0.000000 | 0.000000 |

Mean R² across the five panels was 0.600138 for D+U and 0.571435 for DRFP.
Part A covers the paired MLP fits and scalar yield table.
