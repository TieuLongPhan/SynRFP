# SNAr cohorts

| Cohort | Rows | Exact signed WL radius-2 vectors | Parity-folded vectors, 2,048 bits |
|---|---:|---:|---:|
| Historical mapped Heid release | 443 | 221 | 221 |
| Current SynRXN benchmark | 503 | 237 | 237 |

The author source contains 518 observations. SynRXN keeps all 503 with experimental activation energies, in the original order. This includes 446 marked modelled, 48 marked not modelled, six marked failed, and three marked removed. The other 15 have missing barriers. [Jorner et al.](https://pubs.rsc.org/en/content/articlehtml/2021/sc/d0sc04896h), [pinned SynRXN data](https://raw.githubusercontent.com/TieuLongPhan/SynRXN/e7c03766bd6a405da468e281d922cf1beccdd56a/Data/property/snar.csv.gz)

The author's 443 modeling cases use 440 individual observations and average three pairs measured under identical reaction, solvent and temperature conditions. The Heid–Green archive matches all 443 by experimental activation energy, computed transition-state barrier and five solvent descriptors. Its mapped equations include leaving-group coproducts absent from the current benchmark, so canonical equality of the full released equations does not establish this crosswalk. [Jorner source files](https://pmc-oa-opendata.s3.amazonaws.com/PMC9528810.1/SC-012-D0SC04896H-s002.zip), [pinned Heid–Green archive](https://raw.githubusercontent.com/hesther/reactiondatabase/74094e26f42538ea7b7139e4db20abf80e5f0b38/data_splits/snar.tar.gz)
