# Barriers without identity substitutions

The same 636 identities occur in both SN2 and E2/SN2. Their atom-map-free constitutions match across sides after erasing configurational annotations, and their exact signed WL radius-2 vectors are empty. The removal leaves 1,725 SN2 and 2,989 E2/SN2 records. The replays match the original published D and D+U sketches row by row before filtering. In both restricted cohorts, D and D+U induce the same exact classes, so the raw and degrees-of-freedom-adjusted variance reductions are zero.

A diagnostic holds the original nine RMSE gains fixed and replaces the two variance shares. This gives raw Spearman ρ = −0.148 (exact permutation p = 0.703), and adjusted ρ = −0.252 (p = 0.509) over all 362,880 permutations.

All 360 restricted fits use the original 18 configurations, both arms and five original grouped splits. We applied the same exclusion mask to training, validation and test. The restricted refits use the verified CPU implementation of the original MLP, while the archived full-cohort fits used CUDA.

| Dataset | D RMSE | D+U RMSE | RMSE reduction | Original published reduction |
|---|---:|---:|---:|---:|
| SN2 | 4.9428 | 4.5894 | 7.15% | 27.33% |
| E2/SN2 | 5.6625 | 5.5138 | 2.63% | 15.42% |

Using the new restricted RMSE gains for these two cohorts, the nine-dataset correlation is ρ = 0.174 with exact permutation p = 0.652 for the raw shares, and ρ = 0.017 with p = 0.972 for the degrees-of-freedom-adjusted shares. The other seven variance and gain rows come from the frozen Request 78 archive.
