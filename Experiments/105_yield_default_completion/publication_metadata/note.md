# Request 105 yield analyses

D+U uses WL radius two and parity, seed one, with separate 1,024-bit D and U blocks. All held-out selectors and packed feature bytes bind to Request 98.

## Distance strata

All 45 D+U predictions were regenerated with the Request 98 learner, settings, and seed. The CPU refits are compared to the published CUDA runs. The mean R² difference is +0.0082, with maximum absolute split difference 0.1614. The common-space quintile edges and test counts match Request 92 exactly.

| Dataset | Common bins with lower D+U MAE | With higher D+U MAE |
|---|---:|---:|
| ncs_bh | 5/5 | 0/5 |
| uspto_yield | 5/5 | 0/5 |

## Condition ranking

The 609 held-out pair occurrences use the released recipe, replicate, and tie rules. Classifier fits use the released success labels. Recipe outcomes follow the published observed-yield rule.

| Learner | D+U first-condition success | D first-condition success | D+U − D |
|---|---:|---:|---:|
| regression | 30.71% | 27.26% | +3.45 pp |
| MLP classifier | 26.44% | 26.11% | +0.33 pp |
| RF classifier | 24.79% | 28.24% | -3.45 pp |
