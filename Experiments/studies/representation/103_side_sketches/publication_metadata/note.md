# Separate reactant and product sketches

## Amendment 1

No `sides` result existed before Amendment 1. The workstation stopped the
original classification job at 00:04 Vietnam time on 4 December 2026. Its
runtime contained ten completed MLP comparator replays on unbalanced
Schneider, five for D and five for D+U. The original fit records and weights
are retained in that runtime. The amended run uses a new runtime directory.

Classification replays D with the MLP and evaluates the separate-sketch arm
with the same learner. The secondary comparison uses released D+U scores
marked `released, not replayed`.

## Family results

- classification, MLP. Mean paired change -0.023935 mcc across 14 datasets. Verdict default supported.
- yield, MLP. Mean paired change -0.005202 r2 across 4 datasets. Verdict default supported.
- barriers_grouped, MLP. Mean paired change -0.591305 percent_rmse_reduction across 9 datasets. Verdict equivalent in practice.
- barriers_random, MLP. Mean paired change -1.849910 percent_rmse_reduction across 9 datasets. Verdict default supported.

Tests use paired Wilcoxon signed ranks with Holm adjustment within each family and learner. Grouped barriers and yield endpoints with five or fewer blocks have descriptive differences. Expanded Buchwald–Hartwig pairs are averaged within each of ten iterations and excluded from the yield verdict.
