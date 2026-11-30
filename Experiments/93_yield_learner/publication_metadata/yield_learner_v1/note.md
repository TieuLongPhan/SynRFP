# Request 93 yield learner comparison

The study fits 621 random-forest regressors on the 69 released
split instances, including five publication- and duplicate-grouped USPTO folds.
The seven benchmark representations reuse the original saved standardized train
matrices and test matrices. Both context variants use the same held-out selectors.
The USPTO D and D+U caches were built in the existing literal-input profile since
the full-row variants were unavailable. All 143,535 archived D+S vectors were
replayed to verify the profile. The old USPTO input refusals use the same three
row-specific literal graph adapters.

The forest uses 500 trees, square-root feature sampling, minimum leaf size one,
and seed 42. There was no test-set tuning. XGBoost was excluded per the project
decision. The seven-representation ranking uses mean R² and Kendall's tau against
the released MLP ranks. The matched MLP construction contrasts are published
where the archived D and D+U selectors match this cohort. Their comparison scope
is explicit in the context table.

The study fits 320 success classifiers on the exact expanded
Buchwald–Hartwig fit-train and validation selectors. The forest classifier uses
balanced class weights. The CPU MLP retains the 512-unit ReLU architecture and
original optimizer and checkpoint-selection settings, with sigmoid output and
binary cross-entropy on the author labels. On this source, 183
released labels differ from applying yield >10 to the continuous value.
ROC AUC and balanced accuracy use the released binary labels. A 0.5 cutoff
applies to probabilities, and yield-mean controls use yield >10.

The condition ranking uses the same 609 pair-by-holdout instances, recipe
replicate averaging and stable recipe tie order as Request 92. A top-ranked recipe
succeeds when its observed mean yield exceeds 10%. Per-recipe baselines use
fit-train recipes and use the respective fit-train global mean for unseen recipes.
The classifier table includes pooled test occurrences and split mean and SD.
Repeated test occurrences do not represent independent observations.

The run used 20 CPU workers on the AMD Ryzen Threadripper 7970X 32-Cores for
3.12 fit wall-clock hours. Model files are
retained locally. Package versions, row bindings and code hashes are in the
completion manifest.

## Part D. Paired single-test comparisons

The archived predictions reproduce the released task scores for all 105
models on the original ordered test rows. The analyses use the fixed FREA
expert test (751 reactions, training seeds 0–4), the native reagent test
(14,215 reactions, seeds 42–46) and the native condition test (65,946
reactions, seeds 42–46). The two SynRFP configurations are compared with
each of the five other fingerprints. Higher deltas favour SynRFP. The
runner uses saved predictions and performs no model fits.

Feasibility uses paired DeLong tests for AUROC and exact two-sided McNemar
tests for correctness at each model's archived calibration threshold. The
selected-model thresholds come from the native decision receipts because
the scalar release carries over the default thresholds in those rows.
The five seeds reuse the same expert reactions. Median seed p-values are
descriptive summaries.

Reagent and condition tests resample reactions jointly across models with
2,000 replacement draws (seed 0). Micro-F1 includes reference components
outside the fitted vocabulary as false negatives. The table gives the
observed micro-F1 difference, the mean of the bootstrap differences and
the unadjusted 95% percentile interval. The two-sided bootstrap p-value
counts centred draws at least as extreme as the observed difference and
adds one to both the count and the number of draws. Holm correction
covers the seed-level tests within each task (100 feasibility, 50 reagent
and 50 condition). With 2,000 draws, the smallest raw bootstrap p-value
is 1/2,001. The table retains that resolution.

At Holm-adjusted p < 0.05, SynRFP has higher AUROC in 41 of 50 expert
comparisons and higher thresholded accuracy in 30 of 50. It has higher
micro-F1 in 44 of 50 reagent comparisons and all 50 condition comparisons.
The other six reagent comparisons favour the baseline and also meet the
adjusted threshold. The counts describe comparisons on the fixed test
sets, with repeated seeds and shared reactions.

See `paired_tests_single_test.csv` for seed-level results and 20
feasibility median summaries. `PAIRED_TESTS_COMPLETE.json` records the
request commit, input and output hashes, runtime and package versions.
