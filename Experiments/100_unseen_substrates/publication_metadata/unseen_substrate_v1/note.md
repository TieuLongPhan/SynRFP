# Request 100 pooled context on unseen substrates

Runner commit f8c96ac2ab7ab3379de455187cee24d6116cb984. SynRFP was imported from a clean package export of 89f3fb0bfa99d6ccd2d7e5f8babd1ff472c34a36.
The curated table digest and the committed 200-reaction adapter comparison passed.
The run used 24 CPU workers. It retained the released binary labels.

**Primary result.** Unseen-substrate ROC AUC was 0.539364 for D and 0.486424 for D+U. The mean paired change was -0.052940. D+U improved 1 of 10 iteration means (two-sided Wilcoxon p = 0.00390625).

**Coverage.** 19 of 40 holdouts qualified across all 10 iterations. Eligibility required at least 100 test rows and both released outcomes after requiring both substrate SMILES strings to be absent individually from the released training set.
Eligible holdouts by iteration 0–9 were 3, 2, 2, 1, 1, 2, 2, 2, 2, 2.
Unseen rows had 25,016 successes in 52,427 test appearances (47.72%). All test rows in those holdouts had 65,063 in 148,737 (43.74%). These are pooled appearances across the resampling splits.
Applying a fresh numerical cutoff of yield > 10 would change 183 released labels in the source table.

## Request 93 replay on the same test rows

The saved test indices agree for all 40 holdouts. Request 100 uses the author's released train rows, which equal Request 93's fit-train plus validation rows. The archived forest used fit-train alone. The table pairs the radius-2 D forests on the 19 eligible holdouts. Differences are Request 100 minus Request 93. Means in this table weight each eligible holdout equally.

| Metric | Request 93 | Request 100 | Mean difference | Range of differences |
|---|---:|---:|---:|---:|
| roc_auc | 0.750408 | 0.756444 | +0.006036 | -0.011648 to +0.049724 |
| balanced_accuracy | 0.651299 | 0.654105 | +0.002806 | -0.005039 to +0.033689 |
| f1 | 0.496365 | 0.503018 | +0.006653 | -0.012064 to +0.066548 |
| average_precision | 0.719241 | 0.723367 | +0.004126 | -0.011486 to +0.035582 |

| Split | Request 93 train | Request 100 train | Request 93 AUC | Request 100 AUC | Δ AUC | Δ balanced acc. | Δ F1 | Δ AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| i0_f0 | 14940 | 16601 | 0.692728 | 0.698102 | +0.005374 | -0.002362 | -0.009674 | +0.002858 |
| i0_f2 | 20996 | 23329 | 0.860071 | 0.861636 | +0.001565 | +0.000985 | +0.002169 | -0.003070 |
| i0_f3 | 18333 | 20371 | 0.574490 | 0.624214 | +0.049724 | +0.014521 | +0.044101 | +0.035582 |
| i1_f1 | 16479 | 18310 | 0.798246 | 0.809986 | +0.011740 | +0.005772 | +0.019727 | +0.007444 |
| i1_f2 | 16615 | 18462 | 0.755365 | 0.754460 | -0.000905 | -0.001883 | -0.001507 | +0.002154 |
| i2_f1 | 17154 | 19060 | 0.764315 | 0.775685 | +0.011371 | -0.000035 | +0.000384 | +0.006673 |
| i2_f2 | 19508 | 21676 | 0.816501 | 0.817745 | +0.001244 | +0.005987 | +0.008228 | +0.003731 |
| i3_f2 | 16772 | 18636 | 0.693218 | 0.689632 | -0.003586 | -0.000227 | -0.000385 | -0.004673 |
| i4_f2 | 15451 | 17168 | 0.691564 | 0.693885 | +0.002321 | +0.002249 | +0.003992 | +0.003294 |
| i5_f1 | 17415 | 19351 | 0.677572 | 0.677644 | +0.000072 | -0.005039 | -0.012064 | -0.002890 |
| i5_f2 | 16784 | 18649 | 0.863784 | 0.866120 | +0.002335 | +0.001660 | +0.002151 | +0.003030 |
| i6_f0 | 18441 | 20491 | 0.725858 | 0.740809 | +0.014951 | +0.000843 | +0.002222 | +0.007929 |
| i6_f1 | 19379 | 21533 | 0.825073 | 0.834829 | +0.009757 | +0.000690 | +0.000860 | +0.012059 |
| i7_f1 | 17385 | 19317 | 0.733948 | 0.730879 | -0.003069 | -0.000743 | +0.003608 | -0.000919 |
| i7_f2 | 17174 | 19083 | 0.597081 | 0.596965 | -0.000116 | -0.002131 | -0.001880 | -0.001654 |
| i8_f1 | 16188 | 17987 | 0.751701 | 0.765312 | +0.013611 | +0.000421 | +0.001586 | +0.008185 |
| i8_f3 | 20339 | 22599 | 0.838225 | 0.838699 | +0.000474 | -0.001656 | -0.004946 | +0.000686 |
| i9_f0 | 17406 | 19341 | 0.750129 | 0.738482 | -0.011648 | +0.000575 | +0.001285 | -0.011486 |
| i9_f2 | 19567 | 21742 | 0.847888 | 0.857355 | +0.009467 | +0.033689 | +0.066548 | +0.009458 |
