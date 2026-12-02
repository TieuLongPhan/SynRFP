# Request 95 post hoc random-fold rule validation

The run completed 1,260 paired-design fits using shuffled five-fold splits with outer seed(s) 0.
The primary rule predicted the observed direction on 4/7 endpoints.
The secondary classification rule predicted the observed direction on 2/4 endpoints.

| Endpoint | Metric | D | D+U | Improvement | Configurations favouring D+U | Primary prediction | Observed | Wilcoxon p |
|---|---|---:|---:|---:|---:|---|---|---:|
| synepd_reaction_name | MCC | 0.96509 | 0.96613 | +0.00105 | 10/18 | no gain | gain | 0.303795 |
| ehreact_activity | MCC | 0.48751 | 0.52280 | +0.03528 | 9/18 | gain | gain | 0.212143 |
| ehreact_system | MCC | 0.99968 | 0.99989 | +0.00022 | 4/18 | no gain | gain | 0.0678892 |
| hitea_reaction_class | MCC | 0.74457 | 0.72829 | -0.01628 | 3/18 | gain | no gain | 0.0120316 |
| rad6re_enthalpy | RMSE | 1.09123 | 1.16212 | -6.49601% | 0/18 | no gain | no gain | 7.62939e-06 |
| hitea_yield | RMSE | 16.19800 | 16.22540 | -0.16917% | 7/18 | no gain | no gain | 0.579842 |
| phosphatase_conversion | RMSE | 0.10971 | 0.10799 | +1.56360% | 14/18 | gain | gain | 0.00336456 |

This arm was requested after the scaffold-grouped results were available.
Class counts below five required the plain KFold fallback on hitea_reaction_class.
Regression uses shuffled KFold. Every frozen row is tested exactly once per repeat.
The two-sided Wilcoxon signed-rank test uses the 18 paired configuration means
for MCC or RMSE, with SciPy method auto and zero differences discarded. The
configurations share the same folds, so these p-values are exploratory.

The frozen prediction file is taken byte-for-byte from request 753ef5b619764f4a508f5b8135ecc16d2bebad47.
The prediction statistics use labels from the frozen endpoint tables. They were
fixed and verified in Request 94. This run reads that existing prediction file.
The check concerns direction on endpoints outside the main
benchmark, with shared cohorts and related targets counted as separate endpoints.
A strictly positive observed mean improvement is the prerecorded gain criterion.
The percentages in the table are relative reductions in the mean RMSE over the
matched configurations and folds. The mean of the per-configuration reductions
is also available in the summary.

D uses 2,048 signed-count bits. D+U allocates 1,024 bits to signed counts and
1,024 to pooled counts. The two variants share the prescribed total bit budget.
The original encoder was run on distinct input strings, then the original order
and multiplicity were restored. Every frozen row remains eligible for its test fold.

rad6re_enthalpy has 876 encoder refusals. These rows retain the prescribed zero fingerprints.
HiTEA yield and phosphatase conversion receive the same frozen recipe or enzyme
indicators in both modes. Regression targets are standardized using fitting rows
and transformed back before scoring. The inner validation holds out 10% of each
outer training fold at seed 42. Classification stratifies where possible, with a
fallback preserving at least one fitting example per available class. Labels
unseen in the outer training fold cannot be predicted and count as errors.

One 512-unit ReLU layer uses Adam, learning rate 0.001, weight decay 0.0001 and
batches of 256. The checkpoint with minimum validation loss is selected.
A patience of 15 epochs and minimum improvement of 0.0001 apply within the
200-epoch cap. The optimizer seed is 42 in both modes and every fold.

All features were reused from the verified Request 94 cache.
Fitting took 6380.7 seconds with 20 CPU workers.
The completion receipt records input, code and result hashes and package versions.
