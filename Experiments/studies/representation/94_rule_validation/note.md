# Request 94 out-of-sample rule validation

The run completed 1,260 paired-design fits using one unshuffled five-fold GroupKFold.
The primary rule predicted the observed direction on 2/7 endpoints.
The secondary classification rule predicted the observed direction on 2/4 endpoints.

| Endpoint | Metric | D | D+U | Improvement | Configurations favouring D+U | Primary prediction | Observed |
|---|---|---:|---:|---:|---:|---|---|
| synepd_reaction_name | MCC | 0.94401 | 0.94598 | +0.00197 | 12/18 | no gain | gain |
| ehreact_activity | MCC | 0.19283 | 0.19753 | +0.00471 | 9/18 | gain | gain |
| ehreact_system | MCC | 0.92313 | 0.92469 | +0.00155 | 7/18 | no gain | gain |
| hitea_reaction_class | MCC | 0.61512 | 0.56355 | -0.05157 | 1/18 | gain | no gain |
| rad6re_enthalpy | RMSE | 1.19108 | 1.28495 | -7.88051% | 0/18 | no gain | no gain |
| hitea_yield | RMSE | 25.65038 | 25.05392 | +2.32533% | 17/18 | no gain | gain |
| phosphatase_conversion | RMSE | 0.11408 | 0.11565 | -1.38306% | 3/18 | gain | no gain |

The frozen prediction file is taken byte-for-byte from request 753ef5b619764f4a508f5b8135ecc16d2bebad47.
The prediction statistics use labels from the frozen endpoint tables. They were
fixed before fitting and independently reproduced with full token tuple equality.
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

Encoding took 54.7 seconds with 18 CPU workers.
Fitting took 6379.5 seconds with 20 CPU workers.
The completion receipt records input, code and result hashes and package versions.
