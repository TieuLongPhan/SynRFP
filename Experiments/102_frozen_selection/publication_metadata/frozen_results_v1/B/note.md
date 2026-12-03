# Separate reactant and product parity sketches

The comparator uses two equal 1,024-bit parity sketches with the original seed and WL radius 2. Each sketch uses the token support of its own side. Before compression, the paired side counts contain the same information as full signed and pooled counts, since the side counts are (U−D)/2 and (U+D)/2.

The two matched screens use the same E1 five grouped folds, placement S, and recipe indicators as D+U. D+U minus concatenated sides is +0.0182 R² on Buchwald–Hartwig (paired 95% interval −0.0332 to +0.0740) and +0.0106 on Suzuki (−0.1065 to +0.1161). The shared driver is in the [Request 101 result branch](https://github.com/TieuLongPhan/SynRFP/blob/5fc14b64/Experiments/101_review_controls/yield_comparators.py).

## Expanded Buchwald–Hartwig

On the 40 released holdouts from 27,497 reactions, mean R² was 0.3702 for D+U and 0.3932 for concatenated sides. The difference was -0.0231, with paired Wilcoxon p = 0.0097656 over ten iteration means. The arms used the same CPU MLP, training budget, and matched train, validation and test partitions. All 80 scores were replayed from saved held-out predictions.
