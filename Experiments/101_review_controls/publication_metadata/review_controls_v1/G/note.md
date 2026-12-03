# Role-aware Morgan comparator

We used Mirji et al.'s released descriptor, as allowed by Part G. It includes six 2,048-value count blocks and six scalar features. The count blocks use radius 2, chirality, clipping at 50 and per-molecule log1p. The author code is pinned at 60a1f5009d7e842b32ed5ce74270b6cdf0b77468. Test reactions with multiple components, charged molecules, stereochemistry and repeated molecules match the author implementation exactly. [Preprint](https://arxiv.org/abs/2609.22167), [pinned author code](https://github.com/chinmaymirji/morgan-fp-yield-prediction/tree/60a1f5009d7e842b32ed5ce74270b6cdf0b77468)

The E1 inputs use placement S for both representations, with the same separate recipe indicators. We retain all five original grouped folds for each screen and reuse the released held-out D+U predictions after replaying the published scores. D+U minus Morgan is +0.0377 R² on Buchwald–Hartwig (95% interval −0.0138 to +0.1048) and +0.0608 on Suzuki (−0.0080 to +0.1326).

## Expanded Buchwald–Hartwig

The two arms share the original 40 holdouts on 27,497 rows and the Request 98 MLP settings. The CPU comparison gives mean R² 0.3702 for D+U and 0.3291 for the comparator. The paired difference is +0.0410, with Wilcoxon p = 0.0019531 over the ten iteration means. All held-out scores were independently recomputed from the archived predictions.
