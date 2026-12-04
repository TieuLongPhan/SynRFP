# Request 108C EnzymeMap disagreements

The saved predictions reproduce 546 D+U-only and 236 D-only reactions under the original three-seed rule. The largest group holds 8,060 of 9,631 test reactions. Group-weighted class shares average each contributing group’s within-group proportions equally for each disagreement direction and location.

| Location | D+U-only reactions | D-only reactions | Groups contributing either type |
|---|---:|---:|---:|
| inside | 500 | 207 | 1 |
| outside | 46 | 29 | 31 |

Of the 79 D-only EC 5.1.3 reactions, 79 have empty exact signed counts and 79 have an all-zero D sketch. The training split contains 310 all-zero D sketches. The export contains identifiers and subclass predictions for the 782 disagreements.
