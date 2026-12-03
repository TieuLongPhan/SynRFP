# Request 102A frozen external source list

Eight cohorts meet the source criteria and can form the specified folds. The list includes 27,618 labeled rows from three classification and five regression sources. The source roster, row counts, input hashes and scaffold folds at commit `a723a922532822fb0a07c82320aed023b335046c` are confirmed. Selection used author provenance, overlap, row and class counts, and the feasibility of the specified scaffold folds. No fingerprint, mixed-label share, resolved variance share or fitted score was computed. The eligible-source manifest pins the raw author files and derived local inputs.

| Collection | Released target | Labeled rows | Classes | Scaffold groups |
| --- | --- | ---: | ---: | ---: |
| MARTS v1.5 | Reaction type | 3,395 | 18 | 610 |
| MetXBioDB Human Phase II | Reaction type | 614 | 42 | 358 |
| NiCOlit Research Article ORD rows | Mechanism | 1,813 | 12 | 207 |
| ChemLex acid–amine coupling | Conversion (%) | 11,669 | | 5,475 |
| Doyle imidazole arylation | Yield (%) | 1,536 | | 35 |
| HTE OS Suzuki | Product LC area (%) | 3,426 | | 7 |
| Asymmetric Mannich compilation | Enantiomeric excess (%) | 4,015 | | 442 |
| SLAP Data S1 | LCMS product to internal standard ratio | 1,150 | | 242 |

The 29 distinct reference tables cover all 14 classification endpoints, all nine barrier datasets, the five yield panels and seven Request 94 endpoints. There are 1,986,209 reference rows. The classic Buchwald–Hartwig panels share one input table. The audit checks Request 94 against its publication receipt and the updated yield inputs against the audited Request 93 plan, including the 27,497-row cluster holdouts and 143,535-row USPTO panel.

The primary overlap check removes atom maps and compares canonical isomeric SMILES within each released side. It retains component multiplicity and tests both reaction directions. Pooled precursors and reactant–product pairs provide two additional checks across differing middle-field conventions. The 232 selected source–reference comparisons yielded zero matches under all three checks. For reference rows with an unreadable part and potentially matching product or precursor composition, the separate bound uses element composition and exact identity of readable parts. All 48 selected candidate–reference bound comparisons and 145 analogous NiCOlit candidate-refusal bounds excluded overlap. The released representation is preserved in the local cohort tables.

The primary WL analysis adds the released middle field to the reactant side for NiCOlit, ChemLex, Doyle imidazole arylation, HTE OS Suzuki and the Mannich compilation. The sensitivity analysis adds that same field to both sides, where its counts cancel from signed delta. Both analyses use the confirmed rows, hashes and fold selectors. MARTS, MetXBioDB Human Phase II and SLAP have no explicit middle-field entries.

- NiCOlit includes the author ORD cohort with matched row IDs and `Mechanism` from the primary table. Four legacy isolated metal components in the middle field and one explicit five-coordinate aluminium precursor fail strict RDKit sanitization. Their released equations and labels stay in the cohort. The manifest records their strict refusal positions and identifies the literal precursor for separately validated counting.
- The full MetXBioDB release matched one candidate row in USPTO50K UB and 13 in ECReact. The authors describe the Human Phase II cohort separately, and that complete 614-row cohort has zero overlap. It is the sole endpoint from the collection.
- SLAP Data S1 contains 1,152 raw rows. Positions 948 and 1044, zero-based, have no measured LCMS outcome. The other 1,150 rows form the published measured endpoint. The audit checked all 1,152 structures. The dataset files and row positions are retained.
- The Mannich catalyst SMILES are used as released. Solvent and additive names and separately stored catalyst axial configuration remain author metadata. Replicated assays and condition variants remain separate rows across the selected sources; the manifest also gives the distinct counts for full structural equations and reactant–product pairs.

The selector audit verifies 25 outer folds and 125 inner folds per source with the Request 94 learner's split setup. It chooses the largest product component by heavy atom count, with map-free canonical SMILES to break a tie. It clears stereochemistry for scaffold assignment and uses the canonical product for acyclic molecules with an empty Murcko scaffold. HTE OS has seven groups and retains at least five in each outer training pool. Test labels absent from that fold's fitted training partition occur in 41 of 150 MARTS, 3 of 150 NiCOlit and 147 of 150 Human Phase II splits. These are part of the grouped task and remain in the evaluation. Every classification test fold has more than one observed class.

The candidate register records why the other sources were excluded or held in reserve. For example, AIChemEco had no exact matches with separated roles, but one candidate row matched each TPL view after pooling precursors and 236 assay rows matched the reactant–product representation in USPTO50K UB and Mech. Minerva's released nickel Suzuki scope uses the same product across all 864 assays and cannot make the requested scaffold folds. AZ ELN is already included in the expanded Buchwald–Hartwig panel. Rhea is a documented ECReact source. [ECReact provenance](https://www.nature.com/articles/s41467-022-28536-w), [expanded Buchwald–Hartwig provenance](https://github.com/schwallergroup/bh-hte-ood).

The local input tables contain the exact released reaction as assembled from the identified source fields, the published target, and a zero-based row position in the source adapter's original cohort sequence. `freeze_sources.py` reconstructs those tables from the author files and verifies the pinned hashes and scalar evidence. Pass `--confirmed-source-commit a723a922532822fb0a07c82320aed023b335046c` and a new output path to reproduce this amended manifest. Raw datasets and row-level tables stay off Git. The frozen source statistics and the external fits follow the amended placement policy.
