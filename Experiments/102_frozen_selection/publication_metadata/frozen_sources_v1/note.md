# Request 102A source preflight

The frozen evaluation requires eight independent sources, at least three classification and three regression endpoints, with at least 500 rows each and at least five classes for classification. The candidate inventory records available author files and exclusions. The inventory is a preflight. The source set requires a separate approval after overlap and eligibility checks.

The overlap audit covers the nine tables underlying the fourteen classification endpoints, all nine barrier tables, the four distinct source tables underlying the five yield panels, and the seven Request 94 inputs. The two classic Buchwald–Hartwig panels use the same source table. Request 94 input bytes are checked against its release receipt. The updated yield tables are checked against the Request 93 audited plan, including the complete 27,497-row cluster-holdout and 143,535-row USPTO sources.

The primary comparison strips maps and compares canonical isomeric molecular SMILES within each as-released side, preserving component multiplicity and checking reaction reversals. Additional checks compare exact precursors with the explicit middle side combined and exact reactant–product pairs ignoring the middle side. These extra overlap checks account for different conventions used in the benchmark inputs. The checks leave source roles intact. Malformed matched-profile rows are recorded as unresolved. The product element-composition screen only skips a reference row when its product cannot match either side of any candidate key. Input adapters join fields from the author tables where a reaction string is absent.

AstraZeneca ELN is part of the already benchmarked expanded Buchwald–Hartwig source. The full Rhea release has known shared provenance with ECReact. Lograte has completed SynRFP-workspace D-MPNN fits, and QuantumPioneer and EnzymeMap were analyzed in Request 74. HiTEA, EHreact, SynEPD, Rad6-RE and the phosphatase conversion panel were analyzed in Request 94. Commercial licencing or a source form prevents access to some other files. [ECReact provenance](https://www.nature.com/articles/s41467-022-28536-w), [expanded Buchwald–Hartwig provenance](https://github.com/schwallergroup/bh-hte-ood).

The public numeric targets use the authors’ reported measurements. LC area and chromatographic response ratios have their own meanings and units. Minerva's two documented Nickel Suzuki scopes use a single structural product, which also prevents product-scaffold grouping into five folds for that campaign.

The complete approved source roster and its frozen WL statistics remain pending. This preflight computes no fingerprints, mixed-label shares, resolved variance shares or fitted scores.

## Expanded audit

The first complete sweep covers nine candidate cohorts and 1,986,209 reference table rows. The 261 candidate–roster comparisons appear in `overlap_expanded.csv`. Balanced TPL contributed five unresolved reference rows whose products passed the prescreen, so the output reports observed overlap on the compared domain. The audit JSON records the individual roster byte hashes and scope.

- Full MetXBioDB matched one candidate row in USPTO50K UB and 13 in ECReact with the same released roles. Three additional rows lack complete substrate structure.
- AIChemEco had zero same-role matches. The pooled-precursor check matched one candidate row in each TPL view. The reactant–product-only check matched 236 candidate assay rows in each of USPTO50K UB and Mech. This matters for interpreting independence when datasets put agents on different sides.
- AZ ELN had two matched candidate rows after combining precursors in expanded Buchwald–Hartwig. AZ ELN is also explicitly included in that source.
- MARTS, NiCOlit, Minerva, Doyle's imidazole arylation, HTE OS Suzuki and SLAP had zero observed matches under all three comparisons. NiCOlit has five unresolved candidate reactions and SLAP has two missing LCMS response values. Minerva cannot form five spatially disjoint product-scaffold partitions from its single product.

The complete-case stage cannot be released as an eight-source frozen roster from this sweep. The author-described MetXBioDB Human Phase II cohort is being audited separately. At most one MetXBioDB cohort can be used. No external fingerprint or training job was launched.
