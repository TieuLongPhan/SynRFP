# Request 110 release inventory

The inventory covers 86 scopes including 46 requested views and their upstream producers. Complete means a runner and result release were located for the scoped work. Partial includes workstation-only runners, incomplete legacy references and evidence available through another study. A usable score table can therefore have a partial reproducibility record.

## Retained prediction and checkpoint stores

| Artifact | Distinct files | Logical bytes | Size |
| --- | ---: | ---: | ---: |
| Predictions, probabilities and saved cluster assignments | 71,030 | 47,360,797,265 | 44.11 GiB |
| Model weights and combined resumable checkpoints | 51,541 | 202,111,560,510 | 188.23 GiB |
| Estimated compressed prediction archive | | 38,464,015,698 | 35.82 GiB |

The totals cover the listed run roots, including historical variants and some validation and calibration probabilities. Files shared by multiple inventory rows count once overall by filesystem identity. Identical copies with distinct identities contribute their own bytes. Feature caches, dataset archives, selector files and example-only exports are outside the prediction-byte total unless they are named forecast tables. Third-party archives and optimizer-only files are outside the weight-byte total. A zero in a follow-up row can reflect reuse of an upstream provider. Differently named files or unlocated stores are gaps in the file inventory.

Already-compressed formats were counted at their stored size. For plain formats, the estimate used a deterministic sample stratified by format and size, with up to eight files per stratum and at most 768 KiB sampled across three offsets in larger files. Gzip level 5 was applied in memory to 86 samples totalling 20,594,040 bytes. Each stratum's mean compressed fraction was weighted by its stored bytes. The estimate covers the inventories above. A minimal set of holdout predictions may be smaller. Format notes use sampled array headers and table schemas. Numeric arrays, row IDs, target components and full reaction strings require different disclosure checks.

## Reachability and replay gaps

- All 11 paper-pinned commits have a containing live origin branch. 0 are reachable from main at f3878df6. The old named heads exp/reproducible-benchmark, exp/barrier-grouped-cv-results, exp/context-attribution-e1, exp/target-dependence-plan, exp/enzymemap-target-dependence, exp/exact-delta-e3, exp/96-balance-effect, exp/98-continuous-default were absent at this snapshot. Full commit links identify the snapshot independently of mutable branch names.
- Requested scopes with workstation evidence and no dedicated score commit identified in this pass include 12, 16, 20, 51. The CSV identifies workstation-only runners, cached refs and live containing heads. The paper repository separately holds the 720-fit attribution sensitivity at a07cfae2, including committed BH and Suzuki split arrays.
- Exact splits usually require the source table and stable row order plus native selectors, row masks and seeds. A committed CSV of fold counts is weaker than a selector. Study 102 has a committed scaffold-fold roster and pinned external input hashes. Study E3 keeps paired gap holdouts distinct from Study E1. Three Request 78 branches supply the distance, label-map and barrier-figure outputs.
- Default/selected, factorial, barrier and architecture reference tables combine several provider stores and cohort versions. Match each fit ID to its held-out indices, targets and prediction type before claiming cell-wise replay. Rows marked unverified describe limits of this linkage audit. They remain distinct from a confirmed missing file. No new per-cell metric replay was run for this inventory.
- Preserve the five corrected task-selected cutoff/count rows from the feasibility MCC erratum and the fixed 751-reaction expert selector. Request 109 retains two private shards for all 68,075 author test rows and uses the frozen 65,946-row matched selector from Requests 29 and 85. The published Parrot checkpoint supplies one matched evaluation. The three published T5Chem seeds come from Request 85. Newly running supplements are outside this release snapshot.
- Version evidence comes from named run receipts or freeze files where available. Current installed versions appear in separate rows. Multiple versions may reflect different profiles for fitting, encoding or scoring. There are 593 unknown fields where the historic version could not be linked to the actual run. CPU and GPU inventory describes the workstation.
- The licence table includes 35 entries with a stated basis or conditional grant for redistribution, 27 needing scope verification and 1 outside the proposed deposit. Preserving original attribution and noncommercial conditions is essential. A repository software notice cannot resolve a downloaded checkpoint's licence on its own.

## Proposed deposit contents

1. Freeze a versioned code and metric manifest with full commit IDs, runner paths, model configurations, original environment receipts and validated scalar, split-level and paired-result tables.
2. Include stable row IDs, split and eligibility masks, group and seed IDs, input checksums, units, source links and attribution. Document row ordering, canonicalization and refusal handling.
3. Add the smallest permission-cleared holdout predictions needed to replay the paper's metrics. Include group assignments, threshold inputs, ranking subsets and bootstrap draws only where needed. Supply an independent read-only metric check and compare its output with the released tables.
4. Retain the raw third-party inputs, reaction strings, heavy feature arrays and weight files on the workstation while their exact source terms and release scope are resolved. Supply source URLs, hashes and rebuild scripts for those dependencies.

The work consisted of Git reachability, provenance, licence and filesystem checks. It involved no fits, inference, deletion, deposit, tag or release. Relative paths reaching a sibling worktree or local run store describe workstation evidence. A portable archive needs an explicit path and source mapping.
