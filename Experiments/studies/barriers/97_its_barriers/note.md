# Request 97 mapped ITS and pooled context for barriers

The study ran 720 new MLP fits and replayed 480 archived baseline fits.
All arms use matched saved train, validation and test rows. The grouped folds
are primary. The secondary five random repeats use five folds apiece.
The new arms use the native CUDA barrier trainer on GPU 0, with train-only target scaling and
unscaled bits. The retained D and D+U fits use the workstation benchmark's
original backend. A failed archive replay triggers a fresh fit. Such rows carry
the published and refit RMSE in the score table.

The joint graph superimposes the two molecular graphs by their source atom
maps. This implementation uses SynKit to parse the molecular sides and
SynRFP's native WL with paired node and bond attributes. Atom-map numbers
are transport handles. The WL labels omit stereo. The centre variant counts
WL tokens rooted within two edges of a changed atom in the union graph.
An unchanged decoded graph yields a zero centre vector.

The ITS graph retains explicit source H atoms because folding them into
hydrogen counts can remove an atom correspondence on one side. D and D+U
retain the benchmark's original hydrogen normalization. The audit reports
map completeness both before and after ordinary explicit H folding.
On incomplete maps, the ITS channels are zero. D+ITS retains its D block.
Datasets with zero usable maps are skipped for the model comparison.

| Dataset | Rows | Complete ITS maps | No changed atom | Map source |
|---|---:|---:|---:|---|
| b97xd3 | 16365 | 16365 | 0 | author_atom_map |
| cyclo | 5269 | 5269 | 0 | author_atom_map |
| e2 | 1264 | 1264 | 0 | author_atom_map |
| e2sn2 | 3625 | 3625 | 0 | author_atom_map |
| gdb7 | 11926 | 11926 | 0 | author_atom_map |
| rdb7 | 23852 | 23852 | 0 | author_atom_map |
| rgd1 | 353984 | 353984 | 516 | author_atom_map |
| sn2 | 2361 | 2361 | 0 | author_atom_map |
| snar | 503 | 0 | 0 | archived_study40_RXNMapper_v2 |

| Prediction | Dataset | Difference in mean RMSE | Verdict |
|---|---|---:|---|
| P1 | sn2 | -1.55752 | held |
| P1 | e2sn2 | -1.13435 | held |
| P1 | snar |  | unavailable |
| P1 | rgd1 | -2.69691 | held |
| P2 | sn2 | +0.0051844 | held |
| P2 | e2sn2 | -0.0809094 | did not hold |
| P2 | snar |  | unavailable |
| P2 | rgd1 | -0.0235834 | did not hold |
| P3 | b97xd3 | -1.85561 | held |
| P3 | gdb7 | -1.97383 | held |
| P3 | rdb7 | -1.35225 | held |
| P3 | cyclo | +0.695861 | did not hold |

P3 requires at least three datasets. The observed win count is 3/4.
The predictions are evaluated on the primary full test folds. The complete-map
scores are test-only subset summaries of those same fits.

In the summary, positive percentages favor the candidate. They average the
per-partition percentage reduction relative to the comparator. Grouped SD
uses five folds. Random SD uses five fold-averaged repeat means.
Exact token-count classes use full unsketched token/count keys. Their
variance contrasts use a common complete-map roster. The full-scope counts
for D and D+U retain the complete benchmark roster.

The examples use the primary held-out predictions and stable source order
for ties. They retain up to 20 rows per direction and dataset with complete maps.
