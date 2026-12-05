# Workspace cleanup

## Task-based directory layout

Study folders moved under `studies/`, the scalar publication packages moved under
`releases/` and input and workstation support moved under `support/`. Their
contents preserve the numbered study identities and release receipts. Use the
original paths at commit `55eeb178` for historical workstation commands.

## Production study cleanup

The task index in [README.md](README.md) follows the manuscript's seven
benchmark tasks and lists shared sources and follow-up studies. The pre-cleanup
[production snapshot](https://github.com/TieuLongPhan/SynRFP/tree/fa8de94859372f9c21453131d053c8a418bfb946/Experiments)
preserves every removed tracked file at its original path.

| Removed from the production tree | Reason |
| --- | --- |
| `04_factorial`, `03_classification/results/factorial`, `09_report` and `11_interpretation` | Historical 162-design comparison and its standalone reports. The paper uses the corrected 72-design release and the analysis under `paper/`. |
| `06_retrieval` | Standalone legacy retrieval benchmark for scores outside the final paper. Study 12 still supplies its validation tools. |
| Classification pilot and tuning outputs and runners under `03_classification` | Exploratory cost, architecture and SynTemp R2 searches outside the released learner recipe. The benchmark cells and shared classifier and GPU worker remain available. |
| Early clustering follow-ups under `05_clustering` | Exploratory subsampling, order, width and resolution studies. The retained clustering runner and the Git-pinned fixed-threshold reference cover the original clustering protocol. |
| `95_rule_validation_random` | Post hoc shuffled-fold pilot. The recording figure uses the frozen scaffold-grouped comparison and its training-fold replay. Study 94 supplies the shared fitter for study 96. |
| `run_all.sh`, `RUN_LOG.md` and `exp.md` | Historical aggregate training launcher, run log and protocol notes for the retired pipeline. |

Ignored caches, local datasets and workstation run stores were outside this
cleanup. The study 21 and 31 artifacts remain alongside their historical
release manifests.

## October 2026 workspace cleanup

The generated experiment outputs were cleaned on 2026-10-01 after the
benchmark and factorial runs completed.

Kept:

- raw inputs and dataset metadata under `Experiments/data/` and
  `Experiments/01_data/results/`;
- per-cell classification results and compact prediction artifacts needed to
  reproduce the reported tables;
- clustering, robustness, reaction-center, enzyme-activity, interpretation,
  ANOVA, and report outputs;
- analysis notes, run summaries, and protocol/audit reports.

Removed:

- the rebuildable `Experiments/work/` cache (feature matrices, tables,
  canonical arrays, and downloaded intermediate data; about 27.5 GB);
- stale queue locks, PID files, process-ID lists, Python bytecode caches, and
  `.pytest_cache/`.

No standalone checkpoint files were present in the repository. MLP pilot split
archives did contain initialized layer coefficients alongside split metadata;
those archives and their large local feature inputs remain on disk and are
excluded from version control. The `Experiments/.gitignore` rules explicitly
exclude these local pilot artifacts, common checkpoint formats, and
`weights/` or `checkpoints/` directories so trained or initialized model
weights stay local.
