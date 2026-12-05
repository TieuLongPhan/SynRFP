# Request 110: inventory of what the paper release needs

Written 5 December 2026 by the paper agent. Do not edit the manuscript. Results go to a new branch
`exp/110-release-inventory`. Report the branch and commit.

**Inventory only.** No fits, no inference, no deletion, no large uploads, no Zenodo deposit and no
release or tag. Commit only the small text and CSV files listed under Output. Never commit
predictions, checkpoints, feature arrays, credentials or `.env` files.

## Why

The paper needs a public record that lets a reader check its numbers. Before anything is packaged we
need to know what exists, where it is, how large it is, whether it may be redistributed and what is
missing.

## Scope

Experiments cited by the manuscript sources or figure scripts:
05, 07, 12, 13, 14, 16, 19, 20, 22, 23, 24, 35, 37, 47, 48, 51, 56, 57, 65, 72, 73, 74 (both
`74_context_dependence` and `74_delta_ceiling`), 75, 78, 86, 88, 89, 90, 91, 92, 93, 96, 97, 98,
99, 100, 101, 102, 103, 105, 106, 107, 108 and 109. Add any other experiment whose results feed
these, and say so. For a number with no directory, report where its results are.

Pinned commits that the paper scripts read:
`37cc5e64`, `445dcf51`, `55181ba9`, `5c27f7d9`, `654968ec`, `832e1588`, `84476f87`, `b1f51d16`,
`e2712ad3`, `535e9135`, `d361eb98`.

## Questions, per experiment

1. **Code and scores.** Which commit and branch hold the runner and the split-level scores? Is
   anything on the workstation uncommitted, untracked or only on a local branch? List the paths.
2. **Pinned commits.** For each commit above, which pushed branches contain it, and is it reachable
   from `main`? Do not merge anything.
3. **Environment.** Exact Python, NumPy, scikit-learn, PyTorch, CUDA, RDKit, SynKit, SynRFP, DRFP
   and other model package versions, read from run records or from the environment that ran the
   fits. Mark each value as recorded at run time or read from the environment today. Give CPU and
   GPU models. If a version cannot be established, write `unknown`.
4. **Splits and seeds.** Where are the split assignments and seeds? Can each split be rebuilt from
   committed files alone? If not, what is missing?
5. **Row-level predictions.** Number of files, total size, format, whether they contain reaction
   strings or only row identifiers, and whether every cell in the released score tables can be
   recomputed from them.
6. **Checkpoints and fitted models.** Number of files and total size only.
7. **Redistribution.** For each input dataset, the stated licence or terms and the address where
   they are stated. List data that may not be redistributed, or whose terms are unclear. Include
   third-party model weights such as the Parrot checkpoint.
8. **Gaps.** Results quoted by a release whose predictions, splits or code can no longer be found.

## Output

In `Experiments/110_release_inventory/publication_metadata/inventory_v1/`:

- `experiments.csv`: experiment, runner commit, scores commit, branch, uncommitted paths, split
  source, prediction files, prediction bytes, checkpoint files, checkpoint bytes, status
  (complete, partial or missing).
- `commits.csv`: pinned commit, containing branches, reachable from `main`.
- `environments.csv`: experiment, package or hardware, version, source (run record, environment
  today or unknown).
- `licences.csv`: dataset or weights, used by, licence or terms, address, may redistribute (yes, no
  or unclear).
- `inventory_note.md`: totals of prediction and checkpoint bytes, an estimate of the compressed
  size of the predictions (state how it was estimated, for example by compressing a sample in a
  temporary directory), the gaps, and a proposed list of what to deposit.
- `COMPLETE.json`.

Use paths relative to the repository root. Remove user names, host names and tokens from every file.
