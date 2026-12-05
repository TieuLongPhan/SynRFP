# Request 100: pooled context on substrates absent from training

Written 3 December 2026 by the paper agent. Do not edit the manuscript. Report the branch and commit.
Results go to a new branch `exp/100-unseen-substrates`.

## Why

The Supplementary Information claims that pooled context helps yield-related prediction most on chemistry
unlike the training set. Neves et al. (doi 10.1038/s43588-026-01017-6) score reaction success only on test
reactions whose substrates are absent from training. This request applies that filter to the signed delta
D and the default D+U. Nothing else is in scope.

## Task

Run `run100.py` as committed, with SynRFP imported from a clean export of commit
89f3fb0bfa99d6ccd2d7e5f8babd1ff472c34a36 (request 93) and the curated table with SHA-256
247473787c33fb22ee48a4177593188f2a2c6ef140756566fe4610fee89ba333:

    PYTHONPATH=<clean export> OMP_NUM_THREADS=1 python run100.py <table.csv> --jobs <cores>

The script fits random forests for D and D+U on the released training rows of the 40 cluster holdouts and
scores the released test rows, both all of them and those whose aryl halide and amine are both absent from
training.

## Rule, fixed before any result was seen

A holdout is scored only if at least 100 unseen-substrate reactions remain with both outcomes. Eligible
holdouts are averaged within each of the ten iterations. D+U is compared with D over iterations with a
Wilcoxon signed-rank test. ROC AUC on the unseen-substrate rows is the single primary comparison. Balanced
accuracy, F1, average precision and all test rows are secondary. Do not change the rule after seeing
results.

## Checks

- The script asserts that its component adapter matches the public encoder on 200 reactions.
- Compare the D scores on all test rows with the archived radius-2 D forest of request 93 on the same
  holdouts and report the differences. Request 93 fitted on fit-train rows without the validation rows, so
  small differences are expected.
- Report how many holdouts and iterations were eligible, and the share of successful reactions.

## Outputs (publication_metadata/unseen_substrate_v1)

`cells.csv`, `tests.csv`, `COMPLETE.json` and a short `note.md` with the checks and anything unusual. No
weights, features or prediction arrays.

## Constraints

Same as requests 74 to 99: pinned commits and hashes, no change to existing results.
