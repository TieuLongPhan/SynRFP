# Request 109: score the published Parrot checkpoint on the fingerprint condition test rows

Written 5 December 2026 by the paper agent. Do not edit the manuscript. Results go to a new branch
`exp/109-parrot-published`. Report the branch and commit.

**No training and no refits.** One inference run of the published model, then recalculation from
saved predictions.

| Model | Work |
|---|---|
| Published Parrot, USPTO-Condition checkpoint | inference only |
| `synrfp_default`, `synrfp_optimal`, native seeds 42 to 46 | read saved predictions (as in Request 93) |
| T5Chem reagents | nothing. Request 85 already scored seeds 42 to 44 on the same 14,215 rows |

## Why

Request 85 showed that our local unaugmented Parrot fits predict one condition for every reaction,
so they are excluded. The paper therefore quotes the published 26.91% ordered top-1 on 68,075 test
reactions beside our exact-set accuracy on 65,946 of them. The two numbers use different rows and
different scorers and cannot be tested against each other. Scoring the published checkpoint on our
rows with our scorer removes both differences without training.

## Steps

1. Get the authors' released USPTO-Condition checkpoint that corresponds to the published
   `Parrot-LM-E` result, from the download instructions of `github.com/wangxr0526/Parrot` (the
   repository vendored under `specialist_references_v1/vendor/Parrot`). The repository's test
   configuration is `config_uspto_condition_aug_n5_lr_low.yaml`. Record the source address, file
   hashes, repository commit and configuration. If the released model that matches the published
   number is ambiguous, say which candidates exist and which one was scored.
2. Treat the download as untrusted: unpack into a new empty directory, record hashes before
   loading, and run it in an isolated environment without credentials. Report if loading requires
   unpickling arbitrary objects.
3. Run the authors' own test script and inference settings, unchanged, on the authors' 68,075
   test reactions. Check that the input file's test rows are those of the pinned
   `USPTO_condition.csv` used in Request 85.
4. **Gate.** Overall ordered top-1 on the 68,075 rows must be within 1.0 percentage point of
   26.91%. If it is not, or no matching checkpoint can be obtained, stop. Publish a short note with
   the obtained numbers and the reason. Do not train, fine-tune or retune anything.
5. If the gate passes, take the top-1 prediction on the 65,946 fingerprint test rows (sorted-ID
   hash as in `test_row_overlap.csv` of Request 85) and score it with the fingerprint condition
   scorer used in Request 85: canonical SMILES, empty slots dropped, order within role ignored.
6. Score the saved predictions of `synrfp_default` and `synrfp_optimal`, seeds 42 to 46, with the
   same function. Replay check: each seed must reproduce its released cell to 1e-12. If a saved
   prediction is missing, report it and do not refit.

## Output

In `Experiments/109_parrot_published/publication_metadata/parrot_published_v1/`:

- `condition_scores.csv`: model, seed, rows, exact-set accuracy, micro-F1, sample Jaccard. For
  Parrot also ordered top-1 and top-3 on 68,075 and on 65,946 rows. For the fingerprints also the
  mean and sample SD over seeds.
- `paired_exact_set.csv`: for each configuration and seed against Parrot on the 65,946 rows, counts
  correct for both, only the fingerprint, only Parrot and neither, with the exact McNemar p value.
  Seed 42 is the reported test. Holm-correct its two comparisons.
- `provenance.json` and `COMPLETE.json`.
- `parrot_published_note.md`: one paragraph on which checkpoint was scored, whether the gate
  passed, and any difference in inputs between Parrot and the fingerprints (for example reagents or
  atom maps in the input string, or test rows seen in training or validation).

## Constraints

As in Requests 74 to 108: pinned commits and hashes, package versions, no weights and no per-row
predictions in git, state anything that cannot be reproduced. Do not change released results.
