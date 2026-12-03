# Request 103 workstation execution

The coordinator waits for both the Request 101G and Request 102A publication
receipts and verifies the corresponding remote commits before admitting fits.
Amendment 1 publishes each family separately in this order. Classification,
yield, grouped barriers, and random-fold barriers. Published results are scalar CSVs and provenance on
`exp/103-side-sketches`.

The user subsequently authorized starting classification during Request 102A.
The workstation uses the capped `--overlap-classification` mode for this
execution. It verifies the published Request 101G receipt first, grants three
CPU equivalents to classification, and reserves storage for the outstanding
Request 102A checkpoints. It records this dispatch in
`CLASSIFICATION_ADMITTED.json`. The coordinator grants the normal CPU quota
after the Request 102A publication is verified. Yield and barriers still
follow the verified publication of both prior requests.

Classification uses the saved Study 65 25-way splits with the MLP.
It checks both released encodings against the exact source rows before writing
the two side sketches. The 293 original placeholder rows stay in the matched
cohorts. The TPL balanced replay uses the three restored rows and the corrected
native refusal counts. The D score is reused per dataset if its frozen
first-repeat MCC check passes. The secondary D+U comparison uses the published
scores marked `released, not replayed`. The classification release has 1,050
score rows and 28 comparator ledger rows, including 70 actual D replay fits.
Yield and barrier runners keep both comparator replays with their released
selectors and tolerances.

Run the coordinator from this isolated worktree using the `synprop` Python
environment and an existing local filesystem for the runtime directory.
The native `synrfp` environment handles graph encoding. The workstation queue
uses CPU initially and retains the completed models locally. Its capacity checks
keep 40 GiB free on the artifact filesystem. After an interruption, restart
with the same runtime directory and worker revision to reuse completed work.

```bash
python Experiments/103_side_sketches/coordinate.py \
  --runtime /var/tmp/synrfp-labhhc4-storage/runs/request103_side_sketches_amendment1_v1 \
  --jobs 20
```
