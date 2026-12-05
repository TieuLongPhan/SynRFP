# Request 107 replay blocked

All 35 sealed models were replayed. The published confusion counts match 30 models. The largest absolute MCC error is 0.

| Arm | Seed | Released TN, FP, FN, TP | Sealed replay TN, FP, FN, TP | Released cutoff | Replay cutoff |
|---|---:|---|---|---:|---:|
| synrfp_optimal | 0 | 305, 105, 96, 245 | 304, 106, 66, 275 | 0.53605336 | 0.43068644 |
| synrfp_optimal | 1 | 320, 90, 110, 231 | 297, 113, 76, 265 | 0.54052609 | 0.50490868 |
| synrfp_optimal | 2 | 305, 105, 101, 240 | 317, 93, 78, 263 | 0.50994509 | 0.53743893 |
| synrfp_optimal | 3 | 321, 89, 95, 246 | 312, 98, 73, 268 | 0.53572786 | 0.53313893 |
| synrfp_optimal | 4 | 297, 113, 90, 251 | 311, 99, 76, 265 | 0.47431713 | 0.50723463 |

The five task-selected rows in the frozen Study 65 export carry the same confusion counts and thresholds as the corresponding default rows. Each reported selected MCC matches the selected model replay. The sealed selected calibration receipts and confusion matrices agree with their saved expert probabilities.

The request's replay gate stopped the run before any bootstrap draws or tests. The audit lists scalar results only.
