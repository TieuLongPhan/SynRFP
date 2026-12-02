"""Out-of-sample test, step 3a: encode every endpoint with the benchmark's factorial code
(Experiments/20_focused_factorial/encode_factorial.py, SynRFP 55181ba9). Keeps the 18 matched D and D+U
variants (3 tokenizers x 2 radii x 3 sketches, 2,048 bits). Rows that fail to parse stay as zero rows."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SYN = Path("/home/lolo/Documents/TACsy/SynEco/SynRFP")
sys.path[:0] = [str(SYN), str(SYN / "Experiments"), str(SYN / "Experiments/20_focused_factorial")]
import encode_factorial as EF  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data/rule_validation"
KEEP = [v for v in EF.VARIANTS if v.endswith("-delta") or v.endswith("-delta_union")]


def chunk(strings):
    arr, ok = EF.encode_reactions(strings)
    return {k: arr[k] for k in KEEP}, ok


if __name__ == "__main__":
    for info in json.load(open(DATA / "endpoints.json")):
        name = info["endpoint"]
        rx = list(pd.read_parquet(DATA / f"{name}.parquet").rxn)
        parts = [rx[i:i + 250] for i in range(0, len(rx), 250)]
        with Pool(18) as pool:
            res = pool.map(chunk, parts)
        out = {k: np.concatenate([r[0][k] for r in res]) for k in KEEP}
        out["ok"] = np.concatenate([r[1] for r in res])
        np.savez_compressed(DATA / f"features_{name}.npz", **out)
        print(name, len(rx), out["ok"].mean().round(3), flush=True)
