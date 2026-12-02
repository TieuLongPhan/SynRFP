"""Encode the frozen endpoint tables with the unchanged benchmark factorial helper."""
import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

HERE = Path(__file__).resolve().parent
DATA = HERE / "inputs"
ENCODER = HERE.parent / "20_focused_factorial"
sys.path.insert(0, str(ENCODER))
import encode_factorial as EF  # noqa: E402

KEEP = tuple(v for v in EF.VARIANTS if v.endswith(("-delta", "-delta_union")))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def chunk(strings):
    RDLogger.DisableLog("rdApp.*")
    arrays, ok = EF.encode_reactions(strings)
    return {k: arrays[k] for k in KEEP}, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    start = time.monotonic()
    endpoint_path = DATA / "endpoints.json"
    infos = json.loads(endpoint_path.read_text())
    reactions = {}
    inputs_sha = {p.name: sha(p) for p in (endpoint_path, DATA / "predictions.json")}
    for info in infos:
        endpoint = info["endpoint"]
        path = DATA / f"{endpoint}.parquet"
        observed = pd.read_parquet(path, columns=["rxn"])["rxn"]
        if len(observed) != info["rows"] or observed.isna().any():
            raise ValueError(f"Unexpected reaction rows in {endpoint}")
        inputs_sha[path.name] = sha(path)
        reactions[endpoint] = observed.tolist()

    # Exact repeats share one deterministic, label-free encoding. Restore each
    # endpoint's original order and multiplicity, including every failed input.
    unique = list(dict.fromkeys(x for values in reactions.values() for x in values))
    positions = {rxn: i for i, rxn in enumerate(unique)}
    batches = [unique[i:i + 64] for i in range(0, len(unique), 64)]
    combined = {k: np.empty((len(unique), 256), dtype=np.uint8) for k in KEEP}
    ok = np.empty(len(unique), dtype=bool)
    print(f"Encoding {len(unique)} distinct strings with {args.jobs} workers", flush=True)
    with Pool(args.jobs) as pool:
        for i, (features, success) in enumerate(pool.imap(chunk, batches)):
            part = slice(i * 64, i * 64 + len(success))
            for key in KEEP:
                combined[key][part] = features[key]
            ok[part] = success
            if (i + 1) % 16 == 0 or i + 1 == len(batches):
                print(f"Encoded {part.stop}/{len(unique)} distinct strings", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for endpoint, values in reactions.items():
        ix = np.array([positions[rxn] for rxn in values])
        path = args.output / f"features_{endpoint}.npz"
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, ok=ok[ix], **{k: combined[k][ix] for k in KEEP})
        os.replace(temp, path)
        outputs[endpoint] = {"rows": len(ix), "encoded": int(ok[ix].sum()), "sha256": sha(path)}
        print(endpoint, outputs[endpoint], flush=True)
    receipt = {
        "encoder_sha256": sha(ENCODER / "encode_factorial.py"),
        "driver_sha256": sha(Path(__file__)),
        "inputs_sha256": inputs_sha,
        "variants": list(KEEP),
        "outputs": outputs,
        "packages": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "rdkit")},
        "jobs": args.jobs,
        "seconds": time.monotonic() - start,
    }
    path = args.output / "ENCODING_COMPLETE.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temp, path)


if __name__ == "__main__":
    main()
