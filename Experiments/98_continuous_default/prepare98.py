"""Reconstruct both WL-r2 inputs on the released yield rows and freeze their fit selectors."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORIGINAL = REPO.parent / "SynRFP"
BASE = Path.home() / ".local/share/synrfp-runs"
R93 = BASE / "request93_yield_learner_v1"
RELEASE = REPO / "Experiments/65_default_optimal/publication_metadata/default_optimal_v1"
REQUEST = "5bfa3b2559b21ebc246745ba71e085c45fc89b15"
PANELS = dict(bh_random=10, bh_published_ood=4, suzuki_random=10, ncs_cluster_ood=40, uspto_grouped=5)
PARTS = ("train", "validation", "test")
INVALID = frozenset((6872, 92907, 132781))
METHODS = ("synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")

sys.path.insert(0, str(REPO.parent / "SynRFP-yield-learner/Experiments/93_yield_learner"))
from context93 import adapters


def require(condition, description):
    if not condition:
        raise ValueError(description)


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check(path, expected):
    path = Path(path)
    require(sha(path) == expected, f"Changed pinned input {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def pack(native, before, after, bits, mode):
    values = native.fingerprint_from_tokens(before, after, sketch="parity", bits=bits,
                                            seed=1, mode=mode, bbit=2)
    return np.packbits(np.asarray(values, dtype=np.uint8))


def batch(item):
    first, left, right, exceptional = item
    B, _, boundary = adapters()
    d, du = (np.empty((len(left), 256), dtype=np.uint8) for _ in range(2))
    for i, (lhs, rhs) in enumerate(zip(left, right, strict=True)):
        graph = boundary.graph if first + i in exceptional else B._graph
        rxn = B.Reaction.from_graph(graph(lhs), graph(rhs))
        a, b = (B.TOKENIZER.tokens_graph(m, 2) for m in (rxn.reactant, rxn.product))
        d[i] = pack(B, a, b, 2048, "delta")
        du[i, :128] = pack(B, a, b, 1024, "delta")
        du[i, 128:] = pack(B, a, b, 1024, "union")
    np.testing.assert_array_equal(d[:, :128] ^ d[:, 128:], du[:, :128])
    return first, d, du


def cohort_features(root, name, source, pool):
    frame = pd.read_csv(check(source["table"], source["sha256"]), usecols=["row_id", "left", "right", "yield_pct"],
                        dtype={"row_id": str})
    require(len(frame) == source["n"] and frame.row_id.is_unique, f"Changed panel roster {name}")
    path = root / f"{name}.npz"
    proof = path.with_suffix(".json")
    if proof.is_file():
        pinned = read(proof)
        require(pinned["table_sha256"] == source["sha256"] and pinned["encoder_sha256"] == sha(__file__),
                f"Changed feature construction {name}")
        check(path, pinned["sha256"])
        return pinned
    n = len(frame)
    inputs = frame.left.to_numpy(str), frame.right.to_numpy(str)
    d, du = (np.empty((n, 256), dtype=np.uint8) for _ in range(2))
    step = 256
    literal = INVALID if name == "uspto_yield" else frozenset()
    seen = 0
    for start, a, b in pool.map(batch, ((i, inputs[0][i:i + step], inputs[1][i:i + step], literal)
                                       for i in range(0, n, step)), chunksize=1):
        require(start == seen, "Incomplete encoding row order")
        seen += len(a)
        d[start:seen], du[start:seen] = a, b
        if seen % (step * 40) == 0 or seen == n:
            print(f"{name} {seen}/{n} rows encoded", flush=True)
    require(seen == n and np.isfinite(frame.yield_pct).all(), "Incomplete feature matrix")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, D=d, DU=du, y=frame.yield_pct.to_numpy(np.float64), ids=frame.row_id.to_numpy(str))
    tmp.replace(path)
    info = dict(path=str(path), sha256=sha(path), table_sha256=source["sha256"], rows=n,
                literal_source_positions=sorted(literal), encoder_sha256=sha(__file__))
    write(proof, info)
    return info


def same_dense(packed, positions, archived):
    require(archived.shape == (len(positions), 2048), "Unexpected archived dense feature shape")
    for begin in range(0, len(positions), 1024):
        stop = begin + 1024
        np.testing.assert_array_equal(np.unpackbits(packed[positions[begin:stop]], axis=1), archived[begin:stop])


def prepared_split(source, group, released, native):
    binding = group["inputs"]["synrfp_default"]
    refs = binding["fit"]
    selector = check(refs["rows.npz"]["path"], refs["rows.npz"]["sha256"])
    if released["source_result_path"]:
        require(binding["path"] == released["source_result_path"] and
                binding["sha256"] == released["source_result_sha256"], "Different released default anchor")
    result = read(check(binding["path"], binding["sha256"]))
    artifacts = result.get("artifacts_sha256", result.get("artifacts"))
    directory = Path(refs["fit.npz"]["path"]).parent
    evidence = {}
    for name in ("job.json", "training.json"):
        entry = next((a, h) for a, h in artifacts.items() if Path(a).name == name)
        evidence[name] = sha(check(directory / name, entry[1]))
    job = read(directory / "job.json")
    training = read(directory / "training.json")
    require(training["worker_sha256"] == native and training["job_sha256"] == evidence["job.json"],
            "Released model recipe differs")
    y = source["y"]
    with np.load(selector, allow_pickle=False) as z:
        a, v, t = (z[k] for k in PARTS)
        if "test_row_ids" in z:
            np.testing.assert_array_equal(z["test_row_ids"].astype(str), source["ids"][t])
    require([len(a), len(v), len(t)] == [group[k] for k in ("ntrain", "nval", "ntest")] and
            len(np.unique(np.r_[a, v, t])) == len(a) + len(v) + len(t) and
            all(ix.min() >= 0 and ix.max() < len(y) for ix in (a, v, t)), "Released partition mismatch")
    mean, scale = float(y[a].mean()), float(y[a].std())
    scale = 1.0 if scale < 1e-12 else scale
    with np.load(check(refs["preprocessing.npz"]["path"], refs["preprocessing.npz"]["sha256"]),
                 allow_pickle=False) as z:
        expected = float(z["target_mean"]), float(z["target_scale"])
        require(np.allclose(expected, (mean, scale), rtol=0, atol=1e-12) and
                not z["feature_mean"].any() and (z["feature_scale"] == 1).all(), "Released preprocessing differs")
    mean, scale = expected
    # Replay the original D inputs, including the target standardization, in their original row order.
    with np.load(check(refs["fit.npz"]["path"], refs["fit.npz"]["sha256"]), allow_pickle=False) as z:
        same_dense(source["D"], a, z["X_train"])
        same_dense(source["D"], v, z["X_val"])
        np.testing.assert_array_equal(z["y_train"], ((y[a] - mean) / scale).astype(np.float32))
        np.testing.assert_array_equal(z["y_val"], ((y[v] - mean) / scale).astype(np.float32))
    same_dense(source["D"], t, np.load(check(refs["test.npy"]["path"], refs["test.npy"]["sha256"]),
                                       allow_pickle=False, mmap_mode="r"))
    return dict(panel=group["panel"], dataset=group["dataset"], split=group["split"], selector=str(selector),
                selector_sha256=sha(selector), released_split_sha256=released["split_sha256"], original_fit=refs, original_job_sha256=evidence["job.json"],
                original_fit_receipt_sha256=evidence["training.json"], params=job["params"],
                original_train_seconds=training["seconds"], native_torch_version=training["torch_version"],
                target_mean=mean, target_scale=scale, released_r2=float(released["r2"]),
                released_metrics=binding["metrics"], n_train=len(a), n_validation=len(v), n_test=len(t))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--jobs", type=int, required=True)
    args = p.parse_args()
    start = monotonic()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU feature generation requires hidden CUDA")
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    archive_hash = (R93 / "PLAN.sha256").read_text().split()[0]
    historical = read(check(R93 / "PLAN.json", archive_hash))
    release = check(RELEASE / "yield/cells.csv", historical["release_table_sha256"])
    table = pd.read_csv(release, keep_default_na=False, low_memory=False)
    original = {(r["dataset"], r["split"]): r for r in table[table.method == "synrfp_default"].to_dict("records")}
    require(len(original) == 69 and set(METHODS).issubset(table.method), "Published yield grid differs")
    native = ORIGINAL / "Experiments/13_yield/continuous_mlp.py"
    _, _, boundary = adapters()
    sources = {str(s): sha(s) for s in (native, ORIGINAL / "Experiments/13_yield/bh_features.py",
                                       ORIGINAL / "Experiments/57_uspto_fullrow_input/inputs.py",
                                       Path(boundary.__file__), Path(sys.modules["context93"].__file__))}
    splits, arrays = [], {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for dataset, source in historical["sources"].items():
            arrays[dataset] = summary = cohort_features(root, dataset, source, pool)
            with np.load(check(summary["path"], summary["sha256"]), allow_pickle=False) as packed:
                values = {k: packed[k] for k in ("D", "y", "ids")}
            for group in (g for g in historical["groups"] if g["dataset"] == dataset):
                splits.append(prepared_split(values, group, original[(dataset, group["split"])], sources[str(native)]))
            print(f"{dataset} released D train/validation/test arrays replay byte for byte", flush=True)
    require(Counter(r["panel"] for r in splits) == PANELS, "Unexpected 69-split roster")
    plan = dict(schema="synrfp98-mlp-v1", request_commit=REQUEST, archive93_plan_sha256=archive_hash,
                released_table_sha256=sha(release), source_sha256=sources, features=arrays, splits=splits,
                preparation_seconds=monotonic() - start,
                packages={p: version(p) for p in ("numpy", "pandas", "scikit-learn", "synkit", "rdkit")})
    write(root / "PLAN.json", plan)
    print(f"Frozen {len(splits)} paired splits in {plan['preparation_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
