"""Fit the admitted ITS arms with the published native CUDA trainers."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from encode97 import HERE, NEW_ARMS, REQUEST, digest, read, require, write
from fit97 import result_path
from plan97 import PHASES, read_selectors, score

ORIGINAL = HERE.parents[1].parent / "SynRFP"
LEASE = ORIGINAL / "Experiments/12_validation/runs/gpu_0.lock"
LEASE_ID = (66305, 16267087)
NATIVE = {
    "continuous13": ("13_yield/continuous_mlp.py", "3f8c326fb324d593527980ea5d4786c03ade61f826ee8603d5fadb6b45ca7b7c"),
    "property15": ("15_properties/property_mlp.py", "90b422f46342b71edec20ece3248b1b2a380460939d81f0cd55c18e1519c5cf0"),
}


def native_driver(recipe):
    relative, approved = NATIVE[recipe]
    path = ORIGINAL / "Experiments" / relative
    require(digest(path) == approved, f"Native source changed {path}")
    source = path.read_text()
    if recipe == "continuous13":
        changes = [("if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':",
                    "if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':"),
                   ("Only physical GPU1 is authorized for this queue", "Only physical GPU0 is authorized for this queue"),
                   ("'physical_gpu': 1,", "'physical_gpu': 0,")]
        for before, after in changes:
            require(source.count(before) == 1, "Archived CUDA guard changed")
            source = source.replace(before, after)
    scope = {"__file__": str(path), "__name__": "barrier97_native"}
    exec(compile(source, str(path), "exec"), scope)
    return scope, approved, sha256(source.encode()).hexdigest()


def dense(packed, selectors):
    return np.unpackbits(packed[selectors], axis=1).astype(np.float32)


def run_fit(root, name, arm, part, profile, bits, native, binding):
    start = monotonic()
    path = result_path(root/"cuda", name, arm, part)
    scope, original, adapted = native
    identity = {k: part[k] for k in ("protocol", "repeat", "fold", "selector_sha256")}
    identity.update(plan_sha256=binding, dataset=name, arm=arm, backend="torch_cuda", physical_gpu=0,
        driver_sha256=digest(__file__), native_worker_sha256=original, adapted_native_sha256=adapted,
        torch_version=str(torch.__version__))
    if path.is_file():
        closed = read(path)
        require(all(closed[k] == v for k, v in identity.items()), f"Different fit identity: {path}")
        for file, checksum in closed["artifacts_sha256"].items():
            require(digest(path.with_name(file)) == checksum, f"Changed fit artifact: {path} {file}")
        return

    selector = part["selector"]
    require(digest(selector) == part["selector_sha256"], "Saved selector changed")
    y = bits["target"]
    partitions = read_selectors(selector, len(y))
    train, valid, test = (partitions[k] for k in PHASES)
    matrix = bits[arm]
    mean, scale = float(y[train].mean()), float(y[train].std())
    if scale < 1e-12:
        scale = 1.0

    # Adapt the native file input function to RAM. The trainer receives the same
    # float32 arrays, train-only outcome standardization and procedure as the benchmark.
    def inputs(directory, job):
        require(directory == temp and job == ticket, "Different in-memory fit ticket")
        return {"X_train": dense(matrix, train), "X_val": dense(matrix, valid),
                "y_train": ((y[train] - mean) / scale).astype(np.float32),
                "y_val": ((y[valid] - mean) / scale).astype(np.float32)}, dense(matrix, test)

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="native-fit-", dir=path.parent) as folder:
        temp = Path(folder)
        ticket = dict(dataset=name, split=part["source_split"], fingerprint=arm, plan_sha256=binding,
            params=profile["params"], inputs=dict(encoding_sha256=profile["encoding_sha256"],
                selector_sha256=part["selector_sha256"]))
        write(temp/"job.json", ticket)
        np.savez(temp/"preprocessing.npz", target_mean=np.float64(mean), target_scale=np.float64(scale))
        scope["inputs"] = inputs
        try:
            scope["train"](temp)
        finally:
            del scope["inputs"]
        status = read(temp/"training.json")
        require(status["worker_sha256"] == original and status["physical_gpu"] == 0 and
                status["job_sha256"] == digest(temp/"job.json"), "Native CUDA provenance mismatch")
        for file, checksum in status["artifacts"].items():
            require(digest(temp/file) == checksum, "Changed native prediction or checkpoint")
        prediction = np.load(temp/"predictions.npy", allow_pickle=False)
        usable = bits["flags"][test, 1] == 0
        scores = {"full": score(y[test], prediction)}
        if usable.sum() >= 2:
            scores["complete_map"] = score(y[test][usable], prediction[usable])
        files = ("best_model.pt", "predictions.npy", "training.json", "job.json", "preprocessing.npz")
        for file in files:
            (temp/file).replace(path.with_name(file))
        write(path, identity | dict(metrics=scores, n_train=len(train), n_validation=len(valid),
            n_test=len(test), n_test_complete_map=int(usable.sum()), epochs=status["epochs"],
            selected_epoch=status["selected_epoch"], seconds=monotonic()-start,
            artifacts_sha256={file: digest(path.with_name(file)) for file in files}))


def lane(root, plan, name, workers, binding):
    start = monotonic()
    count = 0
    for dataset, profile in plan["profiles"].items():
        if profile["status"] != "ready" or (dataset == "rgd1") != (name == "rgd1"):
            continue
        encoding = profile["encoding"]
        require(digest(encoding) == profile["encoding_sha256"], f"Changed encoding {dataset}")
        with np.load(encoding, allow_pickle=False) as z:
            bits = {arm: z[arm] for arm in (*NEW_ARMS, "D", "DU", "target", "flags")}
        valid = bits["flags"][:, 1] == 0
        require(np.array_equal(bits["D_ITS"][valid, :128], bits["DU"][valid, :128]) and
                not bits["D_ITS"][~valid, 128:].any(), "Invalid D+ITS provenance")
        bits["D_ITS"][:, :128] = bits["DU"][:, :128]
        native = workers[profile["recipe"]]
        for part in profile["partitions"]:
            arms = (*NEW_ARMS, *(arm for arm, origin in part["baseline"].items() if not origin["reused"]))
            for arm in arms:
                run_fit(root, dataset, arm, part, profile, bits, native, binding)
                count += 1
                if count % 15 == 0:
                    print(f"CUDA {name} {count} fits in {monotonic()-start:.1f}s", flush=True)
    write(root/f"COMPLETE_{name}.json", dict(plan_sha256=binding, completed=count, workers=1,
        backend="torch_cuda", physical_gpu=0, driver_sha256=digest(__file__),
        torch_version=str(torch.__version__), wall_seconds=monotonic()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Physical GPU0 requires explicit admission")
    p = args.root/"FIT_PLAN.json"
    plan, binding = read(p), digest(p)
    require(plan["request_commit"] == REQUEST and plan["new_fits"] == 720 and
            plan["baseline_scores_reused"] == 480, "The sealed Request 97 grid differs")
    workers = {recipe: native_driver(recipe) for recipe in NATIVE}
    with LEASE.open("r+") as lock:
        state = os.fstat(lock.fileno())
        require((state.st_dev, state.st_ino) == LEASE_ID, "Physical GPU0 lease identity changed")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lane(args.root, plan, "rgd1", workers, binding)
        lane(args.root, plan, "standard", workers, binding)


if __name__ == "__main__":
    main()
