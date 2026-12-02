"""Replay the native yield trainer on the explicitly admitted physical GPU 0."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from fit98 import ARMS, metric, path_for
from prepare98 import ORIGINAL, PARTS, REQUEST, check, read, require, sha, write

NATIVE = ORIGINAL / "Experiments/13_yield/continuous_mlp.py"
LEASE = ORIGINAL / "Experiments/12_validation/runs/gpu_0.lock"
LEASE_ID = (66305, 16267087)


def training_worker(expected_source):
    source = check(NATIVE, expected_source).read_text()
    # The original admission guard and GPU receipt were both fixed to GPU 1.
    substitutions = [
        ("if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':",
         "if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':"),
        ("Only physical GPU1 is authorized for this queue", "Only physical GPU0 is authorized for this queue"),
        ("'physical_gpu': 1,", "'physical_gpu': 0,"),
    ]
    for before, after in substitutions:
        require(source.count(before) == 1, "The native CUDA device declaration changed")
        source = source.replace(before, after)
    namespace = {"__file__": str(NATIVE), "__name__": "yield98_native"}
    exec(compile(source, str(NATIVE), "exec"), namespace)
    return namespace["train"], sha256(source.encode()).hexdigest()


def bound_artifact(temp, name, record):
    local = temp / name
    local.symlink_to(Path(record["path"]).resolve())
    return record["sha256"]


def pooled_inputs(temp, matrix, y, rows, part):
    train, valid, test = rows
    mean, scale = part["target_mean"], part["target_scale"]

    def dense(positions):
        return np.unpackbits(matrix[positions], axis=1).astype(np.float32)

    np.savez(temp / "fit.npz", X_train=dense(train), X_val=dense(valid),
             y_train=((y[train]-mean)/scale).astype(np.float32),
             y_val=((y[valid]-mean)/scale).astype(np.float32))
    np.save(temp / "test.npy", dense(test))
    return {name: sha(temp / name) for name in ("fit.npz", "test.npy")}


def run_fit(root, plan_hash, dataset, part, arm, worker, adapted_hash):
    start = monotonic()
    result = path_for(root, part, arm)
    identity = {k: part[k] for k in ("panel", "dataset", "split", "n_train", "n_validation", "n_test", "selector_sha256")}
    identity.update(arm=arm, learner="mlp", plan_sha256=plan_hash, driver_sha256=sha(__file__),
                    backend="torch_cuda", physical_gpu=0, adapted_native_sha256=adapted_hash,
                    original_torch_version=part["native_torch_version"], torch_version=str(torch.__version__))
    if result.is_file():
        existing = read(result)
        require(all(existing[k] == v for k, v in identity.items()), f"Retained fit identity differs {result}")
        for name, digest in existing["artifacts_sha256"].items():
            check(result.with_name(name), digest)
        return

    with np.load(check(part["selector"], part["selector_sha256"]), allow_pickle=False) as z:
        rows = tuple(z[k] for k in PARTS)
    y = dataset["y"]
    result.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="native-fit-", dir=result.parent) as stage:
        temp = Path(stage)
        records = part["original_fit"]
        inputs = {"preprocessing.npz": bound_artifact(temp, "preprocessing.npz", records["preprocessing.npz"])}
        if arm == "D":
            inputs.update({name: bound_artifact(temp, name, records[name]) for name in ("fit.npz", "test.npy")})
        else:
            inputs.update(pooled_inputs(temp, dataset["DU"], y, rows, part))
        write(temp / "job.json", dict(dataset=part["dataset"], split=part["split"], fingerprint=arm,
              params=part["params"], plan_sha256=plan_hash, inputs=inputs))
        worker(temp)
        state = read(temp / "training.json")
        require(state["worker_sha256"] == sha(NATIVE) and
                state["job_sha256"] == sha(temp / "job.json") and state["physical_gpu"] == 0,
                "Native CUDA fit provenance differs")
        pred = np.load(check(temp / "predictions.npy", state["artifacts"]["predictions.npy"]), allow_pickle=False)
        measures = metric(y[rows[-1]], pred)
        check(temp / "best_model.pt", state["artifacts"]["best_model.pt"])
        related = ("best_model.pt", "predictions.npy", "training.json", "job.json")
        for name in related:
            (temp / name).replace(result.with_name(name))
        write(result, identity | measures | dict(runtime_seconds=monotonic()-start,
              epochs=state["epochs"], selected_epoch=state["selected_epoch"],
              artifacts_sha256={name: sha(result.with_name(name)) for name in related}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Requires explicit physical GPU0 admission")
    start = monotonic()
    plan_path = args.root / "PLAN.json"
    plan, binding = read(plan_path), sha(plan_path)
    require(plan["request_commit"] == REQUEST and len(plan["splits"]) == 69, "Invalid Request 98 fit plan")
    worker, adapted = training_worker(plan["source_sha256"][str(NATIVE)])

    # Open and hold the original lease for the entire native CUDA lane.
    with LEASE.open("r+") as lock:
        st = os.fstat(lock.fileno())
        require((st.st_dev, st.st_ino) == LEASE_ID, "GPU0 lease identity differs")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = 0
        for name, feature in plan["features"].items():
            with np.load(check(feature["path"], feature["sha256"]), allow_pickle=False) as z:
                dataset = {k: z[k] for k in ("DU", "y")}
            for part in (p for p in plan["splits"] if p["dataset"] == name):
                for arm in ARMS:
                    run_fit(args.root, binding, dataset, part, arm, worker, adapted)
                    completed += 1
                    if completed % 5 == 0 or completed == 138:
                        print(f"GPU0 {completed}/138 complete in {monotonic()-start:.1f}s", flush=True)
        require(completed == 138, "Incomplete native yield grid")
    write(args.root / "FIT_COMPLETE.json", dict(plan_sha256=binding, jobs=completed,
        seconds=monotonic()-start, backend="torch_cuda", physical_gpu=0, workers=1,
        torch_version=str(torch.__version__), adapted_native_sha256=adapted))


if __name__ == "__main__":
    main()
