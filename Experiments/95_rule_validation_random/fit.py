"""Run the post hoc random-fold comparison with the Request 94 MLP."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from torch import nn

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "94_rule_validation"
INPUTS = PARENT / "inputs"
REQUEST = "b1f5873e5c38566a605e60885de4dfa1ee02eab4"
FROZEN_REQUEST = "753ef5b619764f4a508f5b8135ecc16d2bebad47"
PARENT_RESULTS = "9db5b2f9763730af9381eb6f68b669bdd24b542c"
ENCODER_BASE = "55181ba9"
MODES = ("delta", "delta_union")
CONFIGS = tuple(f"synrfp-{t}-r{r}-b2048-{s}"
                for t, r, s in product(("wl", "morgan", "path"), (2, 3), ("parity", "minhash", "cw")))
PARAMS = dict(hidden=512, learning_rate=0.001, weight_decay=0.0001, batch_size=256,
              max_epochs=200, patience=15, min_delta=0.0001, seed=42, validation_fraction=0.1)
STATE = {}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def local_split(outer, target, classification):
    seed = PARAMS["seed"]
    fraction = PARAMS["validation_fraction"]
    if not classification:
        return train_test_split(outer, test_size=fraction, random_state=seed)
    try:
        fit, val = train_test_split(outer, test_size=fraction, random_state=seed, stratify=target[outer])
        if np.array_equal(np.unique(target[fit]), np.unique(target[outer])):
            return fit, val
    except ValueError:
        pass
    # Preserve a fitting example of every outer-training label on small folds
    # where stratification cannot allocate validation rows to all classes.
    order = np.random.default_rng(seed).permutation(outer)
    _, reserve = np.unique(target[order], return_index=True)
    candidates = np.delete(order, reserve)
    n_val = math.ceil(len(outer) * fraction)
    if len(candidates) < n_val:
        raise ValueError("Unable to hold out validation rows and retain training classes")
    val = candidates[:n_val]
    return order[~np.isin(order, val)], val


def outer_splitter(target, classification):
    if classification and np.unique(target, return_counts=True)[1].min() >= 5:
        return StratifiedKFold
    return KFold


def make_folds(frame, target, classification, phase):
    seeds = (0,) if phase == "primary" else range(1, 5)
    folds = {}
    factory = outer_splitter(target, classification)
    for seed in seeds:
        splitter = factory(n_splits=5, shuffle=True, random_state=seed)
        coverage = np.zeros(len(frame), dtype=np.uint8)
        for fold, (outer, test) in enumerate(splitter.split(frame, target)):
            fit, val = local_split(outer, target, classification)
            if (not len(fit) or not len(val) or not len(test) or
                    not np.array_equal(np.sort(np.r_[fit, val, test]), np.arange(len(frame)))):
                raise ValueError("Invalid random fold")
            coverage[test] += 1
            folds[seed, fold] = (fit, val, test)
        if not np.all(coverage == 1):
            raise ValueError("Each reaction must be tested exactly once per repeat")
    return folds


def fit_job(job):
    endpoint, configuration, mode, repeat, fold = job
    root, plan_hash = STATE["root"], STATE["plan_hash"]
    directory = root / "fits" / endpoint / configuration / mode / f"r{repeat}_f{fold}"
    result = directory / "result.json"
    if result.exists():
        row = read(result)
        if (row["plan_sha256"] != plan_hash or row["job"] != list(job) or
                sha(directory / "best.pt") != row["weights_sha256"]):
            raise ValueError(f"Changed saved fit: {directory}")
        return row

    start = time.monotonic()
    data = STATE["endpoints"][endpoint]
    fit, val, test = data["folds"][repeat, fold]
    groups = (fit, val, test)
    target = data["target"]
    classification = data["task"] == "classification"
    packed = data["arrays"][f"{configuration}-{mode}"]
    inputs = []
    for ix in groups:
        dense = np.unpackbits(packed[ix], axis=1).astype(np.float32)
        if data["indicators"].shape[1]:
            dense = np.column_stack((dense, data["indicators"][ix]))
        inputs.append(torch.from_numpy(dense))
    x_fit, x_val, x_test = inputs

    if classification:
        labels = np.unique(target[fit])
        y_fit, y_val = (torch.from_numpy(np.searchsorted(labels, target[ix])) for ix in (fit, val))
        if not np.isin(target[val], labels).all():
            raise ValueError(f"Unrepresented validation labels: {directory}")
        n_outputs = len(labels)
        loss_fn = nn.CrossEntropyLoss()
    else:
        mean = float(target[fit].mean())
        scale = float(target[fit].std()) or 1.0
        y_fit, y_val = (torch.from_numpy(((target[ix] - mean) / scale).astype(np.float32))
                        for ix in (fit, val))
        n_outputs = 1
        loss_fn = nn.MSELoss()
    torch.manual_seed(PARAMS["seed"])
    network = nn.Sequential(nn.Linear(x_fit.shape[1], PARAMS["hidden"]), nn.ReLU(),
                            nn.Linear(PARAMS["hidden"], n_outputs))
    optimizer = torch.optim.Adam(network.parameters(), lr=PARAMS["learning_rate"],
                                 weight_decay=PARAMS["weight_decay"])
    best, stopping, stale = float("inf"), float("inf"), 0
    state = None
    for epoch in range(1, PARAMS["max_epochs"] + 1):
        network.train()
        for batch in torch.randperm(len(fit)).split(PARAMS["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = network(x_fit[batch])
            loss = loss_fn(logits if classification else logits[:, 0], y_fit[batch])
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            logits = network(x_val)
            value = float(loss_fn(logits if classification else logits[:, 0], y_val))
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite validation loss: {directory}")
        if value < best:
            best, selected = value, epoch
            state = {key: value.detach().clone() for key, value in network.state_dict().items()}
        if value < stopping - PARAMS["min_delta"]:
            stopping, stale = value, 0
        else:
            stale += 1
        if stale >= PARAMS["patience"]:
            break

    network.load_state_dict(state)
    with torch.inference_mode():
        logits = network(x_test).numpy()
    truth = target[test]
    scores = {}
    checkpoint = {"state_dict": state}
    if classification:
        pred = labels[logits.argmax(axis=1)]
        scores["mcc"] = float(matthews_corrcoef(truth, pred))
        scores["balanced_accuracy"] = float(np.mean([(pred[truth == label] == label).mean()
                                                      for label in np.unique(truth)]))
        scores["unseen_test_labels"] = int(np.count_nonzero(~np.isin(truth, labels)))
        checkpoint["labels"] = labels.tolist()
    else:
        pred = logits[:, 0].astype(np.float64) * scale + mean
        scores["rmse"] = float(np.sqrt(np.mean((pred - truth) ** 2)))
        scores["r2"] = float(r2_score(truth, pred))
        checkpoint.update(target_mean=mean, target_scale=scale)
    if not np.isfinite(logits).all() or not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Nonfinite test result: {directory}")

    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "best.pt"
    torch.save(checkpoint, directory / "best.tmp")
    os.replace(directory / "best.tmp", weights)
    row = dict(job=list(job), plan_sha256=plan_hash, endpoint=endpoint, task=data["task"],
               configuration=configuration, mode=mode, repeat=repeat, fold=fold,
               n_train=len(fit), n_validation=len(val), n_test=len(test),
               n_test_encoded=int(data["ok"][test].sum()), indicator_count=data["indicators"].shape[1],
               epochs=epoch, selected_epoch=selected, best_validation_loss=best,
               seconds=time.monotonic() - start, weights_sha256=sha(weights), **scores)
    atomic_json(result, row)
    return row


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def prepare(root, feature_root, phase):
    feature_receipt_path = feature_root / "ENCODING_COMPLETE.json"
    encoding = read(feature_receipt_path)
    parent_receipt = PARENT / "COMPLETE.json"
    parent_ref = subprocess.check_output(
        ["git", "show", f"{PARENT_RESULTS}:{parent_receipt.relative_to(HERE.parents[1])}"],
        cwd=HERE.parents[1])
    if parent_ref != parent_receipt.read_bytes():
        raise ValueError("Request 94 completion receipt differs from the release")
    parent = read(parent_receipt)
    if encoding != parent["encoding"] or sha(feature_receipt_path) != parent["fit_plan"]["encoding_manifest_sha256"]:
        raise ValueError("The supplied features are not the Request 94 encoding")
    request_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", FROZEN_REQUEST, str(INPUTS.relative_to(HERE.parents[1]))],
        cwd=HERE.parents[1], text=True).splitlines()
    for relative in request_files:
        path = HERE.parents[1] / relative
        reference = subprocess.check_output(["git", "show", f"{FROZEN_REQUEST}:{relative}"], cwd=HERE.parents[1])
        if path.read_bytes() != reference or sha(path) != encoding["inputs_sha256"][path.name]:
            raise ValueError(f"Frozen input changed: {path}")
    if len(request_files) != 9:
        raise ValueError("Missing frozen endpoint inputs")
    if set(encoding["variants"]) != {f"{c}-{m}" for c, m in product(CONFIGS, MODES)}:
        raise ValueError("Incomplete fingerprint variant grid")
    endpoint_data = {}
    selectors = {}
    split_methods = {}
    for info in read(INPUTS / "endpoints.json"):
        name = info["endpoint"]
        classification = info["task"] == "classification"
        frame = pd.read_parquet(INPUTS / f"{name}.parquet")
        columns = [c for c in frame if c.startswith("ind_")]
        indicators = frame[columns].to_numpy(dtype=np.float32)
        if (len(frame) != info["rows"] or frame.group.nunique() != info["groups"] or
                frame[["rxn", "y", "group"]].isna().any().any() or not np.isfinite(indicators).all()):
            raise ValueError(f"Invalid endpoint table: {name}")
        if classification:
            labels, target = np.unique(frame.y, return_inverse=True)
            if len(labels) != info["classes"]:
                raise ValueError(f"Wrong number of labels: {name}")
        else:
            target = frame.y.to_numpy(dtype=np.float64)
            if not np.isfinite(target).all():
                raise ValueError(f"Nonfinite target: {name}")
        path = feature_root / f"features_{name}.npz"
        receipt = encoding["outputs"][name]
        if sha(path) != receipt["sha256"]:
            raise ValueError(f"Changed features: {path}")
        with np.load(path, allow_pickle=False) as archive:
            ok = archive["ok"]
            arrays = {v: archive[v] for v in encoding["variants"]}
        if (ok.dtype != bool or ok.shape != (len(frame),) or ok.sum() != receipt["encoded"] or
                any(matrix.shape != (len(frame), 256) or matrix.dtype != np.uint8 or
                    np.any(matrix[~ok]) for matrix in arrays.values())):
            raise ValueError(f"Invalid feature dimensions or failure placeholders: {name}")
        split_methods[name] = outer_splitter(target, classification).__name__
        folds = make_folds(frame, target, classification, phase)
        fold_path = root / f"splits_{name}.npz"
        fold_arrays = {f"r{r}_f{f}_{label}": ix for (r, f), group in folds.items()
                       for label, ix in zip(("train", "validation", "test"), group)}
        if fold_path.exists():
            with np.load(fold_path, allow_pickle=False) as old:
                if set(old.files) != fold_arrays.keys() or any(
                        not np.array_equal(value, old[key]) for key, value in fold_arrays.items()):
                    raise ValueError(f"Changed frozen fold selectors: {name}")
        else:
            temp = fold_path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **fold_arrays)
            os.replace(temp, fold_path)
        selectors[name] = sha(fold_path)
        endpoint_data[name] = dict(task=info["task"], target=target, indicators=indicators,
                                   arrays=arrays, ok=ok, folds=folds)
    plan = dict(request_commit=REQUEST, parent_result_commit=PARENT_RESULTS,
                frozen_prediction_commit=FROZEN_REQUEST, encoder_base_commit=ENCODER_BASE,
                phase=phase, outer_random_states=[0] if phase == "primary" else [1, 2, 3, 4],
                outer_split_by_endpoint=split_methods,
                params=PARAMS, encoding_manifest_sha256=sha(feature_receipt_path),
                selector_sha256=selectors, fit_driver_sha256=sha(Path(__file__)),
                packages={name: version(name) for name in ("torch", "numpy", "pandas", "pyarrow",
                                                           "scikit-learn", "scipy")},
                jobs=sum(len(info["folds"]) for info in endpoint_data.values()) * len(CONFIGS) * len(MODES))
    plan_path = root / "FIT_PLAN.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Existing fit plan differs. Use a new output directory.")
    if not plan_path.exists():
        atomic_json(plan_path, plan)
    return endpoint_data, sha(plan_path), plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Local untracked run root")
    parser.add_argument("--phase", choices=("primary", "shuffled"), default="primary")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("This CPU experiment requires hidden CUDA devices")
    start = time.monotonic()
    root = args.root / args.phase
    root.mkdir(parents=True, exist_ok=True)
    endpoints, plan_hash, plan = prepare(root, args.root / "features", args.phase)
    STATE.update(root=root, plan_hash=plan_hash, endpoints=endpoints)
    jobs = [(name, config, mode, repeat, fold)
            for name, info in endpoints.items()
            for config, (repeat, fold), mode in product(CONFIGS, info["folds"], MODES)]
    # Interleave endpoints and bring longer regression work forward so workers
    # finishing small jobs can absorb the tail of the 10,000-row panels.
    from random import Random
    Random(94).shuffle(jobs)
    print(f"Starting {len(jobs)} {args.phase} fits with {args.jobs} CPU workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker) as pool:
        for completed, row in enumerate(pool.map(fit_job, jobs), 1):
            rows.append(row)
            if completed % 25 == 0 or completed == len(jobs):
                print(f"{args.phase} {completed}/{len(jobs)} fits collected "
                      f"in {time.monotonic() - start:.1f}s", flush=True)
    if len(rows) != plan["jobs"] or {tuple(row["job"]) for row in rows} != set(jobs):
        raise ValueError("Unexpected fit count or keys")
    atomic_json(root / "FIT_COMPLETE.json", dict(plan_sha256=plan_hash, jobs=len(rows),
                                                 workers=args.jobs,
                                                 wall_seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
