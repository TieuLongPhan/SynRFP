"""Refit the released yield MLP on identical rows for both r2 fingerprint modes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.metrics import r2_score
import torch
from torch import nn

from prepare98 import PARTS, REQUEST, check, read, require, sha, write

ARMS = ("D", "DU")
STATE = {}


def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def dense(packed, positions):
    return torch.from_numpy(np.unpackbits(packed[positions], axis=1).astype(np.float32))


def regression(packed, train, validation, test, y_train, y_validation, params):
    # Same standardization, network, optimizer, seed and stopping criterion as
    # native continuous_mlp.py. Unpack training bits one mini-batch at a time.
    mean, scale = float(y_train.mean()), float(y_train.std())
    if scale < 1e-12:
        scale = 1.0
    yt, yv = [torch.from_numpy(((target - mean) / scale).astype(np.float32))
              for target in (y_train, y_validation)]
    xv = dense(packed, validation)
    torch.manual_seed(params["seed"])
    network = nn.Sequential(nn.Linear(2048, params["hidden"]), nn.ReLU(), nn.Linear(params["hidden"], 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    loss_function = nn.MSELoss()
    best, stopping, stale = float("inf"), float("inf"), 0
    for epoch in range(1, params["max_epochs"] + 1):
        network.train()
        for offset in torch.randperm(len(train)).split(params["batch_size"]):
            x = dense(packed, train[offset.numpy()])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(network(x).squeeze(-1), yt[offset])
            require(torch.isfinite(loss), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            value = float(loss_function(network(xv).squeeze(-1), yv))
        require(np.isfinite(value), "Nonfinite validation loss")
        if value < best:
            best, selected = value, epoch
            state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        if value < stopping - params["min_delta"]:
            stopping, stale = value, 0
        else:
            stale += 1
        if stale >= params["patience"]:
            break
    network.load_state_dict(state)
    with torch.no_grad():
        scores = [network(dense(packed, test[i:i + 4096])).squeeze(-1).numpy()
                  for i in range(0, len(test), 4096)]
    prediction = np.concatenate(scores).astype(np.float64) * scale + mean
    checkpoint = dict(state_dict=state, selected_epoch=selected, epochs=epoch,
                      target_mean=mean, target_scale=scale, best_validation_mse_standardized=best)
    return prediction, checkpoint


def metric(truth, prediction):
    require(truth.shape == prediction.shape and np.isfinite(prediction).all(), "Invalid held-out predictions")
    errors = prediction - truth
    return dict(r2=float(r2_score(truth, prediction)), mae=float(np.abs(errors).mean()),
                rmse=float(np.sqrt(np.square(errors).mean())))


def path_for(root, part, arm):
    return root / "fits" / part["panel"] / part["split"] / arm / "result.json"


def fit(job):
    part, arm = job
    start = monotonic()
    path = path_for(STATE["root"], part, arm)
    identity = {k: part[k] for k in ("panel", "dataset", "split", "n_train", "n_validation", "n_test", "selector_sha256")}
    identity.update(arm=arm, learner="mlp", plan_sha256=STATE["plan_sha256"], driver_sha256=STATE["driver_sha256"],
                    backend="torch_cpu")
    if path.is_file():
        result = read(path)
        require(all(result[k] == v for k, v in identity.items()), f"Retained fit identity differs {path}")
        for name, digest in result["artifacts_sha256"].items():
            check(path.with_name(name), digest)
        return
    with np.load(check(part["selector"], part["selector_sha256"]), allow_pickle=False) as z:
        train, validation, test = (z[k] for k in PARTS)
    source = STATE["features"][part["dataset"]]
    y = source["y"]
    prediction, model = regression(source[arm], train, validation, test, y[train], y[validation], part["params"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path.with_name("best.tmp"))
    path.with_name("best.tmp").replace(path.with_name("best.pt"))
    np.save(path.with_name("predictions.tmp.npy"), prediction)
    path.with_name("predictions.tmp.npy").replace(path.with_name("predictions.npy"))
    write(path, identity | metric(y[test], prediction) | dict(
        runtime_seconds=monotonic() - start, epochs=model["epochs"], selected_epoch=model["selected_epoch"],
        artifacts_sha256={k: sha(path.with_name(k)) for k in ("best.pt", "predictions.npy")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--jobs", type=int, required=True)
    args = p.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU fits require hidden CUDA")
    start = monotonic()
    filename = args.root / "PLAN.json"
    plan = read(filename)
    require(plan["request_commit"] == REQUEST and len(plan["splits"]) == 69, "Unexpected Request 98 plan")
    data = {}
    for dataset, source in plan["features"].items():
        with np.load(check(source["path"], source["sha256"]), allow_pickle=False) as z:
            data[dataset] = {k: z[k] for k in (*ARMS, "y")}
    STATE.update(root=args.root, features=data, plan_sha256=sha(filename), driver_sha256=sha(__file__))
    # Start the largest fits first to reduce the tail, with the two arms adjacent.
    splits = sorted(plan["splits"], key=lambda part: part["n_train"], reverse=True)
    jobs = [(part, arm) for part in splits for arm in ARMS]
    print(f"Starting {len(jobs)} fits across {args.jobs} CPU workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize) as pool:
        for i, future in enumerate(as_completed(pool.submit(fit, job) for job in jobs), 1):
            future.result()
            if i % 5 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} complete after {monotonic()-start:.1f}s", flush=True)
    write(args.root / "FIT_COMPLETE.json", dict(plan_sha256=STATE["plan_sha256"], jobs=len(jobs),
          workers=args.jobs, seconds=monotonic()-start, backend="torch_cpu"))


if __name__ == "__main__":
    main()
