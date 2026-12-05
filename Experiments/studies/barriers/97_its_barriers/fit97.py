"""Fit new barrier arms using the archived 512-unit Adam MLP on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import chain
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from encode97 import HERE, NEW_ARMS, REQUEST, digest, read, require, write
from plan97 import PHASES, read_selectors, score

STATE = {}


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def dense(packed, indices):
    return torch.from_numpy(np.unpackbits(packed[indices], axis=1, count=2048).astype(np.float32))


def regression(packed, train, valid, test, y_train, y_valid, params):
    mean, scale = float(y_train.mean()), float(y_train.std())
    if scale < 1e-12:
        scale = 1.0
    yt, yv = (torch.from_numpy(((y - mean) / scale).astype(np.float32)) for y in (y_train, y_valid))
    xv = dense(packed, valid)
    torch.manual_seed(params["seed"])
    network = nn.Sequential(nn.Linear(2048, params["hidden"]), nn.ReLU(), nn.Linear(params["hidden"], 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loss_mse = nn.MSELoss()
    best, stopping, stale = float("inf"), float("inf"), 0
    for epoch in range(1, params["max_epochs"] + 1):
        network.train()
        for offsets in torch.randperm(len(train)).split(params["batch_size"]):
            x = dense(packed, train[offsets.numpy()])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_mse(network(x).squeeze(-1), yt[offsets])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            value = float(loss_mse(network(xv).squeeze(-1), yv))
        require(np.isfinite(value), "Nonfinite validation MSE")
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
        predictions = np.concatenate([network(dense(packed, test[start:start + 4096])).squeeze(-1).numpy()
                                      for start in range(0, len(test), 4096)])
    predictions = predictions.astype(np.float64) * scale + mean
    return predictions, {"state_dict": state, "target_mean": mean, "target_scale": scale,
                   "epochs": epoch, "selected_epoch": selected, "best_validation_mse_standardized": best}


def result_path(root, name, arm, part):
    return root / "fits" / name / part["protocol"] / f"r{part['repeat']}_f{part['fold']}" / arm / "result.json"


def fit(job):
    start = monotonic()
    name, arm, part = job
    path = result_path(STATE["root"], name, arm, part)
    output = path.parent
    if path.exists():
        previous = read(path)
        require(previous["plan_sha256"] == STATE["plan_sha256"] and
                previous["selector_sha256"] == part["selector_sha256"] and
                previous["driver_sha256"] == STATE["driver_sha256"], f"Changed fit identity {path}")
        for k, h in previous["artifacts_sha256"].items():
            require(digest(output / k) == h, f"Changed fit artifact {path} {k}")
        return previous

    data, profile = STATE["data"][name], STATE["profiles"][name]
    require(digest(part["selector"]) == part["selector_sha256"], f"Selector changed for {path}")
    target = data["target"]
    flags = data["flags"]
    with np.load(part["selector"], allow_pickle=False) as z:
        rows = tuple(z[k] for k in PHASES)
    train, valid, test = rows
    pred, state = regression(data[arm], train, valid, test, target[train], target[valid], profile["params"])
    usable = flags[test, 1] == 0
    report = {"full": score(target[test], pred)}
    if usable.sum() >= 2:
        report["complete_map"] = score(target[test][usable], pred[usable])
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / "best.tmp")
    os.replace(output / "best.tmp", output / "best.pt")
    np.save(output / "predictions.tmp.npy", pred)
    os.replace(output / "predictions.tmp.npy", output / "predictions.npy")
    results = dict(plan_sha256=STATE["plan_sha256"], driver_sha256=STATE["driver_sha256"],
        dataset=name, arm=arm, protocol=part["protocol"], repeat=part["repeat"], fold=part["fold"],
        selector_sha256=part["selector_sha256"], metrics=report, n_train=len(train),
        n_validation=len(valid), n_test=len(test), n_test_complete_map=int(usable.sum()),
        epochs=state["epochs"], selected_epoch=state["selected_epoch"],
        artifacts_sha256={k: digest(output / k) for k in ("best.pt", "predictions.npy")},
        seconds=monotonic() - start)
    write(path, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--lane", choices=("standard", "rgd1"), required=True)
    parser.add_argument("--limit", type=int, default=None, help="Run a bounded prefix without closing the lane")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Explicitly hide both CUDA devices")
    start = monotonic()
    filename = args.root / "FIT_PLAN.json"
    plan = read(filename)
    require(plan["request_commit"] == REQUEST and
            plan["plan_driver_sha256"] == digest(HERE / "plan97.py"), "Fit plan differs")
    profiles = {name: profile for name, profile in plan["profiles"].items() if profile["status"] == "ready"
                and (name == "rgd1") == (args.lane == "rgd1")}
    data = {}
    jobs = []
    for name, config in profiles.items():
        parts = config["partitions"]
        require(digest(config["encoding"]) == config["encoding_sha256"], f"Changed encoding {name}")
        with np.load(config["encoding"], allow_pickle=False) as z:
            data[name] = {k: z[k] for k in z.files}
        bits = data[name]
        usable = bits["flags"][:, 1] == 0
        require(np.array_equal(bits["D_ITS"][usable, :128], bits["DU"][usable, :128]) and
                not bits["D_ITS"][~usable, 128:].any(), f"Unexpected D_ITS composition: {name}")
        # The ITS half remains zero for map refusals. Its companion delta block
        # is available on those same rows from the matching D+U encoding.
        bits["D_ITS"][:, :128] = bits["DU"][:, :128]
        jobs.extend((name, arm, part) for part in parts for arm in chain(
            NEW_ARMS, (arm for arm, baseline in part["baseline"].items() if not baseline["reused"])))
    jobs.sort(key=lambda job: (job[2]["protocol"] != "reactant_grouped", len(data[job[0]]["target"])))
    if args.limit is not None:
        require(args.limit > 0, "Choose a positive prefix length")
        jobs = jobs[:args.limit]
    binding = digest(filename)
    STATE.update(root=args.root, plan_sha256=binding, profiles=profiles, data=data,
                 driver_sha256=digest(__file__))
    print(f"Starting {len(jobs)} {args.lane} fits using {args.jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker) as pool:
        for done, result in enumerate(as_completed(pool.submit(fit, job) for job in jobs), 1):
            completed = result.result()
            if done % 10 == 0 or done == len(jobs):
                print(f"{args.lane} {done}/{len(jobs)} complete, {monotonic()-start:.1f}s", flush=True)
    receipt = f"COMPLETE_{args.lane}.json" if args.limit is None else f"PILOT_{args.lane}.json"
    write(args.root / receipt, dict(plan_sha256=binding, completed=len(jobs), workers=args.jobs,
          torch_version=str(torch.__version__), wall_seconds=monotonic() - start))


if __name__ == "__main__":
    main()
