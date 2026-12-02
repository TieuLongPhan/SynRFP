"""Fit the primary Request 96 arms on the original 25 unbalanced partitions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
from importlib.metadata import version
from itertools import product
import os
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
from sklearn.metrics import matthews_corrcoef
from threadpoolctl import threadpool_limits
import torch

from encode96 import ARMS, CONFIG, HERE, MODES, REQUEST, check, checked, read, sha, write_json
from synrfp_exp.models import _vote, similarity_topk

PARENT = HERE.parent / "94_rule_validation" / "fit.py"
SPEC = importlib.util.spec_from_file_location("request94_recipe", PARENT)
MLP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MLP)
STATE = {}
FEATURE_NAMES = dict(zip(MODES, ("d", "du")))


def mlp_predictions(endpoint, packed, test, target, mode, repeat, fold):
    original = MLP.fit_job((endpoint, CONFIG, mode, repeat, fold))
    folder = MLP.STATE["root"] / "fits" / endpoint / CONFIG / mode / f"r{repeat}_f{fold}"
    path = checked(folder / "best.pt", original["weights_sha256"])
    model = torch.load(path, map_location="cpu", weights_only=True)
    x = torch.from_numpy(np.unpackbits(packed[test], axis=1).astype(np.float32))
    w = model["state_dict"]
    with torch.inference_mode():
        hidden = torch.nn.functional.linear(x, w["0.weight"], w["0.bias"]).relu()
        logits = torch.nn.functional.linear(hidden, w["2.weight"], w["2.bias"])
        pred = np.asarray(model["labels"])[logits.argmax(axis=1).numpy()]
    check(np.isclose(matthews_corrcoef(target[test], pred), original["mcc"], rtol=0, atol=1e-12),
          f"Archived MLP score does not replay: {folder}")
    return pred, {"weights_sha256": original["weights_sha256"], "epochs": original["epochs"],
                  "selected_epoch": original["selected_epoch"], "fit_seconds": original["seconds"]}


def knn_predictions(packed, code, test, target):
    train = np.flatnonzero(code != 2)
    reference = np.unpackbits(packed[train], axis=1).astype(np.float32)
    query = np.unpackbits(packed[test], axis=1).astype(np.float32)
    with threadpool_limits(limits=STATE["threads"]):
        indices, distances = similarity_topk(query, reference, 5, tanimoto=True, block=256)
    return _vote(target[train][indices]), {}


def result_path(root, key):
    dataset, arm, mode, repeat, fold = key
    return root / "results" / dataset / arm / mode / f"r{repeat}_f{fold}" / "result.json"


def run_job(job):
    start = monotonic()
    dataset, arm, mode, repeat, fold = job
    endpoint = f"{dataset}__{arm}"
    data = STATE["endpoints"][endpoint]
    paths = result_path(STATE["root"], job)
    directory = paths.parent
    archive = directory / "predictions.npz"
    if paths.exists():
        old = read(paths)
        check(old["plan_sha256"] == STATE["plan_hash"] and old["job"] == list(job),
              f"Saved result belongs to a different plan: {paths}")
        checked(archive, old["predictions_sha256"])
        return old

    target = data["target"]
    fit, val, test = data["folds"][repeat, fold]
    code = data["codes"][repeat, fold]
    x = data["arrays"][f"{CONFIG}-{mode}"]
    learner = STATE["learner"]
    if learner == "mlp":
        prediction, extra = mlp_predictions(endpoint, x, test, target, mode, repeat, fold)
        n_train, n_validation = len(fit), len(val)
    else:
        prediction, extra = knn_predictions(x, code, test, target)
        n_train, n_validation = int((code != 2).sum()), 0
    check(prediction.shape == target[test].shape and np.isin(prediction, target).all(),
          f"Invalid prediction shape or class in {paths}")
    subset = data["subset"][test]
    check(subset.any(), f"Empty matched-reactant test subset in {paths}")
    groups = {"full": np.ones(len(test), dtype=bool), "ub_reactants_in_b": subset}
    row = dict(job=list(job), plan_sha256=STATE["plan_hash"], dataset=dataset, arm=arm, mode=mode,
               repeat=repeat, fold=fold, configuration=CONFIG, learner=learner,
               n_train=n_train, n_validation=n_validation, n_test=len(test),
               n_test_refused=int(np.count_nonzero(~data["ok"][test])),
               metrics={scope: dict(n_test=int(mask.sum()),
                         mcc=float(matthews_corrcoef(target[test][mask], prediction[mask])))
                        for scope, mask in groups.items()}, **extra)
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / "predictions.tmp.npz"
    np.savez_compressed(temp, test=test, prediction=prediction)
    os.replace(temp, archive)
    row.update(predictions_sha256=sha(archive), seconds=monotonic() - start)
    write_json(paths, row)
    return row


def prepare(args):
    proof_path = args.root / "ENCODING_COMPLETE.json"
    encoding = read(proof_path)
    check(encoding["request_commit"] == REQUEST and
          encoding["driver_sha256"] == sha(HERE / "encode96.py"), "Unsealed encoding receipt")
    for name, digest in encoding["input_sha256"].items():
        checked(HERE / "inputs" / name, digest)
    cells = {(row["dataset"], row["arm"]): row for row in encoding["counts"]}
    endpoints = {}
    for dataset, arms in ARMS.items():
        receipt = encoding["datasets"][dataset]
        selectors = checked(args.root / f"selectors_{dataset}.npz", receipt["selector_sha256"])
        with np.load(selectors, allow_pickle=False) as archive:
            target, subset = archive["target"], archive["subset"]
            codes = {}
            folds = {}
            for repeat, fold in product(range(5), repeat=2):
                code = archive[f"r{repeat}_f{fold}"]
                outer = np.r_[np.flatnonzero(code == 0), np.flatnonzero(code == 1)]
                fit, val = MLP.local_split(outer, target, True)
                test = np.flatnonzero(code == 2)
                check(np.array_equal(np.sort(np.r_[fit, val, test]), np.arange(len(target))),
                      f"Unexpected selector coverage {dataset} {repeat} {fold}")
                codes[repeat, fold] = code
                folds[repeat, fold] = (fit, val, test)
        for arm in arms:
            path = checked(args.root / f"features_{dataset}_{arm}.npz", cells[dataset, arm]["features_sha256"])
            with np.load(path, allow_pickle=False) as archive:
                arrays = {f"{CONFIG}-{mode}": archive[name] for mode, name in FEATURE_NAMES.items()}
                ok = archive["d_key"] >= 0
            check(all(x.shape == (len(target), 256) and x.dtype == np.uint8 and
                      not x[~ok].any() for x in arrays.values()), f"Invalid feature matrix {path}")
            endpoints[f"{dataset}__{arm}"] = dict(task="classification", arrays=arrays,
                target=target, subset=subset, folds=folds, codes=codes, ok=ok,
                indicators=np.empty((len(target), 0), dtype=np.float32))
    return endpoints, sha(proof_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--learner", choices=("mlp", "knn"), required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Explicitly hide both CUDA devices")
    check(args.learner != "mlp" or args.threads == 1, "Request 94 MLP uses one numerical thread")
    start = monotonic()
    root = args.root / args.learner
    root.mkdir(parents=True, exist_ok=True)
    endpoints, encoding_hash = prepare(args)
    jobs = [(d, arm, mode, repeat, fold) for d, arms in ARMS.items() for arm, mode, repeat, fold
            in product(arms, MODES, range(5), range(5))]
    plan = dict(request_commit=REQUEST, learner=args.learner, encoding_sha256=encoding_hash,
        driver_sha256=sha(Path(__file__)), request94_fit_sha256=sha(PARENT),
        original_knn_sha256=sha(HERE.parent / "synrfp_exp" / "models.py"), mlp_params=MLP.PARAMS,
        knn_params=dict(k=5, block=256, metric="binary_tanimoto"), threads=args.threads,
        jobs=len(jobs), packages={k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "torch")})
    path = root / "FIT_PLAN.json"
    if path.exists():
        check(read(path) == plan, f"Changed fit plan {path}")
    else:
        write_json(path, plan)
    binding = sha(path)
    STATE.update(root=root, plan_hash=binding, endpoints=endpoints, learner=args.learner, threads=args.threads)
    if args.learner == "mlp":
        MLP.STATE.update(root=root / "request94_mlp", plan_hash=binding, endpoints=endpoints)
    Random(96).shuffle(jobs)
    print(f"Starting {len(jobs)} {args.learner} cells using {args.jobs} workers", flush=True)
    init = MLP.init_worker if args.learner == "mlp" else None
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init) as pool:
        for completed, future in enumerate(as_completed(pool.submit(run_job, job) for job in jobs), 1):
            future.result()
            if completed % 10 == 0 or completed == len(jobs):
                print(f"{args.learner} {completed}/{len(jobs)} complete, {monotonic() - start:.1f}s", flush=True)
    write_json(root / "FIT_COMPLETE.json", dict(plan_sha256=binding, jobs=len(jobs),
               workers=args.jobs, wall_seconds=monotonic() - start))


if __name__ == "__main__":
    main()
