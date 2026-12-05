"""Replay byte-matched archived unbalanced kNN cells into the active Request 96 grid."""
import argparse
from itertools import product
import os
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from encode96 import ARMS, CONFIG, HERE, MODES, RUNS, check, checked, read, sha, write_json
from fit96 import result_path

FEATURES = Path("/var/tmp/synrfp-labhhc4-storage/runs/classification_r2_2048_v1/features")
SOURCES = {"schneider": "schneider_u", "uspto50k": "uspto_50k_u"}
PUBLISHED = HERE.parent / "65_default_optimal/publication_metadata/default_optimal_v1"
KINDS = {"delta": ("synrfp_default", "d"), "delta_union": ("synrfp_optimal", "du")}


def find_artifact(path, receipt, name, folder=None):
    locations = receipt.get("artifacts_sha256", receipt.get("artifacts", {}))
    hits = [(k, v) for k, v in locations.items() if Path(k).name == name]
    check(len(hits) == 1, f"Missing archived {name}: {path}")
    relative, h = hits[0]
    return checked((folder / relative) if folder is not None else (path.parent / Path(relative).name), h)


def decode(row, mode, test, y, ids, code, fp_hash):
    path = checked(row.source_result_path, row.source_result_sha256)
    result = read(path)
    if mode == "delta":
        check(result["feature_sha256"] == fp_hash and result["split_sha256"] == row.split_sha256 and
              result["model"] == "knn", f"Invalid default kNN source {path}")
        filename = f"{CONFIG}-{mode}__knn_predictions.npz"
        predictions = find_artifact(path, result, filename)
        fields = ("source_row", "y", "r_id")
    else:
        ident = result["identity"]
        check(ident["feature_sha256"] == fp_hash and ident["split_sha256"] == row.split_sha256 and
              ident["task"]["model"] == "knn" and result["full_search_query_replay"],
              f"Invalid pooled kNN source {path}")
        folder = Path(result["attempt_directory"])
        rows = find_artifact(path, result, "rows.npz", folder)
        with np.load(rows, allow_pickle=False) as data:
            check(np.array_equal(data["outer"], np.flatnonzero(code != 2)) and
                  np.array_equal(data["test"], test), f"Different neighbor search order {path}")
        predictions = find_artifact(path, result, "test_predictions.npz", folder)
        fields = ("source_positions", "observed", "row_ids")
    with np.load(predictions, allow_pickle=False) as data:
        check(np.array_equal(data[fields[0]], test) and np.array_equal(data[fields[1]], y[test]) and
              np.array_equal(data[fields[2]], ids[test]), f"Archived target rows differ {path}")
        pred = data["predictions"].astype(np.int64)
    check(pred.shape == test.shape and np.isin(pred, y).all() and
          np.isclose(matthews_corrcoef(y[test], pred), float(row.mcc), rtol=0, atol=1e-12),
          f"Cannot replay archived kNN score {path}")
    return pred, str(predictions), sha(predictions)


def fit_key(g):
    return (g.dataset.removesuffix("_ub"), "ub", g.configuration.removeprefix(CONFIG + "-"),
            int(g.repeat), int(g.fold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    learner = root / "knn"
    stage = root / "knn_archive_stage"
    stage.mkdir(exist_ok=True)
    plan_hash = sha(learner / "FIT_PLAN.json")
    plan = read(learner / "FIT_PLAN.json")
    encoding = read(checked(root / "ENCODING_COMPLETE.json", plan["encoding_sha256"]))
    old = RUNS / "default_optimal_benchmark_v1"
    ref = read(checked(old / "plan.json", read(old / "plan_seal.json")["sha256"]))
    key = "classification/cells.csv"
    file = checked(PUBLISHED / key, read(PUBLISHED / "COMPLETE.json")["exported_outputs_sha256"][key])
    table = pd.read_csv(file, keep_default_na=False, low_memory=False)
    relevant = table[(table.dataset.isin([s + "_ub" for s in SOURCES])) &
                     (table.method.isin([v[0] for v in KINDS.values()])) & (table.model == "knn") &
                     (table.protocol == "grouped_5_repeats_5_folds") & (table.status == "complete")]
    check(len(relevant) == 100, "Incomplete unbalanced kNN release grid")
    inventory = {}
    overlap = 0
    for dataset, source in SOURCES.items():
        bind = encoding["datasets"][dataset]
        with np.load(checked(root / f"selectors_{dataset}.npz", bind["selector_sha256"]), allow_pickle=False) as z:
            selectors = dict(z)
        y, subset, ids = (selectors[k] for k in ("target", "subset", "row_id"))
        feat = next(row for row in encoding["counts"] if row["dataset"] == dataset and row["arm"] == "ub")
        with np.load(checked(root / f"features_{dataset}_ub.npz", feat["features_sha256"]), allow_pickle=False) as z:
            encoded = dict(z)
        for mode, (method, array) in KINDS.items():
            config = f"{CONFIG}-{mode}"
            if mode == "delta":
                location = FEATURES / source / f"{config}.npz"
                digest = sha(location)
            else:
                info = ref["features"][f"classification__{source}__{config}"]
                location = Path(info["path"])
                digest = sha(location)
            with np.load(location, allow_pickle=False) as z:
                check(np.array_equal(z["X"], encoded[array]) and np.array_equal(z["ok"], encoded["d_key"] >= 0),
                      f"Fingerprint bits or refusal mask differ: {dataset}/{mode}")
            rows = relevant[(relevant.dataset == dataset + "_ub") & (relevant.method == method)]
            for old_row in rows.itertuples(index=False):
                job = fit_key(old_row)
                check(job[:3] == (dataset, "ub", mode), "Unexpected configuration in release")
                *_, repeat, fold = job
                label = f"r{repeat}_f{fold}"
                code = selectors[label]
                check(old_row.split_sha256 == bind["partitions"][label]["sha256"],
                      f"Different released split {job}")
                test = np.flatnonzero(code == 2)
                prediction, native, native_hash = decode(old_row, mode, test, y, ids, code, digest)
                final = result_path(learner, job)
                inventory[job] = dict(archive_path=native, archive_sha256=native_hash,
                    result_sha256=old_row.source_result_sha256, feature_sha256=digest,
                    split_sha256=old_row.split_sha256)
                if final.exists():
                    with np.load(checked(final.with_name("predictions.npz"), read(final)["predictions_sha256"]),
                                 allow_pickle=False) as observed:
                        check(np.array_equal(observed["prediction"], prediction), f"Current kNN tie replay differs: {job}")
                    overlap += 1
                    continue
                path = result_path(stage, job)
                path.parent.mkdir(parents=True, exist_ok=True)
                masks = [np.ones(len(test), dtype=bool), subset[test]]
                scores = {scope: dict(n_test=int(mask.sum()),
                    mcc=float(matthews_corrcoef(y[test][mask], prediction[mask])))
                    for scope, mask in zip(("full", "ub_reactants_in_b"), masks)}
                pred_file = path.with_name("predictions.npz")
                np.savez_compressed(pred_file, test=test, prediction=prediction)
                write_json(path, dict(job=list(job), plan_sha256=plan_hash, dataset=dataset, arm="ub", mode=mode,
                    repeat=repeat, fold=fold, configuration=CONFIG, learner="knn", n_train=int((code != 2).sum()),
                    n_validation=0, n_test=len(test), n_test_refused=int((encoded["d_key"][test] < 0).sum()),
                    predictions_sha256=sha(pred_file), metrics=scores, seconds=0.0,
                    origin="archived_study65_knn", archived=inventory[job]))

    # The running ProcessPool submits the original shuffled grid in order. With
    # three workers it can have up to three executing and four queued cells
    # beyond the completed receipts. Keep an additional 25-cell margin and
    # publish only the far tail, using directory renames. No workers restart.
    jobs = [(d, arm, mode, rep, fold) for d, arms in ARMS.items() for arm, mode, rep, fold
            in product(arms, MODES, range(5), range(5))]
    Random(96).shuffle(jobs)
    completed = len(list((learner / "results").glob("*/*/*/*/result.json")))
    imported = []
    for job in jobs[completed + 32:]:
        source = result_path(stage, job)
        target = result_path(learner, job)
        if job not in inventory or not source.exists() or target.parent.exists():
            continue
        target.parent.parent.mkdir(parents=True, exist_ok=True)
        os.rename(source.parent, target.parent)
        imported.append(list(job))
    write_json(root / "KNN_ARCHIVE_REUSE.json", dict(eligible=len(inventory), replayed_current=overlap,
        imported=len(imported), imported_jobs=imported, main_completed_before_import=completed,
        verified_archive_sources=[{"job": list(k), **v} for k, v in sorted(inventory.items())]))
    print(f"Verified {len(inventory)} archive cells, {overlap} matched current predictions, imported {len(imported)} pending cells", flush=True)


if __name__ == "__main__":
    main()
