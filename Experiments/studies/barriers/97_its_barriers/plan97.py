"""Bind archived barrier partitions and replay D and D+U performance."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from encode97 import BASE, HERE, NEW_ARMS, Pins, REQUEST, TARGETS, digest, read, require, write

RELEASE = HERE.parent / "65_default_optimal/publication_metadata/default_optimal_v1"
BENCH_FEATURES = {"D": "synrfp-wl-r2-b2048-parity-delta", "DU": "synrfp-wl-r2-b2048-parity-delta_union"}
PHASES = ("train", "validation", "test")


def archived(result, folder, name, pins):
    anchors = result.get("artifacts_sha256", result.get("artifacts", {}))
    found = [(path, h) for path, h in anchors.items() if Path(path).name == name]
    require(len(found) == 1, f"Could not locate a single pinned {name} in {folder}")
    relative, h = found[0]
    return pins.use(folder / Path(relative), h)


def score(y, p):
    require(y.shape == p.shape and len(y) >= 2 and np.isfinite(p).all(), "Invalid scoring vectors")
    return dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))),
                mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)))


def release_record(row, pins):
    path = pins.use(row.source_result_path or row.result_path, row.source_result_sha256 or None)
    record = read(path)
    folder = Path(record.get("attempt_directory", path.parent))
    return record, folder


def read_selectors(path, n):
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in PHASES}
    joined = np.concatenate(list(out.values()))
    require(np.array_equal(np.sort(joined), np.arange(n)) and all(
        len(a) > 1 and a.dtype.kind in "iu" for a in out.values()), f"Bad selector roster {path}")
    return out


def selector_for(row, pins):
    record, folder = release_record(row, pins)
    selector = archived(record, folder, "rows.npz", pins)
    return pins.use(selector, row.split_sha256)


@lru_cache(maxsize=1)
def benchmark65_jobs(path):
    return {job["id"]: job for job in read(path)["jobs"]}


@lru_cache(maxsize=1)
def same_corrected_rgd1_bits(active, anchor):
    with np.load(active, allow_pickle=False) as a, np.load(anchor, allow_pickle=False) as b:
        return all(np.array_equal(a[key], b[key]) for key in ("X", "ok", "source_positions"))


def verify_rgd1_default(row, record, pins, replay_inputs):
    root = BASE / "coverage_refits_v1"
    plan_path = pins.use(root / "plan.json", read(pins.use(root / "plan_seal.json"))["sha256"])
    require(record["plan_sha256"] == pins.hashes[str(plan_path)] and record["dataset"] == "rgd1" and
            record["split"] == row.split, "Corrected RGD1 fit plan differs")
    plan = read_corrected_plan(plan_path)
    source = plan["features"][record["feature_id"]]
    require(source["original_sha256"] == row.feature_sha256, "Unexpected RGD1 original feature hash")
    actual = pins.use(source["path"], record["feature_sha256"])
    reference = Path(plan["features"][f"rgd1__{BENCH_FEATURES['D']}"]["path"])
    metadata = read(pins.use(reference.with_suffix(".json")))
    pins.use(reference, metadata["feature_sha256"])
    require(same_corrected_rgd1_bits(actual, reference), "Corrected RGD1 default bits differ from the replay anchor")
    if replay_inputs is not None:
        require(replay_inputs.get(str(reference)) == metadata["feature_sha256"],
                "Corrected RGD1 default archive was not replayed")


@lru_cache(maxsize=1)
def read_corrected_plan(path):
    return read(path)


def verify_feature(row, record, pins, replay_inputs):
    if row.method == "synrfp_default":
        if record["feature_sha256"] == row.feature_sha256:
            return
        require(row.dataset == "rgd1", "Published default artifact differs")
        verify_rgd1_default(row, record, pins, replay_inputs)
        return
    # The paper release copied the default feature hash to some optimal rows.
    # Bind the optimal job and its actual input through the sealed Study 65 plan.
    root = BASE / "default_optimal_benchmark_v1"
    plan = pins.use(root / "plan.json", read(pins.use(root / "plan_seal.json"))["sha256"])
    require(pins.hashes[str(plan)] == record["benchmark65_plan_sha256"], "Selected feature plan differs")
    job = benchmark65_jobs(plan)[record["benchmark65_id"]]
    require(job["config"] == row.configuration and job["dataset"] == row.dataset and
            job["row_key"][2] == row.split and job["feature_sha256"] == record["feature_sha256"],
            "Selected feature binding differs")
    path = pins.use(job["feature_path"], job["feature_sha256"])
    if replay_inputs is not None:
        require(replay_inputs.get(str(path)) == job["feature_sha256"],
                "Selected feature was not an encoding replay anchor")


def baseline_binding(row, pins, target, rows, mismatches, replay_inputs=None):
    if mismatches:
        return dict(reused=False, reason=f"fingerprint replay differed on {mismatches} rows")
    try:
        record, folder = release_record(row, pins)
        verify_feature(row, record, pins, replay_inputs)
        selectors = archived(record, folder, "rows.npz", pins)
        actual = read_selectors(selectors, len(target))
        require(all(np.array_equal(actual[k], rows[k]) for k in PHASES), "Prediction selectors differ")
        pred = archived(record, folder, "predictions.npy", pins)
        metrics = score(target[rows["test"]], np.load(pred, allow_pickle=False))
        require(all(np.isclose(metrics[k], float(getattr(row, k)), rtol=0, atol=1e-9) for k in metrics),
                "Stored predictions do not reproduce the published metrics")
        return dict(reused=True, prediction_path=str(pred), prediction_sha256=digest(pred), scores=metrics)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        return dict(reused=False, reason=str(exc))


def release_grid(frame, name):
    selected = frame[(frame.dataset == name) & (frame.status == "complete") &
                     (frame.method.isin(("synrfp_default", "synrfp_optimal")))]
    grid = {}
    for row in selected.itertuples(index=False):
        option = re.fullmatch(r"group_cv_f([0-4])", row.split)
        if option and row.protocol.endswith("group_kfold"):
            part = ("reactant_grouped", 0, int(option[1]))
        else:
            option = re.fullmatch(r"cv_r([0-4])_f([0-4])", row.split)
            if not option or not row.protocol.endswith("random_kfold"):
                continue
            part = ("random", int(option[1]), int(option[2]))
        arm = "D" if row.method == "synrfp_default" else "DU"
        require(row.configuration == BENCH_FEATURES[arm] and (part, arm) not in grid,
                f"Unexpected published baseline grid: {name}/{part}/{arm}")
        grid[part, arm] = row
    require(len(grid) == 60, f"Expected both arms on 30 release splits for {name}")
    return grid


def create_plan(root):
    pins = Pins()
    encoding = root / "encoding"
    code = read(pins.use(encoding / "ENCODING_COMPLETE.json"))
    enc_plan = read(pins.use(encoding / "ENCODING_PLAN.json", code["plan_sha256"]))
    require(enc_plan["request_commit"] == REQUEST and
            enc_plan["code_sha256"] == digest(HERE / "encode97.py"), "Encoding plan identity mismatch")
    released = read(pins.use(RELEASE / "COMPLETE.json"))
    address = "barrier/cells.csv"
    data = pd.read_csv(pins.use(RELEASE / address, released["exported_outputs_sha256"][address]),
                       keep_default_na=False, low_memory=False)
    parent = pins.plan(BASE / "cross_task_factorial_v1")
    profiles, total_reused, total_fits = {}, 0, 0
    for name in TARGETS:
        enc = code["datasets"][name]
        audit = enc["map_audit"]
        if audit["complete_map"] == 0:
            profiles[name] = dict(status="skipped_no_usable_maps", rows=audit["rows"], partitions=[])
            print(f"{name} skipped, no usable full maps", flush=True)
            continue
        option = pins.use(encoding / f"{name}.npz", enc["sha256"])
        with np.load(option, allow_pickle=False) as z:
            target = z["target"]
        grid = release_grid(data, name)
        parts = []
        for key in sorted({part for part, _ in grid}, key=lambda k: (k[0] == "random", *k[1:])):
            part, repetition, fold = key
            old_rows = {arm: grid[key, arm] for arm in BENCH_FEATURES}
            paths = {}
            for arm, row in old_rows.items():
                try:
                    paths[arm] = selector_for(row, pins)
                except (ValueError, KeyError, FileNotFoundError):
                    # One intact arm can bind the common split only when its
                    # digest is present in both published comparison rows.
                    continue
            require(paths, f"No verified archived partition: {name} {key}")
            selector = paths.get("D", paths.get("DU"))
            rows = read_selectors(selector, len(target))
            for arm, row in old_rows.items():
                counts = [int(float(getattr(row, k))) for k in ("ntrain", "nval", "ntest")]
                require(counts == [len(rows[k]) for k in PHASES], f"Published split counts differ: {name} {key} {arm}")
                if arm in paths:
                    got = read_selectors(paths[arm], len(target))
                    require(all(np.array_equal(rows[k], got[k]) for k in PHASES), f"Different folds for D/DU: {name} {key}")
                else:
                    require(digest(selector) == row.split_sha256, f"Missing matching selector digest: {name} {key} {arm}")
            old = {arm: baseline_binding(row, pins, target, rows, audit[f"{arm.lower()}_replay_mismatches"], enc_plan["input_sha256"])
                   for arm, row in old_rows.items()}
            for arm, row in old_rows.items():
                old[arm]["published_rmse"] = float(row.rmse)
            total_reused += sum(entry["reused"] for entry in old.values())
            total_fits += len(NEW_ARMS) + sum(not entry["reused"] for entry in old.values())
            parts.append(dict(protocol=part, repeat=repetition, fold=fold, source_split=old_rows["D"].split,
                        selector=str(selector), selector_sha256=digest(selector), baseline=old))
        coverage = {(p["protocol"], p["repeat"]): np.zeros(len(target), dtype=np.uint8) for p in parts}
        for p in parts:
            split = read_selectors(p["selector"], len(target))
            coverage[p["protocol"], p["repeat"]][split["test"]] += 1
        require(all((i == 1).all() for i in coverage.values()), f"Test coverage mismatch: {name}")
        profiles[name] = dict(status="ready", rows=len(target), units=parent["sources"][name]["units"],
                              recipe=parent["sources"][name]["recipe"], params=parent["sources"][name]["params"],
                              encoding=str(option), encoding_sha256=enc["sha256"], partitions=parts)
        print(name, "partitions 30, baseline scores reused", sum(
            a["reused"] for row in parts for a in row["baseline"].values()), flush=True)
    plan = dict(request_commit=REQUEST, encoder_manifest_sha256=digest(encoding / "ENCODING_COMPLETE.json"),
                source_sha256=pins.hashes, plan_driver_sha256=digest(__file__),
                profiles=profiles, baseline_scores_reused=total_reused, new_fits=total_fits)
    path = root / "FIT_PLAN.json"
    if path.exists():
        require(read(path) == plan, "Existing fit plan differs")
    else:
        write(path, plan)
    print(f"{total_reused} archived baselines, {total_fits} new fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    create_plan(args.root)
    print(f"Plan verified in {monotonic() - start:.1f}s", flush=True)
