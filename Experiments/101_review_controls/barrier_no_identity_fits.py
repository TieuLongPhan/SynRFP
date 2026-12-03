"""Request 101H grouped barrier MLPs after excluding the 636 identity reactions."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RUNS = Path.home() / ".local/share/synrfp-runs"
ROOT30 = RUNS / "cross_task_factorial_v1"
ROOT47 = RUNS / "morgan_all_tasks_correction_v1"
ROOT56 = RUNS / "factorial_refresh_corrected_v1"
ROOT97 = HERE.parents[2] / "SynRFP-its-barriers"
DATASETS = {"sn2": 2361, "e2sn2": 3625}
RELEASE = "30a3f14392e46a73fcfa1f78e8ac81c28398a315"
NATIVE_WORKER = "90b422f46342b71edec20ece3248b1b2a380460939d81f0cd55c18e1519c5cf0"
FIT_COUNT = 2 * 18 * 2 * 5
PARTS = ("train", "validation", "test")
SPLITS = tuple(f"group_cv_f{fold}" for fold in range(5))
CPU_ADAPTER = ROOT97 / "Experiments/97_its_barriers/fit97.py"
CPU_ADAPTER_SHA256 = "0b2e29485b125fa8e3d577b6887f53e9fd92885e6ca74481cbcbd0c9854fb156"
STATE = {}
def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    path = Path(path)
    require(digest(path) == expected, f"Input digest changed: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare(out, mask_path, mask_digest):
    pin = checked(CPU_ADAPTER, CPU_ADAPTER_SHA256)
    manifest = {"request_revision": RELEASE, "backend": "torch_cpu", "fits": FIT_COUNT,
                "cpu_adapter_sha256": digest(pin), "runner_sha256": digest(__file__),
                "native_worker_sha256": NATIVE_WORKER, "inputs_sha256": {}, "cohorts": {}}

    def seal(path, expected=None):
        path = Path(path)
        manifest["inputs_sha256"][str(path)] = digest(path)
        if expected is not None:
            require(manifest["inputs_sha256"][str(path)] == expected, f"Input digest changed: {path}")
        return path

    masks = np.load(seal(mask_path, mask_digest), allow_pickle=False)
    plan30_pin = read(seal(ROOT30/"plan_seal.json"))["sha256"]
    plan47_pin = read(seal(ROOT47/"PLAN_READY.json"))["plan_sha256"]
    plan30, plan47 = (read(seal(root/"plan.json", pin))
                      for root, pin in ((ROOT30, plan30_pin), (ROOT47, plan47_pin)))
    require(plan47["original_plan30_sha256"] == plan30_pin, "Corrected Morgan lineage changed")
    receipt56 = read(seal(ROOT56/"COMPLETE.json"))
    require(receipt56["phase"] == "complete" and receipt56["all_keyed_cells_verified"],
            "Corrected factorial release is incomplete")
    release_table = ROOT56/"analysis/canonical_cells.csv"
    frame = pd.read_csv(seal(release_table, receipt56["outputs_sha256"][str(release_table)]),
                        low_memory=False)
    config = {name: spec for name, spec in plan30["configs"].items()
              if spec["mode"] in {"delta", "delta_union"}}
    designs = {(spec["tokenizer"], spec["radius"], spec["sketch"]) for spec in config.values()}
    require(len(designs) == 18 and len(config) == 36, "Wrong construction grid")
    manifests, data, tasks = [], {}, []
    for dataset, n in DATASETS.items():
        source = plan30["sources"][dataset]
        source47 = plan47["sources"][dataset]
        require(source["n"] == source47["n"] == n and source["table"] == source47["table"],
                f"Changed released cohort for {dataset}")
        table = Path(source["table"]).resolve()
        seal(table, plan30["pinned_files"][str(table)])
        require(plan47["pinned_files"][str(table)] == manifest["inputs_sha256"][str(table)],
                f"Corrected Morgan source differs for {dataset}")
        y = pd.read_csv(table, usecols=[source["target"]])[source["target"]].to_numpy(np.float64)
        keep = masks[dataset]
        require(keep.dtype == np.bool_ and y.shape == keep.shape == (n,) and np.isfinite(y).all()
                and np.count_nonzero(~keep) == 636, f"Wrong identity exclusion for {dataset}")
        selected = frame[frame.task.eq("barrier") & frame.dataset.eq(dataset) & frame.config.isin(config)]
        require(len(selected) == 180 and not selected.duplicated(["split", "config"]).any()
                and set(selected.split) == set(SPLITS), f"Wrong released cell grid for {dataset}")
        release = selected.set_index(["split", "config"])
        rows = {}
        parts_manifest = []
        for spec in source["splits"]:
            split = spec["name"]
            require(split in SPLITS, f"Wrong split protocol for {dataset}")
            original = seal(spec["original_path"], spec["original_sha256"])
            saved = seal(spec["path"], plan30["pinned_files"][str(Path(spec["path"]).resolve())])
            with np.load(saved, allow_pickle=False) as chosen, np.load(original, allow_pickle=False) as raw:
                require(set(chosen.files) == set(PARTS), f"Unknown archived selectors for {dataset}/{split}")
                unfiltered = {k: raw[k] if k in raw else raw["val"] for k in PARTS}
                for k in PARTS:
                    np.testing.assert_array_equal(chosen[k], unfiltered[k])
                members = np.concatenate(tuple(unfiltered.values()))
                np.testing.assert_array_equal(np.sort(members), np.arange(n))
                rows[split] = tuple(unfiltered[k][keep[unfiltered[k]]] for k in PARTS)
                counts = {f"{k}_kept": len(v) for k,v in zip(PARTS, rows[split], strict=True)}
                parts_manifest.append(dict(dataset=dataset, split=split, **counts))
        np.testing.assert_array_equal(np.sort(np.concatenate([rows[split][2] for split in SPLITS])),
                                      np.flatnonzero(keep))
        manifest["cohorts"][dataset] = {"source_rows": n, "kept_rows": int(keep.sum()),
                                          "excluded_identity_rows": 636, "partitions": parts_manifest}
        manifests.extend(parts_manifest)
        packed = {}
        receipts = {False: read(seal(ROOT30/"features"/dataset/"COMPLETE.json")),
                    True: read(seal(source47["feature_receipt"]))}
        for name, spec in config.items():
            morgan = spec["tokenizer"] == "morgan"
            feature = Path((source47 if morgan else source)["features"][name]).resolve()
            hashes = receipts[morgan]["files_sha256"]
            seal(feature, hashes[str(feature)])
            sidecar = feature.with_suffix(".json")
            meta = read(seal(sidecar, hashes[str(sidecar)]))
            plan_pin = plan47_pin if morgan else plan30_pin
            require(meta["spec"] == spec and meta["plan_sha256"] == plan_pin and meta["n_bits"] == 2048
                    and meta["input_sha256"] == manifest["inputs_sha256"][str(table)]
                    and meta["feature_sha256"] == hashes[str(feature)],
                    f"Unmatched packed feature provenance for {dataset}/{name}")
            if morgan:
                require(meta["tokenizer_profile"] == "synrfp-ecfp-count-v1",
                        f"Superseded Morgan cache for {dataset}/{name}")
            with np.load(feature, allow_pickle=False) as matrix:
                packed[name] = matrix["X"]
                require(packed[name].shape == (n, 256) and packed[name].dtype == np.uint8 and matrix["ok"].all(),
                        f"Incomplete packed feature cohort for {dataset}/{name}")
            for split in SPLITS:
                old = release.loc[(split, name)]
                result = read(seal(old.result_path, old.result_sha256))
                identity = result["identity"]
                split_path = next(part["path"] for part in source["splits"] if part["name"] == split)
                require(identity["params"] == source["params"] and identity["recipe"] == "property15"
                        and identity["native_worker_sha256"] == NATIVE_WORKER
                        and identity["plan_sha256"] == plan_pin and identity["feature_sha256"] == hashes[str(feature)]
                        and identity["split_sha256"] == manifest["inputs_sha256"][split_path]
                        and result["training_backend"] == "torch_cuda",
                        f"Original learner, split or features differ for {dataset}/{split}/{name}")
                tasks.append(dict(dataset=dataset, split=split, config=name, mode=spec["mode"],
                                  tokenizer=spec["tokenizer"], radius=spec["radius"], sketch=spec["sketch"],
                                  published_rmse=float(old.rmse)))
        data[dataset] = {"y": y, "packed": packed, "rows": rows, "params": source["params"]}
    require(len(tasks) == FIT_COUNT, "Wrong number of matched fits")
    masks.close()
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "AUDITED_FIT_PLAN.json"
    if plan_path.exists():
        require(read(plan_path) == manifest, "This output directory has another audit plan")
    else:
        write(plan_path, manifest)
    pd.DataFrame(manifests).to_csv(out/"barrier_no_identity_partition_counts.csv", index=False)
    return data, tasks, plan_path


def init_worker():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path = checked(CPU_ADAPTER, CPU_ADAPTER_SHA256)
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"dense", "regression"}]
    require(len(functions) == 2, "Changed audited CPU learner")
    scope = {"torch": torch, "nn": torch.nn, "np": np, "require": require}
    exec(compile(ast.Module(body=functions,type_ignores=[]), str(path), "exec"), scope)
    STATE["regression"], STATE["torch"] = scope["regression"], torch


def fit(task):
    started = perf_counter()
    dataset, split, config = (task[k] for k in ("dataset", "split", "config"))
    output = STATE["out"]/"models"/dataset/split/config
    receipt = output/"result.json"
    packed = STATE["data"][dataset]
    train, validation, test = packed["rows"][split]
    identity = task | dict(audited_plan_sha256=STATE["plan_sha256"],
                           n_train=len(train), n_validation=len(validation), n_test=len(test))
    if receipt.is_file():
        previous = read(receipt)
        require(all(previous[k] == v for k,v in identity.items()), f"Changed fit identity: {output}")
        for name, expected in previous["artifacts_sha256"].items():
            checked(output/name, expected)
        return previous
    require(shutil.disk_usage(output.parent if output.parent.exists() else STATE["out"]).free >= 40*1024**3,
            "Below 40 GiB storage reserve")
    y = packed["y"]
    pred, model = STATE["regression"](packed["packed"][config], train, validation, test,
                                       y[train], y[validation], packed["params"])
    require(pred.shape == test.shape and np.isfinite(pred).all(), f"Invalid model prediction: {output}")
    output.mkdir(parents=True, exist_ok=True)
    # Keep interrupted and complete fit files local. A new attempt gets its own directory.
    attempt = output / f"attempt-{len(list(output.glob('attempt-*')))+1:03d}"
    attempt.mkdir()
    STATE["torch"].save(model, attempt/"best_model.pt")
    np.save(attempt/"predictions.npy", pred)
    rmse = float(np.sqrt(np.mean(np.square(y[test] - pred))))
    result = identity | dict(rmse=rmse, epochs=int(model["epochs"]),
                             selected_epoch=int(model["selected_epoch"]), wall_seconds=perf_counter()-started,
                             artifacts_sha256={str(file.relative_to(output)): digest(file) for file in attempt.iterdir()})
    write(receipt, result)
    return result


def export(out, results, plan, seconds):
    fields = ["dataset","split","config","tokenizer","radius","sketch","mode","n_train","n_validation",
              "n_test","rmse","published_rmse","epochs","selected_epoch","wall_seconds"]
    scalar = pd.DataFrame(results)[fields].sort_values(["dataset","split","config"])
    key = ["dataset","tokenizer","radius","sketch","split"]
    paired = scalar.pivot(index=key, columns="mode", values=["rmse","published_rmse"])
    require(len(paired) == FIT_COUNT//2 and paired.notna().all().all(), "Incomplete matched fit grid")
    summaries = []
    for dataset, rows in paired.groupby(level="dataset"):
        rmse_d, rmse_du = rows.rmse[["delta","delta_union"]].mean()
        old_d, old_du = rows.published_rmse[["delta","delta_union"]].mean()
        # The paper used one denominator per endpoint, shared across designs.
        summaries.append(dict(dataset=dataset, designs=18, folds=5, fits=180, d_rmse=rmse_d, du_rmse=rmse_du,
                              rmse_reduction_pct=100*(rmse_d-rmse_du)/rmse_d,
                              published_d_rmse=old_d, published_du_rmse=old_du,
                              published_rmse_reduction_pct=100*(old_d-old_du)/old_d))
    prefix = "barrier_no_identity_"
    scalar.to_csv(out/f"{prefix}cells.csv", index=False)
    pd.DataFrame(summaries).to_csv(out/f"{prefix}fit_summary.csv", index=False)
    complete = {"request_revision": RELEASE, "phase": "complete", "backend": "torch_cpu",
                "fits": FIT_COUNT, "paired_cells": FIT_COUNT//2, "wall_seconds": seconds,
                "plan_sha256": digest(plan), "packages": {k: version(k) for k in ("torch","numpy","pandas")},
                "outputs_sha256": {p.name: digest(p) for p in out.glob(f"{prefix}*.csv")}}
    write(out/"COMPLETE.json", complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--keep-mask", required=True, type=Path)
    parser.add_argument("--keep-mask-sha256", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Explicitly hide both CUDA devices")
    require(args.jobs > 0, "Choose a positive CPU worker count")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = perf_counter()
        data, jobs, plan = prepare(args.out, args.keep_mask, args.keep_mask_sha256)
        print(f"Audited {len(jobs)} fits from retained features and original selectors", flush=True)
        if args.audit_only:
            return
        STATE.update(data=data, out=args.out, plan_sha256=digest(plan))
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker) as pool:
            results = []
            for future in as_completed(pool.submit(fit, job) for job in jobs):
                results.append(future.result())
                if len(results) % 10 == 0:
                    print(f"{len(results)}/{FIT_COUNT} fits complete", flush=True)
        export(args.out, results, plan, perf_counter()-started)


if __name__ == "__main__":
    main()
