"""Evaluate separate side sketches on the frozen Study 65 classification splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import pandas as pd

from publish import json_write, require, sha


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NATIVE_REPO = REPO.with_name("SynRFP")
RUNS = Path.home() / ".local/share/synrfp-runs"
NATIVE_FEATURES = Path("/var/tmp/synrfp-labhhc4-storage/runs/classification_r2_2048_v1/features")
ENCODING_PYTHON = Path.home() / "anaconda3/envs/synrfp/bin/python"
REQUEST = "75da64b3ca4f4659b504d40bbf98c54622bdab86"
PLAN_HASH = "a2039c8234a4785cdf198402a0ba5c44eda63a51ecf767063d54d55195ad2130"
RELEASE_HASH = "69129717a84e257228bed73293c8c49f9cd2fd58b7f39ba786df69f00b60807d"
D = "synrfp-wl-r2-b2048-parity-delta"
DU = "synrfp-wl-r2-b2048-parity-delta_union"
FAMILY = "classification"
TOLERANCE = .003
RESERVE = 40 * 1024**3
EXTERNAL_RUN = Path("/var/tmp/synrfp-labhhc4-storage/runs/request102b_external_amended_v2")
# Include the largest verified 102 state dict plus filesystem overhead.
EXTERNAL_FIT_BYTES = 4_280_320
REPAIRED = (209037, 220931, 221885)
STATE = {}
LOCKED_SOURCES = {
    "44_task_preset_comparison/classification.py": "6504b9754026a00f988a01441684094761dd79042265eb06322b3bc1c9505518",
    "51_encoder_coverage_repair/adapter.py": "a8ccde86fd7d5c96a9b883bbd84adaaebe96240f3cd1914af59cfe679bdf4684",
    "12_validation/crxnfp_full_worker.py": "fb7d45742aa62885314f372fe5360f773e5e9cbda5e968925f4ea0eb0770c32f",
    "20_focused_factorial/encode_factorial.py": "b9d1e1fc82b1e702bcbb2cef7c513c2b6389ed0dd23b20c520bfbe78fdc7231a",
}


def checked(path, digest):
    path = Path(path)
    require(sha(path) == digest, f"Changed sealed input: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = util.spec_from_file_location(name, path)
    value = util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def write_same(path, value):
    if path.exists():
        require(read(path) == value, f"Changed {path}")
    else:
        json_write(path, value)


def disk_guard(path, allowance=128 * 1024**2):
    external_budget = 0
    if STATE.get("overlap") and not (STATE["runtime"] / "ADMITTED.json").exists():
        closed = sum(1 for placement in ("primary", "sensitivity")
                     for _ in (EXTERNAL_RUN / placement / "fits").rglob("result.json"))
        external_budget = max(0, 3900 - closed) * EXTERNAL_FIT_BYTES
    require(shutil.disk_usage(path).free >= RESERVE + allowance + external_budget,
            f"Insufficient storage above 40 GiB on {path}, allowing {(external_budget + allowance) / 1024**3:.2f} GiB for pending writes")


def worker_limit(jobs):
    if STATE["overlap"] and not (STATE["runtime"] / "ADMITTED.json").exists():
        return min(jobs, 3)
    return jobs


def native_sources():
    source_paths = {name: checked(NATIVE_REPO / "Experiments" / name, digest)
                    for name, digest in LOCKED_SOURCES.items()}
    helpers = module("request103_classification44", source_paths["44_task_preset_comparison/classification.py"])
    encoder = module("request103_factorial20", source_paths["20_focused_factorial/encode_factorial.py"])
    repair = module("request103_coverage51", source_paths["51_encoder_coverage_repair/adapter.py"])
    return helpers, encoder, repair


def read_archives(plan):
    release = REPO / "Experiments/65_default_optimal/publication_metadata/default_optimal_v1/classification/cells.csv"
    frame = pd.read_csv(checked(release, RELEASE_HASH))
    frame = frame.loc[frame.method.isin(("synrfp_default", "synrfp_optimal"))]
    require(len(frame) == 1400 and not frame.duplicated(["dataset", "model", "method", "seed"]).any(),
            "Missing or duplicate Study 65 classification anchors")
    rows = {}
    for row in frame.itertuples(index=False):
        arm = "D" if row.method == "synrfp_default" else "DU"
        panel = plan["panels"][row.dataset]
        require(row.configuration == (D if arm == "D" else DU), "Wrong release configuration")
        require(row.model in ("mlp", "knn") and 0 <= row.seed < 25, "Wrong release fit key")
        native = read(checked(row.source_result_path, row.source_result_sha256))
        feature = native.get("identity", native)["feature_sha256"]
        require(int(native["seed"]) == row.seed and native["dataset"] == row.dataset and native["model"] == row.model and
                np.isclose(native["mcc"], row.mcc, rtol=0, atol=1e-12), "Native result identity differs")
        split_hash = native.get("identity", native)["split_sha256"]
        require(row.split_sha256 == split_hash == panel["split_sha256"][str(row.seed)], "Released selectors differ")
        for field in ("n_train", "n_test"):
            require(native[field] == getattr(row, field), f"Released {field} differs")
        recovery = row.n_unfeaturised_test - native["n_unfeaturised_test"]
        require(0 <= recovery <= (len(REPAIRED) if row.dataset == "tpl_b" else 0),
                "Unexpected refusal count discrepancy")
        rows[row.dataset, row.model, arm, row.seed] = dict(
            feature_sha256=feature, split_sha256=split_hash, mcc=float(row.mcc), n_train=int(row.n_train),
            n_test=int(row.n_test), n_unfeaturised_test=native["n_unfeaturised_test"],
            repaired_test_rows=int(recovery),
            runtime_seconds=native.get("elapsed_seconds"), metric_source="study65_release",
            source_result_sha256=row.source_result_sha256,
        )
    return rows


def setup_source(source, plan, study22, archives):
    archive = RUNS / "coverage_refits_v1/features/tpl_b" if source == "tpl_b" else NATIVE_FEATURES / source
    d_path = archive / f"{D}.npz"
    du = plan["sources"][source]
    du_path = checked(du["feature_path"], du["feature_sha256"])
    d_hashes = {row["feature_sha256"] for (dataset, _, arm, _), row in archives.items()
                if plan["panels"][dataset]["source"] == source and arm == "D"}
    require(len(d_hashes) == 1, f"More than one published D cache for {source}")
    d_sha = d_hashes.pop()
    checked(d_path, d_sha)
    require({row["feature_sha256"] for (dataset, _, arm, _), row in archives.items()
             if plan["panels"][dataset]["source"] == source and arm == "DU"} == {du["feature_sha256"]},
            "Published D+U cache binding differs")
    source_path = study22["sources"][source]["table"]
    source_table = pd.read_csv(checked(source_path, study22["pinned_files"][source_path]),
                               dtype={"row_id": str}, keep_default_na=False)
    with np.load(d_path, allow_pickle=False) as x, np.load(du_path, allow_pickle=False) as y:
        arrays = {"D": x["X"], "DU": y["X"]}
        ok = x["ok"]
        require(np.array_equal(ok, y["ok"]) and ok.dtype == np.bool_, "Comparator masks differ")
        require(len(ok) == len(source_table) and np.array_equal(source_table.source_position, np.arange(len(ok))),
                "Full source positions differ")
        for pack in (x, y):
            if "row_ids" in pack.files:
                require(np.array_equal(pack["row_ids"].astype(str), source_table.row_id), "Feature row IDs changed")
        for array in arrays.values():
            require(array.shape == (len(ok), 256) and array.dtype == np.uint8 and not array[~ok].any(),
                    "Invalid packed comparison bits")
    if source == "tpl_b":
        old_d = Path(study22["sources"][source]["features"][D])
        meta = read(d_path.with_suffix(".json"))
        checked(old_d, meta["original_sha256"])
        with np.load(old_d, allow_pickle=False) as z:
            require(tuple(np.flatnonzero(ok & ~z["ok"])) == REPAIRED and not np.any(z["ok"] & ~ok),
                    "Unexpected scope of TPL balanced input repair")
    return source_table, arrays, ok, {"D": (d_path, d_sha), "DU": (du_path, du["feature_sha256"])}


def encode_chunk(interval):
    start, stop = interval
    encoder = STATE["encoder"]
    repair = STATE["repair"]
    new = np.zeros((stop - start, 256), dtype=np.uint8)
    packed = encoder._packed
    tokenizer = encoder._tokenizer("wl", encoder.NODE_ATTRS, encoder.EDGE_ATTRS)
    for pos in range(start, stop):
        if not STATE["ok"][pos]:
            continue
        rxn = STATE["rxn"][pos]
        if STATE["source"] == "tpl_b" and pos in REPAIRED:
            graph = repair.reaction(rxn, "tpl_dative")
        else:
            graph = encoder._reaction(rxn, "classification")
        left, right = (tokenizer.tokens_graph(side, 2) for side in (graph.reactant, graph.product))
        d = packed(left, right, "parity", 2048, "delta")
        du = np.concatenate((packed(left, right, "parity", 1024, "delta"),
                             packed(left, right, "parity", 1024, "union")))
        require(np.array_equal(d, STATE["references"]["D"][pos]) and
                np.array_equal(du, STATE["references"]["DU"][pos]),
                f"Historical bit replay failed: {STATE['source']} row {pos}")
        new[pos - start] = np.concatenate((packed(left, {}, "parity", 1024, "union"),
                                         packed(right, {}, "parity", 1024, "union")))
    return start, new


def source_sides(out, source, frame, arrays, ok, bindings, jobs, encoder, repair):
    path = out / f"{source}-sides.npz"
    receipt = path.with_suffix(".json")
    identity = dict(source=source, rows=len(frame), placeholders=int((~ok).sum()),
                    reference_sha256={arm: value[1] for arm, value in bindings.items()},
                    source_identity_sha256=STATE["source_identities"][source], implementation_sha256=sha(Path(__file__)))
    if receipt.exists():
        proof = read(receipt)
        require(proof["identity"] == identity, f"Changed feature plan for {source}")
        checked(path, proof["sha256"])
    else:
        disk_guard(out, len(frame) * 260 + 128 * 1024**2)
        STATE.update(encoder=encoder, repair=repair, source=source, ok=ok, references=arrays,
                     rxn=frame.rxn.to_numpy(dtype=str))
        batch_size = 4096
        intervals = [(start, min(len(frame), start + batch_size)) for start in range(0, len(frame), batch_size)]
        values = np.zeros((len(frame), 256), np.uint8)
        with ProcessPoolExecutor(max_workers=min(jobs, len(intervals)), mp_context=mp.get_context("fork")) as pool:
            for start, block in pool.map(encode_chunk, intervals):
                values[start:start + len(block)] = block
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, X=values, ok=ok)
        os.replace(temporary, path)
        proof = {"identity": identity, "sha256": sha(path), "all_comparable_bits_replayed": True,
                 "packages": {key: version(key) for key in ("rdkit", "synkit", "numpy")}}
        json_write(receipt, proof)
    return path, proof["sha256"]


def knn(packed, source_positions, train, test, labels):
    from synrfp_exp.models import similarity_topk, _vote
    from threadpoolctl import threadpool_limits

    reference = np.unpackbits(packed[source_positions[train]], axis=1).astype(np.float32)
    query = np.unpackbits(packed[source_positions[test]], axis=1).astype(np.float32)
    with threadpool_limits(limits=STATE["threads"]):
        indices, _ = similarity_topk(query, reference, 5, tanimoto=True, block=256)
    return _vote(labels[train][indices])


def lightweight_predictions(path, predictions):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, predictions=predictions)
    os.replace(temp, path)


def fit(job):
    dataset, learner, arm, seed = job
    bindings, helpers, panel, codes, labels, positions = (STATE[k] for k in
        ("bindings", "helpers", "panel", "codes", "labels", "positions"))
    code = codes[seed]
    train, _, test = helpers.selectors(code, learner)
    path, feature_hash = bindings[arm]
    root = STATE["local"] / dataset / learner / arm / f"s{seed}"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "result.json"
    identity = dict(arm=arm, seed=seed, learner=learner, dataset=dataset, feature_sha256=feature_hash,
                    panel_sha256=panel["table_sha256"], split_sha256=panel["split_sha256"][str(seed)],
                    plan_sha256=STATE["plan_sha256"], device=STATE["device"], threads=STATE["threads"])
    if marker.exists():
        result = read(marker)
        require(result["identity"] == identity, "Changed classification fit")
        for name, digest in result["outputs_sha256"].items():
            checked(root / name, digest)
        with np.load(root / "predictions.npz", allow_pickle=False) as saved:
            score = helpers.metrics(labels[test], saved["predictions"])
        require(all(np.isclose(value, result[key], rtol=0, atol=1e-12) for key, value in score.items()),
                "Saved score replay differs")
        return result
    disk_guard(root)
    start = monotonic()
    outputs = {}
    if learner == "mlp":
        import torch

        torch.set_num_threads(STATE["threads"])
        torch.use_deterministic_algorithms(True)
        if STATE["device"] == "cuda:0":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats(0)
        attempt = root / f"attempt-{len(list(root.glob('attempt-*'))) + 1:04d}"
        attempt.mkdir()
        fit_plan = dict(panels={dataset: {"source": "input"}},
                        sources={"input": {"feature_path": str(path), "feature_sha256": feature_hash}})
        fit_task = {"dataset": dataset, "model": learner, "seed": seed}
        classes, _, _, _ = helpers.prepare_mlp_job(fit_plan, fit_task, STATE["panel_frame"], code, attempt)
        stats = helpers.adapted_main_train(cpu=STATE["device"] == "cpu")(attempt, STATE["device"])
        predictions = classes[helpers.replay_weights(attempt, STATE["device"])]
        weights = attempt / "best_weights.npz"
        outputs[str(weights.relative_to(root))] = sha(weights)
        for name in ("state.npz", "selection.npz", "rows.npz", "preprocessing.npz", "predictions.npy", "job.json"):
            (attempt / name).unlink()
        training = {"epochs": stats["epochs"], "fit_seconds": stats["fit_seconds"]}
    else:
        predictions = knn(STATE["features"][arm], positions, train, test, labels)
        training = {}
    prediction_path = root / "predictions.npz"
    lightweight_predictions(prediction_path, predictions)
    outputs[prediction_path.name] = sha(prediction_path)
    result = dict(identity=identity, outputs_sha256=outputs, metric_source="request103_fit",
                  runtime_seconds=monotonic() - start, n_train=len(train), n_test=len(test),
                  n_unfeaturised_test=int((~STATE["ok"][positions[test]]).sum()),
                  split_sha256=identity["split_sha256"], **helpers.metrics(labels[test], predictions), **training)
    json_write(marker, result)
    print(dataset, learner, arm, seed, result["mcc"], flush=True)
    return result


def runs(tasks, jobs, learner, native_device):
    if not tasks:
        return []
    if learner == "mlp" and native_device != "cpu":
        return [fit(job) for job in tasks]
    with ProcessPoolExecutor(max_workers=min(len(tasks), jobs), mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(fit, tasks))


def evaluate_panel(dataset, panel, arrays, ok, bindings, archives, helpers, cpu, device, decisions):
    frame = pd.read_csv(checked(panel["table"], panel["table_sha256"]), dtype={"row_id": str})
    positions = frame.source_position.to_numpy(dtype=np.int64)
    labels = frame.y.to_numpy()
    require(np.array_equal(frame.dataset_position, np.arange(panel["n"])) and np.array_equal(
        frame.row_id, STATE["source_row_ids"][positions]), "Matched panel positions or IDs differ")
    codes = {seed: np.load(checked(panel["split_paths"][str(seed)], panel["split_sha256"][str(seed)]), allow_pickle=False)
             for seed in range(25)}
    require(all(len(code) == panel["n"] for code in codes.values()), "Wrong panel split size")
    for (_, learner, _, seed), record in archives.items():
        train, _, test = helpers.selectors(codes[seed], learner)
        require(len(train) == record["n_train"] and len(test) == record["n_test"] and
                int((~ok[positions[test]]).sum()) == record["n_unfeaturised_test"], "Replay cohort drift")
        require(record["repaired_test_rows"] == (int(np.isin(positions[test], REPAIRED).sum()) if dataset == "tpl_b" else 0),
                "Legacy refusal ledger differs from the repaired test positions")
    STATE.update(helpers=helpers, panel=panel, panel_frame=frame, codes=codes, labels=labels, positions=positions,
                 features=arrays, bindings=bindings, ok=ok, device=device)
    rows, replays = [], []
    for learner, name in (("mlp", "MLP"), ("knn", "kNN")):
        threads = 1 if STATE["overlap"] else min(2, cpu)
        STATE["threads"] = threads
        # Frame-aligned dense inputs and the float similarity workspace both grow with cohort size.
        bytes_per_feature = 16 if learner == "mlp" else 10
        memory_per_worker = 768 * 1024**2 + panel["n"] * 2048 * bytes_per_feature
        workers = max(1, min(worker_limit(cpu) // threads, (60 * 1024**3) // memory_per_worker))
        for arm in ("D", "DU") if decisions is None else ("D", "DU", "sides"):
            candidates = [(dataset, learner, arm, seed) for seed in range(25)]
            release = [archives[(dataset, learner, arm, seed)] for seed in range(25)] if arm != "sides" else None
            if decisions is None:
                initial = runs(candidates[:5], workers, learner, device)
                observed = float(np.mean([row["mcc"] for row in initial]))
                expected = float(np.mean([row["mcc"] for row in release[:5]]))
                use_release = abs(observed - expected) <= TOLERANCE
                replays.append(dict(family=FAMILY, dataset=dataset, learner=name, arm=arm, metric="mcc",
                                    replay_splits=5, released_mean=expected, replayed_mean=observed,
                                    tolerance=TOLERANCE, decision="release_replayed" if use_release else "refit_after_replay"))
                continue
            if arm == "sides":
                retained = runs(candidates, workers, learner, device)
            elif decisions[dataset, name, arm]["decision"] == "release_replayed":
                retained = release
            else:
                retained = runs(candidates, workers, learner, device)
            for seed, record in enumerate(retained):
                split = f"r{seed // 5}_f{seed % 5}"
                rows.append(dict(family=FAMILY, dataset=dataset, learner=name, arm=arm, split=split, block=split,
                                 mcc=record["mcc"], r2=None, rmse=None, mae=None, n_train=record["n_train"],
                                 n_test=record["n_test"], n_unfeaturised_test=record["n_unfeaturised_test"],
                                 runtime_seconds=record["runtime_seconds"],
                                 split_sha256=record["split_sha256"], metric_source=record["metric_source"]))
    return rows, replays


def traverse_sources(args, plan, study22, archives, features, native, decisions=None):
    helpers, encoder, repair = native
    rows, replays = [], []
    for source in plan["sources"]:
        if decisions is not None and not (features / f"{source}-sides.json").is_file():
            subprocess.run([str(ENCODING_PYTHON), "-u", __file__, "--out", str(args.out), "--jobs",
                            str(worker_limit(args.jobs)), "--encode-source", source],
                           check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        frame, arrays, ok, bindings = setup_source(source, plan, study22, archives)
        if decisions is not None:
            bindings["sides"] = source_sides(features, source, frame, arrays, ok, bindings, args.jobs, encoder, repair)
            with np.load(bindings["sides"][0], allow_pickle=False) as archive:
                arrays["sides"] = archive["X"]
                require(np.array_equal(archive["ok"], ok), "Side sketch mask changed")
        STATE["source_row_ids"] = frame.row_id.to_numpy(dtype=str)
        for dataset, panel in plan["panels"].items():
            if panel["source"] != source:
                continue
            release = {key: value for key, value in archives.items() if key[0] == dataset}
            cells, checks = evaluate_panel(dataset, panel, arrays, ok, bindings, release, helpers,
                                           args.jobs, STATE["device"], decisions)
            rows.extend(cells)
            replays.extend(checks)
    return rows, replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--cuda", action="store_true", help="The coordinator must hold the original device lease")
    parser.add_argument("--encode-source", help=argparse.SUPPRESS)
    args = parser.parse_args()
    early = args.out / "CLASSIFICATION_ADMITTED.json"
    overlap = early.is_file()
    admission_path = early if overlap else args.out / "ADMITTED.json"
    admission = read(admission_path)
    prerequisites = {"101G"} if overlap else {"101G", "102A"}
    require(admission["request_commit"] == REQUEST and set(admission["prerequisites"]) == prerequisites,
            "Request 103 prerequisites have not admitted classification")
    require(not overlap or (admission.get("dispatch") == "user_authorized_classification_overlap" and
                            admission.get("scope") == FAMILY and admission.get("cpu_during_overlap") == 3),
            "Concurrent classification requires its explicit admission")
    STATE.update(overlap=overlap, runtime=args.out)
    git_path = Path(__file__).relative_to(REPO)
    require(subprocess.check_output(["git", "-C", str(REPO), "show", f"{admission['worker_commit']}:{git_path}"])
            == Path(__file__).read_bytes(), "Classification worker differs from the admitted commit")
    device = "cuda:0" if args.cuda else "cpu"
    require(not args.cuda or (not overlap and admission.get("cuda_lease") is not None), "Classification CUDA was not admitted")
    root = args.out / FAMILY
    root.mkdir(exist_ok=True)
    features = root / "features"
    features.mkdir(exist_ok=True)
    native = native_sources()
    _, encoder, repair = native
    plan_path = checked(RUNS / "default_optimal_benchmark_v1/native/classification/plan.json", PLAN_HASH)
    study22 = read(RUNS / "all_endpoint_factorial_full_v1/plan.json")
    plan = read(plan_path)
    archives = read_archives(plan)
    STATE["source_identities"] = {sid: study22["pinned_files"][s["table"]] for sid, s in study22["sources"].items()}
    if args.encode_source:
        require(Path(sys.executable) == ENCODING_PYTHON and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                "Classification encoding requires the native CPU environment")
        source = args.encode_source
        frame, arrays, ok, bindings = setup_source(source, plan, study22, archives)
        source_sides(features, source, frame, arrays, ok, bindings, args.jobs, encoder, repair)
        return
    packages = {key: version(key) for key in ("numpy", "pandas", "torch", "scikit-learn", "rdkit", "synkit")}
    provenance = dict(request=REQUEST, admission_sha256=sha(admission_path), device=device,
                      user_authorized_overlap=overlap, overlap_threads_per_worker=1 if overlap else None,
                      releases={"classification_plan": PLAN_HASH, "study65_cells": RELEASE_HASH},
                      implementation_sha256=sha(Path(__file__)), packages=packages, native_sources=LOCKED_SOURCES,
                      models={"MLP": "study44 native adapter", "kNN": "binary Tanimoto k=5, native ordering and voting"})
    write_same(root / "PLAN.json", provenance)
    STATE.update(local=root / "fits", plan_sha256=sha(root / "PLAN.json"), device=device)
    sys.path.insert(0, str(NATIVE_REPO / "Experiments"))
    _, replay = traverse_sources(args, plan, study22, archives, features, native)
    require(len(replay) == 56, "Unexpected classification replay scope")
    write_same(root / "REPLAY_DECISIONS.json", {"plan_sha256": STATE["plan_sha256"], "decisions": replay})
    decisions = {(row["dataset"], row["learner"], row["arm"]): row for row in replay}
    rows, _ = traverse_sources(args, plan, study22, archives, features, native, decisions)
    require(len(rows) == 2100 and len(replay) == 56, "Unexpected classification closure")
    pd.DataFrame(rows).to_csv(root / "cells.csv", index=False)
    pd.DataFrame(replay).to_csv(root / "replay.csv", index=False)
    json_write(root / "COMPLETE.json", dict(status="complete", family=FAMILY, provenance=provenance,
               outputs_sha256={name: sha(root / name) for name in ("cells.csv", "replay.csv")}))
    print("Classification complete", flush=True)


if __name__ == "__main__":
    main()
