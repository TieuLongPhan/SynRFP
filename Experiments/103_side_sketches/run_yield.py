"""Run the admitted Request 103 yield comparison using the Request 98 MLP and selectors."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from math import isfinite
from multiprocessing import get_start_method
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORKTREES = REPO.parent
NATIVE98 = WORKTREES / "SynRFP-continuous-default" / "Experiments/98_continuous_default"
NATIVE101 = WORKTREES / "SynRFP-review-controls" / "Experiments/101_review_controls"
RUNS = Path.home() / ".local/share/synrfp-runs"
ENCODE_PYTHON = Path.home() / "anaconda3/envs/synrfp/bin/python"
ENCODE_PACKAGES = ("numpy", "pandas", "rdkit", "synkit", "drfp")
RUN98 = RUNS / "request98_continuous_default_v2"
RUN93 = RUNS / "request93_yield_learner_v1"
EXPANDED = RUNS / "request101_review_controls_v1/g_expanded"
FILE102 = Path("Experiments/102_frozen_selection/publication_metadata/frozen_results_v1/B")
SHA98 = "d7039111c8dce496ebb97a5fb7d4475ba399d33f"
SHA98_PLAN = "b2d6b4d450d6b759fb0188fe67a290b2f64ddc21153dfdb69c264894a532f4cf"
SHA102_B = "f1888fa1f54b786fef3a1813c2e0bb933793401b"
SHA101_COMPARATOR = "5fc14b64a3d683f26c10b3374990b3aebc9e7d95"
PANELS = dict(bh_random=10, bh_published_ood=4, suzuki_random=10, uspto_grouped=5, ncs_cluster_ood=40)
COUNTS = dict(bh_classic=3955, suzuki_hte=5760, uspto_yield=143535, ncs_bh=27497)
LITERAL_USPTO = frozenset({6872, 92907, 132781})
ARMS = ("D", "DU", "sides")
METRICS = ("r2", "mae", "rmse")
REPLAY_TOLERANCE = .003
GIB = 1024 ** 3
FLOOR = 40 * GIB
STATE = {}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    require(sha(path) == expected, f"Changed pinned input {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj, *, immutable=False):
    if immutable and path.is_file():
        require(read(path) == obj, f"Changed yield run identity: {path}")
        return
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def git_blob(rev, path):
    return subprocess.check_output(["git", "-C", str(REPO), "show", f"{rev}:{path}"])


def reserve(path, margin=0):
    require(shutil.disk_usage(path).free >= FLOOR + margin, f"Insufficient space above 40 GiB reserve at {path}")


def pin_code():
    for name in ("prepare98.py", "fit98.py"):
        path = NATIVE98 / name
        require(path.read_bytes() == git_blob(SHA98, Path("Experiments/98_continuous_default") / name),
                f"Changed Request 98 code {path}")
    source = NATIVE101 / "yield_comparators.py"
    require(source.read_bytes() == git_blob(SHA101_COMPARATOR, Path("Experiments/101_review_controls/yield_comparators.py")),
            "The native side-sketch comparator has changed")
    sys.path.extend((str(NATIVE98), str(NATIVE101)))


def initialize_fit():
    from fit98 import initialize

    initialize()


def encoding_batch(task):
    from prepare98 import adapters, pack
    from yield_comparators import side_sketch

    start, left, right, exceptional = task
    native, _, boundary = adapters()
    out = {arm: np.empty((len(left), 256), dtype=np.uint8) for arm in ARMS}
    for i, (lhs, rhs) in enumerate(zip(left, right, strict=True)):
        graph = boundary.graph if start + i in exceptional else native._graph
        pair = native.Reaction.from_graph(graph(lhs), graph(rhs))
        r, p = (native.TOKENIZER.tokens_graph(m, 2) for m in (pair.reactant, pair.product))
        out["D"][i] = pack(native, r, p, 2048, "delta")
        out["DU"][i, :128] = pack(native, r, p, 1024, "delta")
        out["DU"][i, 128:] = pack(native, r, p, 1024, "union")
        out["sides"][i] = np.packbits(side_sketch(r, p))
    return start, out


def cohort(name, source98, source93, out, pool=None):
    plan_hash = STATE["plan_sha256"]
    table = check(source93["table"], source93["sha256"])
    index = out / f"{name}_features.json"
    destination = out / f"{name}_sides.npz"
    with np.load(check(source98["path"], source98["sha256"]), allow_pickle=False) as archive:
        data = {key: archive[key] for key in ("D", "DU", "y", "ids")}
    n = COUNTS[name]
    literal = LITERAL_USPTO if name == "uspto_yield" else frozenset()
    require(source93["n"] == source98["rows"] == n and
            source98["table_sha256"] == source93["sha256"] and sorted(literal) == source98["literal_source_positions"] and
            all(data[arm].shape == (n, 256) and data[arm].dtype == np.uint8 for arm in ("D", "DU")),
            f"Changed source cohort binding for {name}")
    if index.is_file():
        bound = read(index)
        require((bound["plan_sha256"], bound["rows"], bound["request98_feature_sha256"]) ==
                (plan_hash, n, source98["sha256"]), f"Changed retained side cache for {name}")
        with np.load(check(destination, bound["sha256"]), allow_pickle=False) as observed:
            data["sides"] = observed["sides"]
    else:
        require(pool is not None, f"Missing admitted encoder receipt for {name}")
        frame = pd.read_csv(table,
                            usecols=["row_id", "left", "right", "yield_pct"], dtype={"row_id": str})
        require(len(frame) == n and frame.row_id.is_unique and not frame.isna().any().any(),
                f"Incomplete released reactions in {name}")
        np.testing.assert_array_equal(frame.row_id.to_numpy(str), data["ids"])
        np.testing.assert_array_equal(frame.yield_pct.to_numpy(np.float64), data["y"])
        matrix = np.empty((n, 256), dtype=np.uint8)
        step = 256
        left, right = frame.left.to_numpy(str), frame.right.to_numpy(str)
        count = 0
        tasks = ((i, left[i:i+step], right[i:i+step], literal) for i in range(0, n, step))
        for begin, vectors in pool.map(encoding_batch, tasks, chunksize=1):
            require(begin == count, f"Incomplete side-sketch order for {name}")
            count += len(vectors["sides"])
            for arm in ("D", "DU"):
                np.testing.assert_array_equal(vectors[arm], data[arm][begin:count],
                                              err_msg=f"Changed archived {arm} bytes in {name} rows {begin}:{count}")
            matrix[begin:count] = vectors["sides"]
            if count % (step * 40) == 0 or count == n:
                print(f"{name} side-sketch and D/DU replay {count}/{n}", flush=True)
        require(count == n, f"Incomplete input coverage for {name}")
        reserve(out, 64 * 1024 ** 2)
        temp = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temp, sides=matrix)
        temp.replace(destination)
        bound = {"plan_sha256": plan_hash, "sha256": sha(destination), "rows": n,
                 "request98_feature_sha256": source98["sha256"], "table_sha256": source93["sha256"],
                 "literal_source_positions": sorted(literal), "exact_D_DU_replay_rows": n}
        write(index, bound, immutable=True)
        data["sides"] = matrix
    require(data["sides"].shape == (n, 256) and data["sides"].dtype == np.uint8, f"Wrong fingerprint shape in {name}")
    return data, bound


def selectors(part, y):
    from prepare98 import PARTS

    with np.load(check(part["selector"], part["selector_sha256"]), allow_pickle=False) as archive:
        rows = tuple(archive[key] for key in PARTS)
    counts = tuple(part[k] for k in ("n_train", "n_validation", "n_test"))
    combined = np.concatenate(rows)
    require(tuple(map(len, rows)) == counts and len(np.unique(combined)) == len(combined) and
            combined.min() >= 0 and combined.max() < len(y), f"Invalid frozen selectors in {part['split']}")
    train = rows[0]
    observed = float(y[train].mean()), float(y[train].std())
    observed = observed[0], observed[1] if observed[1] >= 1e-12 else 1.
    np.testing.assert_allclose(observed, (part["target_mean"], part["target_scale"]), rtol=0, atol=1e-12)
    return rows


def fit(job):
    from fit98 import metric, regression
    import torch

    part, arm = job
    identity = {k: part[k] for k in ("panel", "dataset", "split", "selector_sha256",
                                     "n_train", "n_validation", "n_test")}
    identity.update(arm=arm, backend="torch_cpu", plan_sha256=STATE["plan_sha256"],
                    side_feature_sha256=STATE["features_sha256"][part["dataset"]])
    folder = STATE["out"] / "fits" / part["panel"] / part["split"] / arm
    path = folder / "result.json"
    data = STATE["data"][part["dataset"]]
    y = data["y"]
    tr, va, te = selectors(part, y)
    if path.is_file():
        receipt = read(path)
        require(all(receipt[k] == v for k, v in identity.items()), f"Retained fit identity changed for {path}")
        require(set(receipt["artifacts_sha256"]) == {"best.pt", "predictions.npy"}, f"Fit artifacts incomplete at {path}")
        for name, expected in receipt["artifacts_sha256"].items():
            check(folder / name, expected)
        pred = np.load(folder / "predictions.npy", allow_pickle=False)
        np.testing.assert_allclose(list(metric(y[te], pred).values()), [receipt[k] for k in METRICS], rtol=0, atol=1e-12)
        return receipt
    start = monotonic()
    reserve(STATE["out"], 64 * 1024 ** 2)
    prediction, checkpoint = regression(data[arm], tr, va, te, y[tr], y[va], part["params"])
    measures = metric(y[te], prediction)
    reserve(STATE["out"], 64 * 1024 ** 2)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, folder / "best.tmp")
    (folder / "best.tmp").replace(folder / "best.pt")
    np.save(folder / "predictions.tmp.npy", prediction, allow_pickle=False)
    (folder / "predictions.tmp.npy").replace(folder / "predictions.npy")
    receipt = identity | measures | dict(runtime_seconds=monotonic()-start, epochs=checkpoint["epochs"],
                   selected_epoch=checkpoint["selected_epoch"],
                   artifacts_sha256={name: sha(folder / name) for name in ("best.pt", "predictions.npy")})
    write(path, receipt)
    return receipt


def key(part, arm):
    return part["panel"], part["split"], arm


def run_fits(jobs, workers, label):
    if not jobs:
        return {}
    keys = {key(part, arm) for part, arm in jobs}
    require(len(keys) == len(jobs), f"Duplicate {label} fits")
    done = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_fit) as pool:
        pending = {pool.submit(fit, (part, arm)): key(part, arm) for part, arm in jobs}
        for future in as_completed(pending):
            done[pending[future]] = future.result()
            if len(done) % 5 == 0 or len(done) == len(jobs):
                print(f"yield {label}: {len(done)}/{len(jobs)} verified fits", flush=True)
    return done


def release98(parts):
    path = NATIVE98 / "cells.csv"
    require(path.read_bytes() == git_blob(SHA98, Path("Experiments/98_continuous_default/cells.csv")),
            "Changed Request 98 scalar publication")
    complete = read(check(NATIVE98 / "COMPLETE.json", git_sha(SHA98, "Experiments/98_continuous_default/COMPLETE.json")))
    require(complete["fit_plan_sha256"] == SHA98_PLAN and sha(path) == complete["outputs_sha256"]["cells.csv"],
            "Request 98 scores do not bind to the input plan")
    cells = pd.read_csv(path, float_precision="round_trip").to_dict("records")
    release = {key(row, row["arm"]): row for row in cells}
    require(len(cells) == len(release) == 138, "Incomplete comparator publication for yield")
    for part in parts:
        for arm in ("D", "DU"):
            row = release[key(part, arm)]
            require(all(row[k] == part[k] for k in ("dataset", "panel", "split", "n_train", "n_validation", "n_test")) and
                    row["learner"] == "mlp" and all(isfinite(row[m]) for m in METRICS),
                    f"Unpaired released yield comparator {part['split']} {arm}")
    return release


def git_sha(commit, path):
    return sha256(git_blob(commit, path)).hexdigest()


def expanded_release(parts, data):
    from fit98 import metric

    feature = EXPANDED / "expanded_features.npz"
    if not feature.is_file():
        return {}, "local Request 102B features unavailable"
    with np.load(feature, allow_pickle=False) as saved:
        require(saved["plan_sha256"].item() == SHA98_PLAN and saved["script_sha256"].item() ==
                git_sha(SHA101_COMPARATOR, Path("Experiments/101_review_controls/yield_comparators.py")),
                "Expanded archived side sketches do not bind to the released source and encoder")
        np.testing.assert_array_equal(saved["concatenated_sides"], data["sides"])
    proof = json.loads(git_blob(SHA102_B, FILE102 / "EXPANDED_REPLAY.json"))
    blob = git_blob(SHA102_B, FILE102 / "expanded_cells.csv")
    require(proof["all_scores_replayed"] and proof["source_plan_sha256"] == SHA98_PLAN and
            proof["backend"] == "torch_cpu" and proof["holdouts"] == len(parts) == 40 and
            sha256(blob).hexdigest() == proof["outputs_sha256"]["expanded_cells.csv"],
            "Expanded scalar release is unpaired")
    released = pd.read_csv(BytesIO(blob), float_precision="round_trip").to_dict("records")
    lookup = {(r["split"], r["arm"]): r for r in released}
    require(len(lookup) == len(released) == 80, "Incomplete expanded comparator publication")
    verified = {}
    for part in parts:
        test = selectors(part, data["y"])[-1]
        for arm, original in (("DU", "DU"), ("sides", "concatenated_sides")):
            row = lookup[(part["split"], original)]
            require(all(row[k] == part[k] for k in ("dataset", "split", "selector_sha256", "n_train", "n_test")),
                    "Expanded archive split identity differs")
            local = EXPANDED / f"{part['split']}_{original}.json"
            saved = read(local)
            require(saved == row, f"Expanded archive result differs from its publication: {local}")
            model = local.with_suffix(".pt")
            require(model.is_file() and model.stat().st_size > 0, f"Missing archived checkpoint {model}")
            predicted_path = local.with_suffix(".npy")
            pred = np.load(predicted_path, allow_pickle=False)
            np.testing.assert_allclose(list(metric(data["y"][test], pred).values()),
                                       [row[k] for k in METRICS], rtol=0, atol=1e-12)
            verified[key(part, arm)] = row | {
                "archive_checkpoint_sha256": sha(model), "archive_prediction_sha256": sha(predicted_path),
                "archive_result_sha256": sha(local),
            }
    return verified, "full held-out metric replay and local artifact hashes"


def sample_parts(panel, parts):
    selected = [part for part in parts if part["panel"] == panel]
    require(len(selected) == PANELS[panel], f"Wrong replay panel size for {panel}")
    if panel == "ncs_cluster_ood":
        replay = [part for part in selected if part["split"].startswith("i0_")]
        require({part["split"] for part in replay} == {f"i0_f{i}" for i in range(4)},
                "Expanded Buchwald-Hartwig first repeat is incomplete")
        return replay
    return selected[:5]


def exact_cpu_archive(parts, arm, current, archived):
    return bool(archived) and all(
        key(part, arm) in archived and np.allclose(
            [current[key(part, arm)][m] for m in METRICS],
            [archived[key(part, arm)][m] for m in METRICS], rtol=0, atol=1e-12,
        ) for part in parts
    )


def choose_jobs(parts, archived, archive_note, release, pilot):
    assignment, replay = {}, []
    for panel in PANELS:
        group = [p for p in parts if p["panel"] == panel]
        chosen = sample_parts(panel, parts)
        expanded = panel == "ncs_cluster_ood"
        for arm in ARMS:
            sample = [key(part, arm) for part in chosen]
            matched_cpu = expanded and arm in ("DU", "sides") and exact_cpu_archive(chosen, arm, pilot, archived)
            if arm in ("D", "DU"):
                released_mean = float(np.mean([release[k]["r2"] for k in sample]))
                replayed_mean = float(np.mean([pilot[k]["r2"] for k in sample]))
                if abs(replayed_mean - released_mean) <= REPLAY_TOLERANCE:
                    source, decision = "request98_release", "use_released"
                elif matched_cpu:
                    source, decision = "request102b_matching_cpu_archive", "use_matched_cpu_refit"
                else:
                    source, decision = "request103_cpu_refit", "refit_all_splits"
            elif expanded and archived:
                released_mean = float(np.mean([archived[k]["r2"] for k in sample]))
                replayed_mean = float(np.mean([pilot[k]["r2"] for k in sample]))
                source, decision = (("request102b_matching_cpu_archive", "use_matched_cpu_refit") if matched_cpu else
                                    ("request103_cpu_refit", "refit_incompatible_archive"))
            else:
                sample, released_mean, replayed_mean = [], None, None
                source, decision = "request103_cpu_refit", "fit_missing_comparator"
            for part in group:
                assignment[key(part, arm)] = source
            replay.append(dict(family="yield", dataset=panel, arm=arm, learner="MLP", metric="r2",
                               replay_splits=len(sample), released_mean=released_mean, replayed_mean=replayed_mean,
                               tolerance=REPLAY_TOLERANCE if arm in ("D", "DU") else (1e-12 if sample else None),
                               decision=decision, score_origin=source,
                               replay_split_ids=";".join(k[1] for k in sample),
                               archive_alignment=archive_note if expanded else "not_applicable",
                               archive_cpu_replay_exact=matched_cpu if expanded and arm in ("DU", "sides") else None))
    return assignment, replay


def verified_admission(runtime):
    path = runtime / "ADMITTED.json"
    gate = read(path)
    request = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "75da64b3^{commit}"], text=True).strip()
    require(gate["request_commit"] == request and re.fullmatch("[0-9a-f]{40}", gate["worker_commit"]),
            "Request 103 execution admission differs")
    require(git_blob(gate["worker_commit"], Path("Experiments/103_side_sketches/run_yield.py")) == Path(__file__).read_bytes(),
            "Production yield worker differs from the admitted commit")
    bindings = {"101G": "exp/101-review-controls", "102A": "exp/102b-frozen-results"}
    for scope, branch in bindings.items():
        prior = gate["prerequisites"][scope]
        require(prior["ref"].removeprefix("refs/heads/") == branch and re.fullmatch("[0-9a-f]{40}", prior["commit"]) and
                re.fullmatch("[0-9a-f]{64}", prior["receipt_sha256"]), f"Invalid {scope} coordinator binding")
    return gate, sha(path)


def load_input_plans():
    plan98 = read(check(RUN98 / "PLAN.json", SHA98_PLAN))
    plan93 = read(check(RUN93 / "PLAN.json", plan98["archive93_plan_sha256"]))
    for filename, digest in plan98["source_sha256"].items():
        check(filename, digest)
    return plan98, plan93


def encoder_packages(executable):
    command = ('import json,sys; from importlib.metadata import version; '
               'print(json.dumps({name:version(name) for name in sys.argv[1:]}))')
    return json.loads(subprocess.check_output([str(executable), "-c", command, *ENCODE_PACKAGES]))


def encode_worker(runtime, jobs):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and jobs >= 1, "Invalid CPU encoder lane")
    _, admission_hash = verified_admission(runtime)
    out = runtime / "yield"
    plan = read(out / "PLAN.json")
    require(plan["admission_sha256"] == admission_hash and plan["worker_sha256"] == sha(__file__) and
            plan["encoding_packages"] == {name: version(name) for name in ENCODE_PACKAGES},
            "Encoding environment differs from the admitted yield plan")
    pin_code()
    plan98, plan93 = load_input_plans()
    STATE["plan_sha256"] = sha(out / "PLAN.json")
    receipts = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name in COUNTS:
            _, bound = cohort(name, plan98["features"][name], plan93["sources"][name], out, pool)
            receipts[name] = bound
    write(out / "ENCODING_COMPLETE.json", receipts, immutable=True)


def run(runtime, jobs, encode_python):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU yield lane requires hidden CUDA")
    require(jobs >= 1 and get_start_method() == "fork", "CPU workers require Linux fork to share the packed data safely")
    admission, admission_hash = verified_admission(runtime)
    out = runtime / "yield"
    code_hash = sha(__file__)
    complete = out / "COMPLETE.json"
    if complete.is_file():
        receipt = read(complete)
        require(receipt["status"] == "complete" and receipt["admission_sha256"] == admission_hash and
                receipt["worker_sha256"] == code_hash and set(receipt["outputs_sha256"]) == {"cells.csv", "replay.csv"},
                "Existing yield completion belongs to a different run")
        for name, expected in receipt["outputs_sha256"].items():
            check(out / name, expected)
        return
    retained_bytes = sum(path.stat().st_size for path in out.rglob("*")
                         if path.is_file() and path.suffix in {".pt", ".npy", ".npz"})
    reserve(runtime, max(0, GIB - retained_bytes))
    out.mkdir(exist_ok=True)
    pin_code()
    plan98, plan93 = load_input_plans()
    parts = plan98["splits"]
    require(Counter(part["panel"] for part in parts) == PANELS and
            len({key(part, "D") for part in parts}) == 69 and set(plan98["features"]) == set(COUNTS),
            "Request 98 missing expected source rows or splits")
    release = release98(parts)
    packages = {name: version(name) for name in ("numpy", "pandas", "torch", "scikit-learn", "rdkit", "synkit")}
    plan = {"schema": "synrfp-request103-yield-v1", "admission_sha256": admission_hash, "worker_sha256": code_hash,
            "request_commit": admission["request_commit"], "input_plan_sha256": SHA98_PLAN,
            "request98_commit": SHA98, "request102b_commit": SHA102_B, "side_sketch_commit": SHA101_COMPARATOR,
            "backend": "torch_cpu", "packages": packages, "metric": "r2", "tolerance": REPLAY_TOLERANCE,
            "encoding_packages": encoder_packages(encode_python), "target_standardization": "frozen Request 98 training mean and scale"}
    write(out / "PLAN.json", plan, immutable=True)
    STATE.update(out=out, plan_sha256=sha(out / "PLAN.json"), data={}, features_sha256={})
    encoding = out / "ENCODING_COMPLETE.json"
    if not encoding.exists():
        subprocess.run([str(encode_python), "-u", str(Path(__file__).resolve()), "--out", str(runtime),
                        "--jobs", str(jobs), "--encode-only"], check=True)
    feature_results = read(encoding)
    require(set(feature_results) == set(COUNTS), "Missing prepared yield source pools")
    for name in COUNTS:
        data, bound = cohort(name, plan98["features"][name], plan93["sources"][name], out)
        require(bound == feature_results[name], f"Changed encoding completion receipt for {name}")
        STATE["data"][name] = data
        STATE["features_sha256"][name] = bound["sha256"]
    exp_parts = [part for part in parts if part["panel"] == "ncs_cluster_ood"]
    try:
        archived, archive_note = expanded_release(exp_parts, STATE["data"]["ncs_bh"])
    except (OSError, ValueError, AssertionError, KeyError) as exc:
        archived, archive_note = {}, f"fresh fit because archive verification failed ({type(exc).__name__})"
        print(f"Expanded cached archive refused: {exc}", flush=True)
    archive_evidence = {f"{split}/{arm}": {field: value for field, value in row.items() if field.startswith("archive_")}
                        for (_, split, arm), row in archived.items()}
    write(out / "EXPANDED_ARCHIVE.json", {"note": archive_note, "verified_artifacts": archive_evidence}, immutable=True)
    pilot_cells = [(part, arm) for panel in PANELS for part in sample_parts(panel, parts)
                   for arm in ("D", "DU", "sides") if arm != "sides" or (panel == "ncs_cluster_ood" and archived)]
    pilot_jobs = sorted(pilot_cells, key=lambda cell: cell[0]["n_train"], reverse=True)
    pilot = run_fits(pilot_jobs, jobs, "replay")
    assignment, replay = choose_jobs(parts, archived, archive_note, release, pilot)
    new_jobs = [(part, arm) for part in parts for arm in ARMS if
                assignment[key(part, arm)] == "request103_cpu_refit" and key(part, arm) not in pilot]
    added = run_fits(sorted(new_jobs, key=lambda cell: cell[0]["n_train"], reverse=True), jobs, "remaining")
    native = pilot | added
    providers = {"request98_release": release, "request102b_matching_cpu_archive": archived,
                 "request103_cpu_refit": native}
    cells = []
    for part in parts:
        panel, split = part["panel"], part["split"]
        block = split.split("_", 1)[0] if panel == "ncs_cluster_ood" else split
        for arm in ARMS:
            ticket = key(part, arm)
            origin = assignment[ticket]
            score = providers[origin][ticket]
            cells.append(dict(family="yield", dataset=panel, split=split, block=block, arm=arm, learner="MLP",
                              mcc=None, **{k: score[k] for k in METRICS}, n_train=part["n_train"],
                              n_test=part["n_test"], runtime_seconds=score.get("runtime_seconds"),
                              n_validation=part["n_validation"], selector_sha256=part["selector_sha256"],
                              score_origin=origin, backend=score.get("backend", "torch_cpu")))
    require(len(cells) == 207 and all(isfinite(row[m]) for row in cells for m in METRICS), "Incomplete yield scalar grid")
    for name, rows in (("cells", cells), ("replay", replay)):
        temp = out / f"{name}.tmp.csv"
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")
    result = {"status": "complete", "family": "yield", **plan, "fit_plan_sha256": STATE["plan_sha256"],
              "source_feature_receipts": feature_results, "cells": len(cells), "new_fit_receipts": len(native),
              "replay_fit_receipts": len(pilot), "verdict_exclude_datasets": ["ncs_cluster_ood"],
              "cell_score_origins": dict(Counter(assignment.values())), "expanded_archive_alignment": archive_note,
              "expanded_archive_receipt_sha256": sha(out / "EXPANDED_ARCHIVE.json"),
              "outputs_sha256": {name: sha(out / name) for name in ("cells.csv", "replay.csv")}}
    write(complete, result, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Coordinator runtime root")
    parser.add_argument("--jobs", type=int, required=True, help="Number of admitted CPU workers")
    parser.add_argument("--encode-python", type=Path, default=ENCODE_PYTHON,
                        help="Python from Request 98's full-row encoding environment")
    parser.add_argument("--encode-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.encode_only:
        encode_worker(args.out.resolve(), args.jobs)
    else:
        run(args.out.resolve(), args.jobs, args.encode_python.resolve())


if __name__ == "__main__":
    main()
