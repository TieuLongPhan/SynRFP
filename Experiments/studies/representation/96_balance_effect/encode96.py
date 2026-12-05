"""Verify the frozen Request 96 inputs and encode/count the primary WL arms."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
import marshal
from multiprocessing import Pool
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from prepare import join, sides

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = Path.home() / ".local/share/synrfp-runs"
REQUEST = "5711eb54c017ae7efd007bc8886741b4a66b6ae7"
CONFIG = "synrfp-wl-r2-b2048-parity"
MODES = ("delta", "delta_union")
ARMS = {
    "schneider": ("ub", "ub_copy", "ub_removed", "b_shared", "b"),
    "uspto50k": ("ub", "b_shared", "b"),
}
sys.path.insert(0, str(HERE.parent / "20_focused_factorial"))
import encode_factorial as EF

TOKENIZER = None


def sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    path = Path(path)
    check(sha(path) == digest, f"Hash mismatch {path}")
    return path


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def canonical(text, stereo):
    result = []
    for side in text.split(">>"):
        mol = Chem.MolFromSmiles(side)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        result.append(Chem.MolToSmiles(mol, isomericSmiles=stereo))
    return tuple(result)


def record_audit(new, old):
    a, b = map(str, (new, old))
    if a == b:
        return 0
    if a == join(*sides(b)):
        return 1
    x, y = canonical(a, True), canonical(b, True)
    if x is not None and x == y:
        return 2
    x, y = canonical(a, False), canonical(b, False)
    if x is not None and x == y:
        return 3
    return 4


def init():
    global TOKENIZER
    RDLogger.DisableLog("rdApp.*")
    TOKENIZER = EF._tokenizer("wl", EF.NODE_ATTRS, EF.EDGE_ATTRS)


def alignment(inputs, dataset, pool, plan, release, old_plan, release_plan, root):
    n = len(inputs)
    check(np.array_equal(inputs.row, np.arange(n)), f"Unexpected Request 96 row order {dataset}")
    sides_report = {}
    target = None
    for arm in ("ub", "b"):
        key = f"{dataset}_{arm}"
        panel = plan["panels"][key]
        source = old_plan["sources"][panel["source"]]["table"]
        table = pd.read_csv(checked(panel["table"], panel["table_sha256"]), dtype={"row_id": str})
        records = pd.read_csv(checked(source, old_plan["pinned_files"][source]), dtype={"row_id": str},
                              keep_default_na=False)
        check(np.array_equal(table.source_position, inputs.row) and
              np.array_equal(records.source_position, inputs.row) and
              np.array_equal(table.row_id, records.row_id) and table.row_id.is_unique,
              f"Row identity mismatch {key}")
        numerics = pd.DataFrame({"request": inputs.y, "release": table.y}).drop_duplicates()
        check(numerics["request"].is_unique and numerics["release"].is_unique,
              f"Labels do not form a bijection {key}")
        hold = table.y.to_numpy(dtype=np.int64)
        check(target is None or np.array_equal(target, hold), f"Label pairing mismatch {key}")
        target = hold
        records_to_check = list(zip(inputs[f"rxn_{arm}"], records.rxn))
        codes = np.fromiter(pool.starmap(record_audit, records_to_check, chunksize=256),
                            dtype=np.uint8, count=n)
        categories = ("exact", "component_sort", "canonical_stereo", "constitution_only", "other")
        sides_report[arm] = dict(n=n, sha256={str(p): sha(p) for p in (source, panel["table"])},
                                 record_match_counts=dict(zip(categories, np.bincount(codes, minlength=5).astype(int).tolist())),
                                 numeric_label_differences=int((inputs.y != hold).sum()),
                                 request_to_release_label={str(x): int(y) for x, y in numerics.itertuples(index=False, name=None)})
        if arm == "ub":
            row_id = table.row_id.to_numpy(dtype=str)
    subset = inputs.ub_reactants_in_b.to_numpy(dtype=bool)
    columns = {"target": target, "row_id": row_id, "subset": subset}
    release = release[(release.dataset == f"{dataset}_ub") & (release.method == "synrfp_default")
                      & (release.protocol == "grouped_5_repeats_5_folds") & (release.status == "complete")]
    check(len(release) == 50 and set(release.model) == {"knn", "mlp"}, f"Invalid Study 65 grid {dataset}")
    archived_splits = {Path(path).name: path for path in release_plan["pinned_files"]
                       if path.endswith(".npy") and Path(path).parent.name == f"{dataset}_ub"}
    selectors = {}
    for (repeat, fold), rows in release.groupby(["repeat", "fold"]):
        repeat, fold = int(repeat), int(fold)
        seed = str(int(rows.seed.iloc[0]))
        check(len(rows) == 2 and rows.seed.nunique() == rows.split_sha256.nunique() == 1,
              f"Different release selectors {dataset} {repeat}/{fold}")
        pinned = archived_splits[f"cv_s{seed}.npy"]
        split = checked(pinned, rows.split_sha256.iloc[0])
        check(rows.split_sha256.iloc[0] == release_plan["pinned_files"][pinned],
              f"Different archived split {dataset}")
        code = np.load(split, allow_pickle=False)
        check(code.shape == (n,) and set(np.unique(code)) == {0, 1, 2} and
              (rows.n_test.astype(int) == int((code == 2).sum())).all(),
              f"Wrong split denominator {dataset}")
        label = f"r{repeat}_f{fold}"
        columns[label] = code
        selectors[label] = {"seed": int(seed), "sha256": sha(split), "path": str(split)}
    check(len(selectors) == 25 and len({x["seed"] for x in selectors.values()}) == 25,
          f"Missing 25 release selectors {dataset}")
    for repeat in sorted({int(x[1:].split("_")[0]) for x in selectors}):
        holdouts = [columns[label] == 2 for label in selectors if label.startswith(f"r{repeat}_")]
        check(len(holdouts) == 5 and np.all(np.sum(holdouts, axis=0) == 1),
              f"Holdout coverage differs in {dataset} repeat {repeat}")
    path = root / f"selectors_{dataset}.npz"
    np.savez_compressed(path, **columns)
    return dict(record=sides_report, selector_sha256=sha(path), partitions=selectors)


def tokenize_arm(text):
    try:
        reaction = EF.Reaction.from_rsmi(text, agents=EF.AGENTS)
        left, right = (TOKENIZER.tokens_graph(mol, 2) for mol in
                       (reaction.reactant, reaction.product))
    except Exception:
        return None
    d, u, _ = EF.token_algebra(left, right)
    fi = EF._packed(left, right, "parity", 2048, "delta")
    fu = np.concatenate([EF._packed(left, right, "parity", 1024, mode) for mode in ("delta", "union")])
    return {
        "d_key": marshal.dumps(tuple(sorted(d.items())), 2),
        "u_key": marshal.dumps(tuple(sorted(u.items())), 2),
        "length": sum(map(abs, d.values())), "d": fi, "du": fu,
    }


def batch(records):
    out = []
    for row in records:
        cache = {}
        values = []
        for text in row:
            if text not in cache:
                cache[text] = tokenize_arm(text)
            values.append(cache[text])
        out.append(values)
    return out


def partition_metrics(ids, labels):
    valid = ids >= 0
    mixed = np.zeros(len(ids), dtype=bool)
    if not valid.any():
        return mixed, None
    table = pd.crosstab(ids[valid], labels[valid])
    multi = (table > 0).sum(axis=1) > 1
    mixed[valid] = multi.loc[ids[valid]].to_numpy()
    return mixed, int(table.max(axis=1).sum())


def run_encode(root, dataset, frame, pool):
    arms = ARMS[dataset]
    n = len(frame)
    stored = {
        arm: dict(d=np.zeros((n, 256), dtype=np.uint8), du=np.zeros((n, 256), dtype=np.uint8),
                  d_key=np.full(n, -1, dtype=np.int32), du_key=np.full(n, -1, dtype=np.int32),
                  length=np.zeros(n, dtype=np.int32))
        for arm in arms
    }
    delta_keys, joint_keys = {}, {}
    ratio = np.full(n, np.nan)
    removed_l1 = np.full(n, -1, dtype=np.int32)
    records = list(frame[[f"rxn_{arm}" for arm in arms]].itertuples(index=False, name=None))
    batches = [records[i:i + 96] for i in range(0, n, 96)]
    for ix, observed in enumerate(pool.imap(batch, batches)):
        for j, result in enumerate(observed, ix * 96):
            for arm, row in zip(arms, result):
                if row is None:
                    continue
                cur = stored[arm]
                d_id = delta_keys.setdefault(row["d_key"], len(delta_keys))
                combined = (d_id, row["u_key"])
                cur["d_key"][j] = d_id
                cur["du_key"][j] = joint_keys.setdefault(combined, len(joint_keys))
                for k in ("d", "du", "length"):
                    cur[k][j] = row[k]
            # Adding the matched reagent multiset to the product changes D by
            # its token vector. Net L1 need not fall if those counts overlap
            # positively signed tokens already present in D.
            if "ub_copy" in arms and result[0] is not None and result[1] is not None:
                a, b = (dict(marshal.loads(row["d_key"])) for row in result[:2])
                removed_l1[j] = sum(abs(b.get(k, 0) - a.get(k, 0)) for k in a.keys() | b.keys())
                if result[0]["length"] > 0:
                    ratio[j] = removed_l1[j] / result[0]["length"]
        if ix % 32 == 31 or ix + 1 == len(batches):
            print(dataset, f"{min(n, (ix + 1) * 96)}/{n} rows encoded", flush=True)

    baseline = stored["ub"]["d_key"]
    codes = {}
    summaries = []
    y = frame.y.to_numpy()
    for arm in arms:
        cur = stored[arm]
        d, du = cur["d_key"], cur["du_key"]
        valid = d >= 0
        common = valid & (baseline >= 0)
        mixed, ceiling = partition_metrics(d, y)
        mixed_du, ceiling_du = partition_metrics(du, y)
        codes[arm] = mixed
        arm_path = root / f"features_{dataset}_{arm}.npz"
        np.savez_compressed(arm_path, **cur)
        summaries.append(dict(dataset=dataset, arm=arm, n=n, encoded=int(valid.sum()),
            refused=int((~valid).sum()), median_delta_l1=float(np.median(cur["length"][valid])),
            exact_delta_paired_n=int(common.sum()), equal_ub_delta_share=float(np.mean(d[common] == baseline[common])),
            mixed_delta_share=float(mixed.sum() / valid.sum()), majority_ceiling_delta=ceiling / int(valid.sum()),
            mixed_delta_union_share=float(mixed_du.sum() / valid.sum()), majority_ceiling_delta_union=ceiling_du / int(valid.sum()),
            median_ub_reagent_l1_over_ub_delta=float(np.median(ratio[np.isfinite(ratio)]))
                if arm == "ub" and np.isfinite(ratio).any() else None,
            features_sha256=sha(arm_path)))
    paired = (baseline >= 0) & (stored["b"]["d_key"] >= 0)
    for line in summaries:
        if line["arm"] == "b":
            line.update(b_vs_ub_mixed_common_n=int(paired.sum()),
                        mixed_b_only=int((paired & codes["b"] & ~codes["ub"]).sum()),
                        mixed_ub_only=int((paired & codes["ub"] & ~codes["b"]).sum()))
    attribution = root / f"reagent_share_{dataset}.npz"
    if "ub_copy" in arms:
        np.savez_compressed(attribution, row=frame.row.to_numpy(), reagent_l1=removed_l1,
                            ub_delta_l1=stored["ub"]["length"], ratio=ratio)
    return summaries, sha(attribution) if attribution.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--jobs", type=int, required=True)
    args = parser.parse_args()
    start = monotonic()
    data = HERE / "inputs"
    args.root.mkdir(parents=True, exist_ok=True)
    raw = read(data / "metadata.json")
    release_root = HERE.parent / "65_default_optimal/publication_metadata/default_optimal_v1"
    csv_path = "classification/cells.csv"
    release_done = read(release_root / "COMPLETE.json")
    release_path = checked(release_root / csv_path, release_done["exported_outputs_sha256"][csv_path])
    release = pd.read_csv(release_path, low_memory=False)
    plan_entries = []
    for version in ("knn_factorial_full_v1", "all_endpoint_factorial_full_v1"):
        folder = RUNS / version
        path = checked(folder / "plan.json", read(folder / "plan_seal.json")["sha256"])
        plan_entries.append((read(path), sha(path)))
    plan, old_plan = [pair[0] for pair in plan_entries]
    archive_root = Path("/var/tmp/synrfp-labhhc4-storage/runs/classification_r2_2048_v1")
    archive = checked(archive_root / "plan.json", read(archive_root / "plan_seal.json")["sha256"])
    release_plan = read(archive)
    proof = dict(request_commit=REQUEST, driver_sha256=sha(Path(__file__)), input_sha256={"metadata.json": sha(data / "metadata.json")},
                 study65_cells_sha256=sha(release_path), prior_plan_sha256=[x[1] for x in plan_entries] + [sha(archive)],
                 encoder_sha256=sha(Path(EF.__file__)), datasets={}, counts=[])
    with Pool(args.jobs, initializer=init) as pool:
        for name in ARMS:
            path = checked(data / f"{name}.parquet", raw[name]["output_sha256"])
            proof["input_sha256"][path.name] = sha(path)
            table = pd.read_parquet(path)
            proof["datasets"][name] = alignment(table, name, pool, plan, release, old_plan, release_plan, args.root)
            print(name, "labels, row records and release selectors audited", flush=True)
            rows, attribution = run_encode(args.root, name, table, pool)
            proof["datasets"][name]["reagent_share_sha256"] = attribution
            proof["counts"].extend(rows)
    proof.update(wall_seconds=monotonic() - start, workers=args.jobs)
    write_json(args.root / "ENCODING_COMPLETE.json", proof)
    print("Encoding complete", flush=True)


if __name__ == "__main__":
    main()
