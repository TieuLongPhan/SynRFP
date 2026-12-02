"""Verify Request 96 predictions and publish matched scores and examples."""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import matthews_corrcoef

from encode96 import ARMS, CONFIG, EF, HERE, MODES, REQUEST, check, checked, read, sha, sides, write_json
from fit96 import MLP, PARENT, result_path

LEARNERS = ("mlp", "knn")
SCOPES = ("full", "ub_reactants_in_b")
CLASS_NAMES_REV = "72bd45093bdf32f07e2acdf94142368d1e4dc8e8"
CLASS_NAMES_PATH = "Experiments/81_class_names/publication_metadata/class_names_v1/schneider_class_names.csv"
OUTPUTS = ("counts.csv", "reagent_share.csv", "cells.csv", "summary.csv", "class_recall.csv", "examples.csv", "note.md")


def load_results(root, encoding):
    cells, oof = [], {}
    recalls = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    digests, completions, packages = {}, {}, {}
    selector_cache = {}
    archive_receipt_path = root / "KNN_ARCHIVE_REUSE.json"
    archive_receipt = read(archive_receipt_path) if archive_receipt_path.exists() else None
    archived_sources = {}
    if archive_receipt is not None:
        inventory = {tuple(entry["job"]): {k: v for k, v in entry.items() if k != "job"}
                     for entry in archive_receipt["verified_archive_sources"]}
        archived_sources = {tuple(job): inventory[tuple(job)] for job in archive_receipt["imported_jobs"]}
        check(len(inventory) == archive_receipt["eligible"] == 100 and
              len(archived_sources) == archive_receipt["imported"], "Incomplete archive reuse inventory")
    verified_archives = set()
    for dataset in ARMS:
        receipt = encoding["datasets"][dataset]
        path = checked(root / f"selectors_{dataset}.npz", receipt["selector_sha256"])
        with np.load(path, allow_pickle=False) as z:
            selector_cache[dataset] = dict(z)
    for learner in LEARNERS:
        folder = root / learner
        plan = read(folder / "FIT_PLAN.json")
        binding = sha(folder / "FIT_PLAN.json")
        completion = read(folder / "FIT_COMPLETE.json")
        check(completion["jobs"] == plan["jobs"] == 400 and completion["plan_sha256"] == binding and
              plan["driver_sha256"] == sha(HERE / "fit96.py") and
              plan["encoding_sha256"] == sha(root / "ENCODING_COMPLETE.json") and
              plan["request94_fit_sha256"] == sha(PARENT) and
              plan["original_knn_sha256"] == sha(HERE.parent / "synrfp_exp" / "models.py"),
              f"Incomplete or inconsistent fit closure {learner}")
        completions[learner] = completion
        packages[learner] = plan["packages"]
        running_hash = sha256()
        for dataset, arms in ARMS.items():
            selectors = selector_cache[dataset]
            target, subset = selectors["target"], selectors["subset"]
            for arm, mode, repeat, fold in product(arms, MODES, range(5), range(5)):
                key = dataset, arm, mode, repeat, fold
                path = result_path(folder, key)
                receipt = read(path)
                check(receipt["job"] == list(key) and receipt["plan_sha256"] == binding
                      and receipt["learner"] == learner and receipt["configuration"] == CONFIG,
                      f"Wrong fit identity {path}")
                archived = learner == "knn" and key in archived_sources
                origin = receipt.get("origin", "fresh_fit_or_search")
                if archived:
                    check(origin == "archived_study65_knn" and
                          receipt["archived"] == archived_sources[key], f"Wrong archive reuse provenance {path}")
                    verified_archives.add(key)
                else:
                    check(origin == "fresh_fit_or_search", f"Unexpected archive reuse {path}")
                archive = checked(path.with_name("predictions.npz"), receipt["predictions_sha256"])
                if learner == "mlp":
                    weight = folder / "request94_mlp/fits" / f"{dataset}__{arm}" / CONFIG / mode / f"r{repeat}_f{fold}/best.pt"
                    checked(weight, receipt["weights_sha256"])
                with np.load(archive, allow_pickle=False) as z:
                    rows, pred = z["test"], z["prediction"]
                code = selectors[f"r{repeat}_f{fold}"]
                check(np.array_equal(rows, np.flatnonzero(code == 2)) and pred.shape == rows.shape and
                      np.isin(pred, target).all(), f"Different test prediction rows {path}")
                running_hash.update(f"{path.relative_to(folder)} {sha(path)}\n".encode())
                actual = target[rows]
                masks = {"full": np.ones(len(rows), dtype=bool), "ub_reactants_in_b": subset[rows]}
                for scope, mask in masks.items():
                    scores = receipt["metrics"][scope]
                    check(scores["n_test"] == mask.sum() and
                          np.isclose(scores["mcc"], matthews_corrcoef(actual[mask], pred[mask]),
                                     rtol=0, atol=1e-12), f"Metric replay differs {path} {scope}")
                    cells.append(dict(dataset=dataset, arm=arm, mode=mode, configuration=CONFIG,
                        learner=learner, repeat=repeat, fold=fold, scope=scope, **scores,
                        n_train=receipt["n_train"], n_validation=receipt["n_validation"],
                        n_test_refused=receipt["n_test_refused"] if scope == "full" else None,
                        seconds=receipt["seconds"], origin=origin))
                # All repetitions are tested once and contribute the same
                # class-specific denominators for a given dataset.
                class_counts = np.bincount(actual, minlength=int(target.max()) + 1)
                correct_counts = np.bincount(actual[pred == actual], minlength=len(class_counts))
                for label in np.flatnonzero(class_counts):
                    recalls[dataset, arm, mode, learner, int(label)] += np.array(
                        [class_counts[label], correct_counts[label]])
                if dataset == "schneider" and learner == "mlp" and mode == "delta" and arm in ("ub", "ub_copy"):
                    scores = oof.setdefault(arm, np.full((5, len(target)), -1, dtype=np.int64))
                    check((scores[repeat, rows] < 0).all(), f"Duplicate held-out example predictions {path}")
                    scores[repeat, rows] = pred
        digests[learner] = running_hash.hexdigest()
    check(len(cells) == 1600 and all((x >= 0).all() for x in oof.values()), "Incomplete evaluated grid")
    check(verified_archives == set(archived_sources), "Archive reuse grid is incomplete")
    reuse = None
    if archive_receipt is not None:
        reuse = {key: archive_receipt[key] for key in ("eligible", "replayed_current", "imported")}
        reuse["receipt_sha256"] = sha(archive_receipt_path)
    return pd.DataFrame(cells), oof, recalls, selector_cache, completions, digests, packages, reuse


def contrasts(cells):
    scores = []
    for key, group in cells.groupby(["dataset", "arm", "mode", "learner", "scope"], sort=True):
        check(len(group) == 25 and group.groupby("repeat").size().eq(5).all(),
              "Wrong repeat and fold coverage")
        repeat = group.groupby("repeat")["mcc"].mean().to_list()
        scores.append(dict(zip(("dataset", "arm", "mode", "learner", "scope"), key),
                           row_type="score", configuration=CONFIG, mcc_mean=mean(repeat), mcc_sd=stdev(repeat),
                           repeats=5, paired_partitions=25, mean_test_rows=float(group.n_test.mean())))
    comparisons = [
        ("P1", "schneider", "delta", "ub_copy", "ub", "le_negative_0.01"),
        ("P2", "schneider", "delta_union", "ub_copy", "ub", "within_0.005"),
        ("P3", "schneider", "delta", "ub_removed", "ub", "negative"),
        ("P3", "schneider", "delta_union", "ub_removed", "ub", "negative"),
        ("P4", "schneider", "delta", "b", "b_shared", "within_0.005"),
        ("P4", "uspto50k", "delta", "b", "b_shared", "within_0.005"),
    ]
    matched = []
    for learner, scope, (pid, dataset, mode, left, right, condition) in product(LEARNERS, SCOPES, comparisons):
        group = cells[(cells.dataset == dataset) & (cells["mode"] == mode) &
                      (cells.learner == learner) & (cells.scope == scope)]
        pairs = group.pivot(index=["repeat", "fold"], columns="arm", values="mcc")
        check(pairs.shape[0] == 25 and pairs[[left, right]].notna().all().all(), "Missing paired scores")
        differences = pairs[left] - pairs[right]
        centre = float(differences.mean())
        half = float(t.ppf(0.975, 24) * differences.std(ddof=1) / np.sqrt(25))
        tests = {"le_negative_0.01": centre <= -0.01, "within_0.005": abs(centre) <= 0.005, "negative": centre < 0}
        matched.append(dict(row_type="prediction_contrast", dataset=dataset, arm=left,
            comparator_arm=right, mode=mode, learner=learner, scope=scope, configuration=CONFIG,
            prediction=pid, criterion=condition, held=bool(tests[condition]), paired_partitions=25,
            paired_delta_mcc=centre, ci_low=centre-half, ci_high=centre+half))
    return pd.DataFrame(scores + matched), matched


def class_recalls(counts):
    source = subprocess.check_output(["git", "show", f"{CLASS_NAMES_REV}:{CLASS_NAMES_PATH}"], cwd=HERE.parents[1])
    layout = pd.read_csv(io.BytesIO(source)).set_index("index")
    check(set(layout.index) == set(range(50)), "Schneider class names are incomplete")
    receipt = {"commit": CLASS_NAMES_REV, "path": CLASS_NAMES_PATH, "sha256": sha256(source).hexdigest()}
    out = []
    for (dataset, arm, mode, learner, label), (total, correct) in sorted(counts.items()):
        names = layout.loc[label] if dataset == "schneider" else {"code": "", "name": ""}
        out.append(dict(dataset=dataset, arm=arm, mode=mode, configuration=CONFIG, learner=learner,
            label=label, class_code=names["code"], class_name=names["name"],
            test_occurrences=int(total), correct=int(correct), recall=float(correct / total)))
    return pd.DataFrame(out), receipt


def examples(root, encoding, frames, oof, selectors):
    dataset = "schneider"
    target, row_ids = selectors["target"], selectors["row_id"]
    original, copied = oof["ub"], oof["ub_copy"]
    qualifies = (original == target[None, :]) & (copied != target[None, :])
    reliable = np.flatnonzero(qualifies.sum(axis=0) >= 3)
    frame = frames[dataset]
    pin = next(r["features_sha256"] for r in encoding["counts"] if r["dataset"] == dataset and r["arm"] == "ub_copy")
    with np.load(checked(root / "features_schneider_ub_copy.npz", pin), allow_pickle=False) as data:
        exact = data["d_key"]
    training = {}
    for repeat, fold in product(range(5), repeat=2):
        code = selectors[f"r{repeat}_f{fold}"]
        outer = np.r_[np.flatnonzero(code == 0), np.flatnonzero(code == 1)]
        train, _ = MLP.local_split(outer, target, True)
        training[repeat, fold] = np.sort(train)
    columns = ("dataset", "learner", "row", "row_id", "truth", "qualifying_repeats", "matched_reagents",
               "rxn_ub", "rxn_ub_copy", "predictions_ub_D", "predictions_ub_copy_D",
               "witness_repeat", "witness_fold", "witness_row_id", "witness_label", "witness_rxn_ub_copy")
    rows = []
    for i in reliable[:30]:
        left, _ = sides(frame.rxn_ub.iloc[i])
        br, bp = sides(frame.rxn_b.iloc[i])
        reagents = sorted((left & br & bp).elements())
        witness_record = {}
        for repeat in np.flatnonzero(qualifies[:, i]):
            folds = [f for f in range(5) if selectors[f"r{repeat}_f{f}"][i] == 2]
            check(len(folds) == 1, "Wrong example fold")
            fold = folds[0]
            train = training[repeat, fold]
            matching = train[(exact[train] >= 0) & (exact[train] == exact[i])]
            if len(matching):
                witness = int(matching[0])
                witness_record = dict(witness_repeat=int(repeat), witness_fold=fold,
                    witness_row_id=row_ids[witness], witness_label=int(target[witness]),
                    witness_rxn_ub_copy=frame.rxn_ub_copy.iloc[witness])
                break
        rows.append(dict(dataset=dataset, learner="mlp", row=int(i), row_id=row_ids[i], truth=int(target[i]),
                         qualifying_repeats=int(qualifies[:, i].sum()), matched_reagents=".".join(reagents),
                         rxn_ub=frame.rxn_ub.iloc[i], rxn_ub_copy=frame.rxn_ub_copy.iloc[i],
                         predictions_ub_D=json.dumps(original[:, i].tolist()),
                         predictions_ub_copy_D=json.dumps(copied[:, i].tolist()), **witness_record))
    return pd.DataFrame(rows, columns=columns), len(reliable)


def reagent_attribution(root, encoding, frames, selectors):
    source = checked(root / "reagent_share_schneider.npz", encoding["datasets"]["schneider"]["reagent_share_sha256"])
    with np.load(source, allow_pickle=False) as data:
        schneider = pd.DataFrame(dict(dataset="schneider", row=data["row"],
            row_id=selectors["schneider"]["row_id"], reagent_delta_l1=data["reagent_l1"],
            unbalanced_delta_l1=data["ub_delta_l1"], reagent_l1_share_of_unbalanced_delta=data["ratio"]))
    frame = frames["uspto50k"]
    proof = next(row for row in encoding["counts"] if row["dataset"] == "uspto50k" and row["arm"] == "ub")
    with np.load(checked(root / "features_uspto50k_ub.npz", proof["features_sha256"]),
                 allow_pickle=False) as data:
        norm, valid = data["length"], data["d_key"] >= 0
    # USPTO reagent attribution does not require fitting or encoding an extra
    # arm. Only the nonempty exact common reagent multisets need tokenization.
    mass = np.zeros(len(frame), dtype=int)
    tokenizer = EF._tokenizer("wl", EF.NODE_ATTRS, EF.EDGE_ATTRS)
    for i in np.flatnonzero(frame.n_reagents.to_numpy() > 0):
        left, _ = sides(frame.rxn_ub.iloc[i])
        br, bp = sides(frame.rxn_b.iloc[i])
        reagent = ".".join(sorted((left & br & bp).elements()))
        reaction = EF.Reaction.from_rsmi(f"{reagent}>>{reagent}", agents=EF.AGENTS)
        mass[i] = sum(tokenizer.tokens_graph(reaction.reactant, 2).values())
    ratio = np.divide(mass, norm, out=np.full(len(norm), np.nan), where=(norm > 0) & valid)
    uspto = pd.DataFrame(dict(dataset="uspto50k", row=frame.row,
        row_id=selectors["uspto50k"]["row_id"], reagent_delta_l1=np.where(valid, mass, -1),
        unbalanced_delta_l1=norm, reagent_l1_share_of_unbalanced_delta=ratio))
    return pd.concat([schneider, uspto], ignore_index=True)


def subset_diagnostics(frames):
    details = {}
    for dataset, frame in frames.items():
        extra_products = sum(bool(sides(s)[1] - sides(b)[1]) for s, b in zip(frame.rxn_b_shared, frame.rxn_b))
        details[dataset] = dict(rows=len(frame), matched=int(frame.ub_reactants_in_b.sum()),
            added_reactants_in_matched=int((frame.ub_reactants_in_b & (frame.n_added_reactants > 0)).sum()),
            b_shared_product_not_submultiset=int(extra_products), emptied=int(frame.emptied.sum()))
    return details


def write_note(path, encoding, differences, scope_info, n_examples, completions, reuse, assist):
    lines = [
        "# Request 96 balance-effect analysis", "",
        "The primary WL-r2 parity grid covers 800 cells across the two learners. Both",
        "use the 25 archived unbalanced partitions per dataset. The restricted scores",
        "select test rows with every unbalanced reactant component present in the",
        "balanced record. Both scopes reuse the same fits.", "",
        "| Scope | Learner | P1 | P2 | P3 | P4 |",
        "|---|---|---|---|---|---|",
    ]
    for scope, learner in product(SCOPES, LEARNERS):
        entries = [x for x in differences if x["scope"] == scope and x["learner"] == learner]
        verdicts = ["held" if all(x["held"] for x in entries if x["prediction"] == pid) else "did not hold"
                    for pid in ("P1", "P2", "P3", "P4")]
        lines.append("| " + " | ".join([scope, learner, *verdicts]) + " |")
    lines.extend(["",
        "P3 requires both modes and P4 requires both datasets. The summary reports each",
        "component contrast as arm minus comparator. The 95% intervals use a paired t",
        "interval on 25 partition differences. Repeated folds share rows, so the intervals",
        "are descriptive. Score SD is computed over five fold-averaged repeat means.", "",
        "The aligned tables preserve every row. The Schneider labels use a bijective",
        "numeric recoding into the Study 65 class IDs. USPTO50K labels already match.",
        "Records were checked as text and then as canonical isomeric SMILES with map",
        "numbers removed. The counts below refer to the pinned benchmark records.", "",
        "| Dataset | Arm | Same text | Same sorted components | Same canonical isomeric SMILES | Other |",
        "|---|---|---:|---:|---:|---:|"])
    for dataset, binding in encoding["datasets"].items():
        for arm, report in binding["record"].items():
            counts = report["record_match_counts"]
            lines.append(f"| {dataset} | {arm} | {counts['exact']} | {counts['component_sort']} | "
                         f"{counts['canonical_stereo']} | {counts['constitution_only'] + counts['other']} |")
    lines.extend(["",
        "Exact-count statistics use the successfully encoded subset of each arm.",
        "Equality with the unbalanced record and the mixed-label transitions use common",
        "successfully encoded rows. All refusal rows use zero fingerprints for prediction.",
        "Per-row matched reagent attribution is the L1 norm of D(ub_copy) minus D(ub),",
        "divided by the unbalanced D norm. It is undefined for zero unbalanced norm",
        "and can exceed one when signed counts cancel. USPTO50K attribution uses the",
        "standalone token mass of its three nonempty matched reagent multisets.", "",
        "| Dataset | Matched-reactant rows | Matched rows with added balanced reactants | b_shared product outside balanced multiset | Emptied-reactant fallback rows |",
        "|---|---:|---:|---:|---:|"])
    for dataset, row in scope_info.items():
        lines.append(f"| {dataset} | {row['matched']} / {row['rows']} | {row['added_reactants_in_matched']} | "
                     f"{row['b_shared_product_not_submultiset']} | {row['emptied']} |")
    lines.extend(["",
        "The subset is a component-containment check. It includes records with additional",
        "balanced reactants. The frozen b_shared construction adds the balanced shared",
        "component multiset to the unbalanced products. The table records where its",
        "products fall outside the balanced multiset.", "",
        f"The primary MLP yields {n_examples} qualifying Schneider examples. Up to 30",
        "are included in ascending source position. Each example must flip from correct",
        "under unbalanced D to wrong under copied-reagent D in at least three of its",
        "five held-out appearances. Exact signed-count training matches tie at similarity",
        "one for a nonempty fingerprint. The witness uses the lowest fitting row position",
        "among exact matches in the earliest qualifying appearance with a witness.", "",
        f"Encoding took {encoding['wall_seconds']:.1f} seconds. MLP and kNN wall times were "
        f"{completions['mlp']['wall_seconds']:.1f} and {completions['knn']['wall_seconds']:.1f} seconds.",
        "The release covers the primary WL-r2 parity protocol."])
    if reuse is not None:
        lines.extend(["", f"{reuse['imported']} unbalanced kNN cells reuse Study 65 predictions.",
            "The verifier matched fingerprint bytes, refusal masks, held-out rows, split",
            f"hashes and published MCC for {reuse['eligible']} archive cells. It also matched",
            f"every prediction in {reuse['replayed_current']} overlap cells computed in this run.",
            "The balanced release used different folds. The historical MLP selected its",
            "checkpoint by validation accuracy. All MLP cells were fitted with Request 94's",
            "validation-loss selection and the common unbalanced partitions."])
    if assist is not None:
        lines.extend(["", f"The CPU assist lane fitted {assist['imported_cells']} cells using the",
            "same sealed MLP inputs, training driver and prediction checks."])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    encoding_path = args.root / "ENCODING_COMPLETE.json"
    encoding = read(encoding_path)
    check(encoding["request_commit"] == REQUEST and encoding["driver_sha256"] == sha(HERE / "encode96.py"),
          "Unsealed encoding provenance")
    for name, digest in encoding["input_sha256"].items():
        checked(HERE / "inputs" / name, digest)
    frames = {dataset: pd.read_parquet(HERE / "inputs" / f"{dataset}.parquet") for dataset in ARMS}
    cells, oof, recall, selectors, completion, result_digest, packages, reuse = load_results(args.root, encoding)
    summary, differences = contrasts(cells)
    recall_table, class_source = class_recalls(recall)
    example_table, n_examples = examples(args.root, encoding, frames, oof, selectors["schneider"])
    ratios = reagent_attribution(args.root, encoding, frames, selectors)
    tables = {"counts.csv": pd.DataFrame(encoding["counts"]), "reagent_share.csv": ratios,
              "cells.csv": cells, "summary.csv": summary, "class_recall.csv": recall_table, "examples.csv": example_table}
    for file, table in tables.items():
        table.to_csv(out / file, index=False)
    scope_info = subset_diagnostics(frames)
    assist = None
    assist_path = args.root / "MLP_ASSIST_PROGRESS.json"
    if assist_path.exists():
        audit = read(assist_path)
        imported = {tuple(job) for job in audit["imported"]}
        check(len(imported) == len(audit["imported"]) and
              audit["primary_plan_sha256"] == completion["mlp"]["plan_sha256"] and
              all(read(result_path(args.root / "mlp", job))["job"] == list(job) for job in imported),
              "Different imported MLP assist grid")
        assist = {"imported_cells": len(imported), "progress_sha256": sha(assist_path),
                  "driver_sha256": sha(HERE / "help96.py")}
    write_note(out / "note.md", encoding, differences, scope_info, n_examples, completion, reuse, assist)
    manifest = dict(schema="synrfp-request96-balance-effect-v1", request_commit=REQUEST,
        inputs_sha256=encoding["input_sha256"], encoding_sha256=sha(encoding_path), encoding=encoding,
        scope_diagnostics=scope_info, n_qualifying_examples=n_examples, class_names_source=class_source,
        packages=packages, platform=platform.platform(), fit_completion=completion, fit_results_digests=result_digest,
        knn_archive_reuse=reuse, mlp_cpu_assist=assist,
        code_sha256={name: sha(HERE / name) for name in
                     ("REQUEST.md", "prepare.py", "encode96.py", "fit96.py", "report96.py", "reuse_knn.py")},
        outputs_sha256={name: sha(out / name) for name in OUTPUTS})
    write_json(out / "COMPLETE.json", manifest)
    print(summary[summary.row_type == "prediction_contrast"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
