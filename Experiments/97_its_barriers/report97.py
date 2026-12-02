"""Assemble the matched barrier results, subgroup scores and frozen verdicts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import platform
import shutil
from statistics import mean, stdev

import numpy as np
import pandas as pd

from encode97 import HERE, NEW_ARMS, REQUEST, TARGETS, digest, read, require, write
from fit97 import result_path
from plan97 import BENCH_FEATURES, read_selectors, score

ARMS = (*BENCH_FEATURES, *NEW_ARMS)
METRICS = ("rmse", "mae", "r2")
OUTPUTS = ("map_audit.csv", "counts.csv", "cells.csv", "summary.csv", "examples.csv", "note.md")


def checked(path, h):
    path = Path(path)
    require(digest(path) == h, f"Changed report input {path}")
    return path


def collect(root, plan):
    plan_hash = digest(root / "FIT_PLAN.json")
    jobs = {}
    for lane in ("standard", "rgd1"):
        close = read(root / f"COMPLETE_{lane}.json")
        require(close["plan_sha256"] == plan_hash, f"Different fit closure {lane}")
        jobs[lane] = close
    require(sum(x["completed"] for x in jobs.values()) == plan["new_fits"], "Incomplete model lanes")
    modes = {job.get("backend", "torch_cpu") for job in jobs.values()}
    require(modes in ({"torch_cpu"}, {"torch_cuda"}), "Mixed backend lane receipts")
    backend = modes.pop()
    cuda = backend == "torch_cuda"
    fit_root = root / "cuda" if cuda else root
    driver = HERE / ("fit97_cuda.py" if cuda else "fit97.py")
    rows, witness_data, fit_files = [], {}, sha256()
    reused_count = trained_count = 0
    for dataset, profile in plan["profiles"].items():
        if profile["status"] != "ready":
            continue
        with np.load(checked(profile["encoding"], profile["encoding_sha256"]), allow_pickle=False) as z:
            y, usable = z["target"], (z["flags"][:, 1] == 0)
        for part in profile["partitions"]:
            selectors = read_selectors(checked(part["selector"], part["selector_sha256"]), len(y))
            heldout = selectors["test"]
            full = np.ones(len(heldout), dtype=bool)
            masks = {"full": full, "complete_map": usable[heldout]}
            for arm in ARMS:
                old = part["baseline"].get(arm)
                if old and old["reused"]:
                    pred = np.load(checked(old["prediction_path"], old["prediction_sha256"]), allow_pickle=False)
                    reference = old["scores"]
                    reused_count += 1
                    origin = "archived_score_replayed"
                else:
                    path = result_path(fit_root, dataset, arm, part)
                    result = read(path)
                    require(result["plan_sha256"] == plan_hash and result["driver_sha256"] == digest(driver)
                            and (not cuda or result["backend"] == "torch_cuda" and result["physical_gpu"] == 0)
                            and result["selector_sha256"] == part["selector_sha256"] and result["arm"] == arm
                            and result["dataset"] == dataset and all(result[k] == part[k] for k in ("protocol", "repeat", "fold")),
                            f"New result identity differs {path}")
                    for name, h in result["artifacts_sha256"].items():
                        checked(path.with_name(name), h)
                    fit_files.update(f"{path.relative_to(root)} {digest(path)}\n".encode())
                    pred = np.load(path.with_name("predictions.npy"), allow_pickle=False)
                    reference = result["metrics"]["full"]
                    trained_count += 1
                    origin = "new_cuda_fit" if cuda else "new_cpu_fit"
                for scope, mask in masks.items():
                    if mask.sum() < 2:
                        continue
                    current = score(y[heldout][mask], pred[mask])
                    if scope == "full":
                        require(all(np.isclose(current[k], reference[k], rtol=0, atol=1e-11) for k in METRICS),
                                "Full prediction metric did not replay")
                    rows.append(dict(dataset=dataset, arm=arm, protocol=part["protocol"], repeat=part["repeat"],
                        fold=part["fold"], scope=scope, units=profile["units"], n_train=len(selectors["train"]),
                        n_validation=len(selectors["validation"]), n_test=int(mask.sum()), origin=origin,
                        published_rmse=(old["published_rmse"] if old and scope == "full" else None),
                        rmse_minus_published=(current["rmse"] - old["published_rmse"]
                                              if old and scope == "full" else None), **current))
                if dataset in ("sn2", "snar") and part["protocol"] == "reactant_grouped" and arm in ("ITS", "DU"):
                    entry = witness_data.setdefault(dataset, {"target": y, "usable": usable,
                        "ITS": np.full(len(y), np.nan), "DU": np.full(len(y), np.nan)})
                    require(np.isnan(entry[arm][heldout]).all(), "Duplicated grouped examples")
                    entry[arm][heldout] = pred
    require((trained_count, reused_count) == (plan["new_fits"], plan["baseline_scores_reused"]),
            "Archive and fit counts differ from the sealed plan")
    return pd.DataFrame(rows), witness_data, jobs, fit_files.hexdigest()


def summarize(cells):
    rows = []
    for (dataset, proto, scope), data in cells.groupby(["dataset", "protocol", "scope"]):
        n = 5 if proto == "reactant_grouped" else 25
        matched = data.pivot(index=["repeat", "fold"], columns="arm", values="rmse")
        require(set(matched.columns) == set(ARMS) and not matched.isna().any().any(),
                f"Arms do not share evaluated rows on {dataset} {proto} {scope}")
        require(1 <= len(matched) <= n and (scope != "full" or len(matched) == n),
                f"Unexpected evaluation coverage {dataset} {proto} {scope}")
        for arm in ARMS:
            group = data[data.arm == arm]
            summaries = group[list(METRICS)] if proto == "reactant_grouped" else group.groupby("repeat")[list(METRICS)].mean()
            item = dict(dataset=dataset, arm=arm, protocol=proto, scope=scope, units=group.units.iloc[0],
                        partitions=len(group), test_occurrences=int(group.n_test.sum()),
                        new_fits=int(group.origin.isin(("new_cpu_fit", "new_cuda_fit")).sum()))
            for key in METRICS:
                values = summaries[key].to_list()
                item[f"{key}_mean"] = mean(values)
                item[f"{key}_sd"] = stdev(values) if len(values) > 1 else None
            for ref in BENCH_FEATURES:
                eligible = matched[ref] > 0
                pct = 100 * (matched.loc[eligible, ref] - matched.loc[eligible, arm]) / matched.loc[eligible, ref]
                item[f"paired_rmse_reduction_vs_{ref}_pct"] = float(pct.mean()) if eligible.any() else None
            rows.append(item)
    return pd.DataFrame(rows)


def prespecified(summary):
    grouped = summary[(summary.protocol == "reactant_grouped") & (summary.scope == "full")]
    values = grouped.pivot(index="dataset", columns="arm", values="rmse_mean")
    rows = []
    affected = ("sn2", "e2sn2", "snar", "rgd1")
    others = ("b97xd3", "gdb7", "rdb7", "cyclo")
    for pred, family, a, b, operation in (
        ("P1", affected, "ITS", "D", "lower"),
        ("P2", affected, "ITS_center", "ITS", "higher"),
        ("P3", others, "ITS", "DU", "lower"),
    ):
        for target in family:
            held = None
            delta = None
            if target in values.index:
                delta = float(values.loc[target, a] - values.loc[target, b])
                held = delta < 0 if operation == "lower" else delta > 0
            rows.append(dict(prediction=pred, dataset=target, arm=a, comparator=b,
                             rmse_difference=delta, verdict="unavailable" if held is None else
                             ("held" if held else "did not hold")))
    return rows


def example_rows(witness_data, signature):
    rows = []
    columns = ("dataset", "direction", "source_position", "reaction", "target", "its_prediction",
               "du_prediction", "its_absolute_error", "du_absolute_error", "absolute_error_difference")
    for dataset, entry in witness_data.items():
        if dataset == "sn2":
            path = next(p for p in signature["input_sha256"] if p.endswith("/raw/sn2.csv.gz"))
            reaction = pd.read_csv(checked(path, signature["input_sha256"][path]), usecols=["aam"]).aam
        else:
            path = next(p for p in signature["input_sha256"] if p.endswith("/snar/mapped_reactions.csv"))
            reaction = pd.read_csv(checked(path, signature["input_sha256"][path]), usecols=["mapped_reaction"]).mapped_reaction
        y, its, du = (entry[k] for k in ("target", "ITS", "DU"))
        require(np.isfinite(its).all() and np.isfinite(du).all() and len(reaction) == len(y),
                "Incomplete grouped prediction pairs for example selection")
        its_error, du_error = np.abs(its - y), np.abs(du - y)
        diff = its_error - du_error
        for direction, eligible, key in (("ITS_better", diff < 0, diff), ("DU_better", diff > 0, -diff)):
            candidates = np.flatnonzero(eligible & entry["usable"])
            for i in candidates[np.argsort(key[candidates], kind="stable")][:20]:
                rows.append(dict(dataset=dataset, direction=direction, source_position=int(i),
                    reaction=reaction.iloc[i], target=y[i], its_prediction=its[i], du_prediction=du[i],
                    its_absolute_error=its_error[i], du_absolute_error=du_error[i], absolute_error_difference=diff[i]))
    return pd.DataFrame(rows, columns=columns)


def note(path, plan, encoding, verdicts, timings):
    p3 = [r for r in verdicts if r["prediction"] == "P3"]
    wins = sum(r["verdict"] == "held" for r in p3)
    cuda = timings["rgd1"].get("backend") == "torch_cuda"
    backend = "native CUDA barrier trainer on GPU 0" if cuda else "same barrier MLP on CPU"
    lines = ["# Request 97 mapped ITS and pooled context for barriers", "",
        f"The study ran {plan['new_fits']:,} new MLP fits and replayed {plan['baseline_scores_reused']:,} archived baseline fits.",
        "All arms use matched saved train, validation and test rows. The grouped folds",
        "are primary. The secondary five random repeats use five folds apiece.",
        f"The new arms use the {backend}, with train-only target scaling and",
        "unscaled bits. The retained D and D+U fits use the workstation benchmark's",
        "original backend. A failed archive replay triggers a fresh fit. Such rows carry",
        "the published and refit RMSE in the score table.", "",
        "The joint graph superimposes the two molecular graphs by their source atom",
        "maps. This implementation uses SynKit to parse the molecular sides and",
        "SynRFP's native WL with paired node and bond attributes. Atom-map numbers",
        "are transport handles. The WL labels omit stereo. The centre variant counts",
        "WL tokens rooted within two edges of a changed atom in the union graph.",
        "An unchanged decoded graph yields a zero centre vector.", "",
        "The ITS graph retains explicit source H atoms because folding them into",
        "hydrogen counts can remove an atom correspondence on one side. D and D+U",
        "retain the benchmark's original hydrogen normalization. The audit reports",
        "map completeness both before and after ordinary explicit H folding.",
        "On incomplete maps, the ITS channels are zero. D+ITS retains its D block.",
        "Datasets with zero usable maps are skipped for the model comparison.", "",
        "| Dataset | Rows | Complete ITS maps | No changed atom | Map source |",
        "|---|---:|---:|---:|---|"]
    for name in TARGETS:
        values = encoding["datasets"][name]["map_audit"]
        lines.append(f"| {name} | {values['rows']} | {values['complete_map']} | "
                     f"{values['no_changed_atom']} | {values['map_provenance']} |")
    lines.extend(["", "| Prediction | Dataset | Difference in mean RMSE | Verdict |", "|---|---|---:|---|"])
    for row in verdicts:
        d = row["rmse_difference"]
        formatted = "" if d is None else f"{d:+.6g}"
        lines.append(f"| {row['prediction']} | {row['dataset']} | {formatted} | {row['verdict']} |")
    lines.extend(["", f"P3 requires at least three datasets. The observed win count is {wins}/4.",
        "The predictions are evaluated on the primary full test folds. The complete-map",
        "scores are test-only subset summaries of those same fits.", "",
        "In the summary, positive percentages favor the candidate. They average the",
        "per-partition percentage reduction relative to the comparator. Grouped SD",
        "uses five folds. Random SD uses five fold-averaged repeat means.",
        "Exact token-count classes use full unsketched token/count keys. Their",
        "variance contrasts use a common complete-map roster. The full-scope counts",
        "for D and D+U retain the complete benchmark roster.", "",
        "The examples use the primary held-out predictions and stable source order",
        "for ties. They retain up to 20 rows per direction and dataset with complete maps."])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    work = args.root
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    p = read(work / "FIT_PLAN.json")
    eroot = work / "encoding"
    encoding = read(checked(eroot / "ENCODING_COMPLETE.json", p["encoder_manifest_sha256"]))
    signature = read(checked(eroot / "ENCODING_PLAN.json", encoding["plan_sha256"]))
    require(p["request_commit"] == signature["request_commit"] == REQUEST, "Changed request sources")
    for name in ("map_audit.csv", "counts.csv"):
        shutil.copyfile(checked(eroot / name, encoding["tables_sha256"][name]), out / name)
    cells, witnesses, timings, results_hash = collect(work, p)
    summary = summarize(cells)
    verdicts = prespecified(summary)
    examples = example_rows(witnesses, signature)
    for name, table in (("cells", cells), ("summary", summary), ("examples", examples)):
        table.to_csv(out / f"{name}.csv", index=False)
    note(out / "note.md", p, encoding, verdicts, timings)
    manifest = dict(schema="synrfp-request97-its-barriers-v1", request_commit=REQUEST,
        inputs_sha256=signature["input_sha256"], archive_sha256=p["source_sha256"],
        encoding_plan_sha256=encoding["plan_sha256"], fit_plan_sha256=digest(work / "FIT_PLAN.json"),
        code_sha256={name: digest(HERE / name) for name in ("REQUEST.md", "encode97.py", "plan97.py", "fit97.py", "fit97_cuda.py", "report97.py")},
        n_new_fits=p["new_fits"], replayed_benchmark_scores=p["baseline_scores_reused"],
        fit_results_digest=results_hash, encoding_wall_seconds=encoding["wall_seconds"],
        fit_lanes=timings, package_versions=signature["package_versions"], platform=platform.platform(),
        predictions=verdicts, outputs_sha256={name: digest(out / name) for name in OUTPUTS})
    write(out / "COMPLETE.json", manifest)


if __name__ == "__main__":
    main()
