"""Export the native evaluations behind the pinned Study 72 neural yield summary."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import cache
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import mean, stdev

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REQUEST = "3521792ac3d5f0ef97cf78257c3578f68f1700f0"
SUMMARY = "fea77494c63ef4636a4ff9689b132ff957cbc257289c1dd3818b3499f395490a"
R72 = REPO / "Experiments/72_completed_references/publication_metadata/20261123"
R65 = REPO / "Experiments/65_default_optimal/publication_metadata/default_optimal_v1"
METHODS = ("rxnfp", "yieldbert", "yieldbert_da", "gnan")
METRICS = ("r2", "mae", "rmse")
NCS = "ncs_cluster_ood"
USPTO = "uspto_patent_publication_duplicate_connected"
COUNTS = {"bh_random": 10, "bh_published_ood": 4, "suzuki_random": 10, NCS: 40, USPTO: 5}
SCORES = ("dataset", "protocol", "split", "method", *METRICS, "n_test", "source_result_sha256")
STABILIZED = "gnan69-fp64-variance-floor1e-8-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@cache
def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path, expected=None):
    path = Path(path)
    require(not expected or digest(path) == expected, f"Digest mismatch {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, records, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def artifact(result, receipt, name, directory=None, audit=None):
    files = receipt.get("artifacts_sha256") or receipt["artifacts"]
    entries = [(k, v) for k, v in files.items() if Path(k).name == name]
    require(len(entries) == 1, f"Missing or ambiguous {name} for {result}")
    filename, checksum = entries[0]
    path = (directory or Path(receipt.get("attempt_directory") or result.parent)) / filename
    if audit is not None:
        require(audit.get(str(path)) == checksum, f"Missing Study 72 attestation {path}")
    return pin(path, checksum)


def load(path, *fields):
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[k] for k in fields)


def evaluation(path):
    with np.load(path, allow_pickle=False) as data:
        index = "source_rows" if "source_rows" in data else "source_positions"
        return data[index], data["row_ids"].astype(str), data["observed"], data["prediction"]


def fingerprint(row, count):
    path = pin(row["source_result_path"] or row["result_path"], row["source_result_sha256"])
    result = read(path)
    folder = Path(result.get("attempt_directory") or row["attempt_directory"] or path.parent)
    selector = artifact(path, result, "rows.npz", folder)
    with np.load(selector, allow_pickle=False) as arrays:
        test = arrays["test"]
        ids = arrays["test_row_ids"].astype(str) if "test_row_ids" in arrays else None
    epath = artifact(path, result, "evaluation.npz", folder)
    index, eval_ids, y, _ = evaluation(epath)
    require(np.array_equal(test, index) and (ids is None or np.array_equal(ids, eval_ids)),
            f"Fingerprint evaluation and selector differ for {path}")
    require(len(test) == int(row["ntest"]) == int(count["test"]) and len(np.unique(eval_ids)) == len(eval_ids),
            f"Wrong fingerprint test cohort size or duplicate IDs for {path}")
    return (index, eval_ids, y), {"result_sha256": digest(path), "selector_sha256": digest(selector),
                                 "evaluation_sha256": digest(epath)}


def metrics(y, p):
    require(y.shape == p.shape and y.ndim == 1 and np.isfinite(p).all() and np.isfinite(y).all(),
            "Invalid evaluation values")
    error = y - p
    rss = np.square(error)
    return dict(r2=float(1 - rss.sum() / np.square(y - y.mean()).sum()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(rss.mean())))


@cache
def outcomes(path):
    table = pd.read_csv(path, usecols=["row_id", "yield_pct"], dtype={"row_id": str})
    return table.row_id.to_numpy(dtype=str), table.yield_pct.to_numpy(dtype=np.float64)


def classic_neural(key, protocol, method, ctx):
    dataset, split = key
    roster = ctx["classic_run"]
    audit_path = roster / "matched_full_v3/unattended_v4/audits" / f"{dataset}__{split}__{method}.json"
    audit = read(audit_path)
    result = pin(Path(audit["attempt"]) / "result.json")
    receipt = read(result)
    job, saved = receipt["job"], audit["result"]
    require((job["dataset"], job["split"], job["method"], job["report_group"]) == (*key, method, protocol)
            and not receipt["smoke"], f"Wrong classic neural recipe {result}")
    require(saved["predictions_path"] == ctx["classic_attempts"][(*key, method)],
            f"Native archive differs from the Study 72 input roster for {key}/{method}")
    pred = pin(saved["predictions_path"], receipt["predictions_sha256"])
    require(pred.parent == result.parent, f"Wrong classic prediction attempt {pred}")
    selector = pin(job["split_path"], receipt["split_sha256"])
    input_data = pin(job["input_path"], receipt["input_sha256"])
    producer = "matched_full_v2" if method == "gnan" else "matched_full_v3"
    plan = pin(roster / producer / "plan.json", receipt["plan_sha256"])
    bound = read(plan)
    require(bound["scope"] == "full" and job in bound["jobs"], f"Wrong classic cohort {plan}")
    table = bound["tables"][dataset]["source_path"]
    target = pin(table, bound["pins"][table])
    ids, y = outcomes(target)
    test, p = load(pred, "test_rows", "prediction")
    expected, = load(selector, "test")
    require(np.array_equal(test, expected), f"Classic prediction rows differ {result}")
    return result, saved, (test, ids[test], y[test], p), {
        "archive_audit_sha256": digest(audit_path), "evaluation_sha256": digest(pred),
        "selector_sha256": digest(selector), "input_sha256": digest(input_data),
        "plan_sha256": digest(plan), "outcome_table_sha256": digest(target),
        "row_ids_and_outcomes_source": "hash-pinned producer outcome table indexed by the evaluated test selector",
    }


def native(key, protocol, method, ctx):
    dataset, split = key
    job = f"{dataset}__{split}__{method}"
    base, prior = ctx["runs"], ctx["prior"]
    if protocol == USPTO and method == "gnan":
        result = base / "gnan_numerical_repair_v1/models" / job / "result.json"
        final = ctx["final"]
        result = pin(result, final[str(result)])
        receipt = read(result)
        require(receipt["profile"] == STABILIZED and receipt["source_rows"] == 143535,
                f"Wrong USPTO G-NAN profile {result}")
        pred = artifact(result, receipt, "evaluation69.npz", audit=final)
        selector = artifact(result, receipt, "fit_rows.npz")
    elif protocol in (NCS, USPTO):
        if method == "rxnfp":
            release = ctx["rxnfp"][key]
            result = pin(release["source_result_path"], release["source_result_sha256"])
            audit = None
        else:
            folder = "yield_fullrow_v1" if protocol == NCS else "uspto_literal_fullrow_v1"
            result = base / folder / "models" / job / "result.json"
            result = pin(result, prior[str(result)])
            audit = prior
        receipt = read(result)
        pred = artifact(result, receipt, "evaluation.npz", audit=audit)
        selector = artifact(result, receipt, "rows.npz", audit=audit)
    else:
        result = pin(ctx["classic"] / "models" / dataset / split / "rxnfp/result.json")
        receipt = read(result)
        compiled = ctx["classic_rxnfp"][key]
        require((receipt["dataset"], receipt["split"], receipt["fingerprint"], receipt["report_group"])
                == (*key, method, protocol) and all(float(receipt[k]) == float(compiled[k])
                for k in (*METRICS, "ntest")), f"Classic RXNFP-FT differs from its Study 72 source table {result}")
        pred = artifact(result, receipt, "evaluation.npz")
        selector = artifact(result, receipt, "rows.npz", audit=prior)
    if "task" in receipt:
        task = receipt["task"]
        require((task["dataset"], task["split"], task["method"], task["report_group"]) == (*key, method, protocol)
                and receipt["phase"] == "complete", f"Wrong model or incomplete native receipt {result}")
    index, ids, y, p = evaluation(pred)
    test, = load(selector, "test")
    require(np.array_equal(test, index) and int(receipt.get("ntest", len(index))) == len(index),
            f"Neural evaluation selector or size differs {pred}")
    return result, receipt, (index, ids, y, p), {
        "evaluation_sha256": digest(pred), "selector_sha256": digest(selector),
        "row_ids_and_outcomes_source": "embedded in the archived evaluation",
    }


def reproduce(exported, expected):
    groups = defaultdict(list)
    for r in exported:
        groups[r["method"], r["protocol"]].append(r)
    out = []
    for row in expected:
        method, panel = row["method"], row["panel"]
        if method not in METHODS:
            continue
        group = groups[method, panel]
        n = COUNTS[panel]
        enough = len(group) == int(row["n_models"]) == n
        unit_count = 10 if panel == NCS else n
        result = dict(method=method, panel=panel, n_exported=len(group), n_expected=n,
                      n_summary_units=unit_count, status="reproduced" if enough else "incomplete")
        differences = []
        for name in METRICS:
            values = [x[name] for x in group]
            if enough and panel == NCS:
                iterations = defaultdict(list)
                for x in group:
                    prefix, _ = re.fullmatch(r"(i\d+)_f([0-3])", x["split"]).groups()
                    iterations[prefix].append(x[name])
                require(len(iterations) == 10 and all(len(x) == 4 for x in iterations.values()),
                        "NCS aggregation requires ten complete four-holdout iterations")
                values = [mean(x) for x in iterations.values()]
            for statistic, func in (("mean", mean), ("sd", stdev)):
                field = f"{name}_{statistic}"
                target = float(row[field])
                calculated = func(values) if enough else None
                absolute = abs(calculated - target) if enough else None
                result.update({f"{field}_study72": target, f"{field}_export": calculated,
                               f"{field}_absolute_difference": absolute})
                if enough:
                    differences.append(absolute)
        result["max_absolute_difference"] = max(differences, default=None)
        if differences and max(differences) >= 1e-9:
            result["status"] = "summary_mismatch"
        out.append(result)
    require(len(out) == 20, "Unexpected Study 72 method/panel grid")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path.home() / ".local/share/synrfp-runs")
    parser.add_argument("--classic", type=Path, default=Path(
        "/var/tmp/synrfp-labhhc4-storage/bh_hte_2026/runs/continuous_allfps_v1"))
    parser.add_argument("--original", type=Path, default=REPO.parent / "SynRFP")
    parser.add_argument("--out", type=Path, default=HERE / "publication_metadata/neural_yield_cells_v1")
    args = parser.parse_args()
    scope = read(R72 / "MANIFEST.json")["source_files"]

    def publication(name):
        return pin(R72 / "yield" / name, scope[f"yield/{name}"]["sha256"])

    summary = pin(publication("summary.csv"), SUMMARY)
    splits = publication("split_counts.csv")
    audit = publication("AUDIT.json")
    final = read(audit)
    previous_path = pin(args.runs / "yield_full_comparison_20261111_v1/AUDIT.json", final["prior_audit_sha256"])
    previous = read(previous_path)["sources_and_evaluations_sha256"]
    prior_summary = pin(previous_path.with_name("summary.csv"), final["prior_summary_sha256"])
    release = pin(R65 / "yield/cells.csv", read(R65 / "COMPLETE.json")["exported_outputs_sha256"]["yield/cells.csv"])
    classic_table = pin(args.classic / "results.csv", previous[str(args.classic / "results.csv")])
    root = args.original / "Experiments/17_yield_baselines"
    # This index documents the original classic attempt assignments. Only the
    # saved native prediction archives and their receipts supply exported scores.
    index_path = root / "publication_metadata/matched_full_v3/unattended_v4/cells.csv"
    index = pin(index_path, previous[str(index_path)])
    references = rows(release)
    fingerprints = [r for r in references if r["method"] == "synrfp_default" and r["status"] == "complete"]
    counts = {(r["dataset"], r["split"]): r for r in rows(splits)}
    require(Counter(r["protocol"] for r in fingerprints) == COUNTS and
            len(counts) == len(fingerprints) == len({(r["dataset"], r["split"]) for r in fingerprints}) == 69,
            "The fingerprint and Study 72 split rosters must contain 69 distinct splits")
    ctx = dict(runs=args.runs, classic=args.classic, classic_run=root / "runs",
        classic_attempts={(r["dataset"], r["split"], r["method"]): r["predictions_path"] for r in rows(index)
                          if r["dataset"] in ("bh_classic", "suzuki_hte") and r["scope"] == "full"},
        classic_rxnfp={(r["dataset"], r["split"]): r for r in rows(classic_table) if r["fingerprint"] == "rxnfp"},
        rxnfp={(r["dataset"], r["split"]): r for r in references if r["method"] == "rxnfp" and r["status"] == "complete"},
        final=final["source_results_and_evaluations_sha256"], prior=previous)
    exported, evidence, issues = [], [], []
    for row in fingerprints:
        key = row["dataset"], row["split"]
        protocol = row["protocol"]
        count = counts[key]
        require(protocol == count["panel"], f"Split label mapping differs for {key}")
        for method in METHODS:
            label = dict(dataset=key[0], protocol=protocol, split=key[1], method=method)
            try:
                anchor, provenance = fingerprint(row, count)
                lookup = classic_neural if protocol not in (NCS, USPTO) and method != "rxnfp" else native
                result, scalar, (positions, ids, y, pred), proof = lookup(key, protocol, method, ctx)
                require(all(np.array_equal(a, b) for a, b in zip((positions, ids, y), anchor, strict=True)),
                        f"Held-out positions, IDs or outcomes differ for {key}")
                scores = metrics(y, pred)
                require(all(abs(scores[k] - float(scalar[k])) < 1e-9 for k in METRICS),
                        f"Archived score replay differs at {result}")
                checksum = digest(result)
                exported.append(label | scores | dict(n_test=len(ids), source_result_sha256=checksum))
                evidence.append(label | proof | dict(source_result_sha256=checksum, fingerprint=provenance))
            except (FileNotFoundError, KeyError, ValueError) as error:
                issues.append(label | {"issue": str(error)})
    reproduced = reproduce(exported, rows(summary))
    max_diff = max((r["max_absolute_difference"] for r in reproduced
                    if r["max_absolute_difference"] is not None), default=None)
    mismatches = [r for r in reproduced if r["status"] == "summary_mismatch"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    save(out / "cells.csv", exported, SCORES)
    save(out / "reproduction.csv", reproduced, tuple(reproduced[0]))
    indirect = sum("producer outcome table" in r["row_ids_and_outcomes_source"] for r in evidence)
    lines = ["# Request 99 neural yield split scores", "",
        f"Exported {len(exported)} of 276 saved evaluations. Each exported row passed the test count,",
        "ordered test position, row identifier and observed yield checks against the released",
        "default fingerprint evaluation. Classic YieldBERT, YieldBERT-DA and G-NAN archives",
        f"store test positions. Row identifiers and observed yields for {indirect} cells were",
        "verified through the original producer plan's hash-pinned outcome table.",
        "The other saved evaluations carry their own row IDs and observed yields.", "",
        "Dataset, protocol and split names follow the Study 65 fingerprint release.",
        "Study 72's panel names match those protocols. The release method rxnfp denotes RXNFP-FT.",
        "USPTO G-NAN uses gnan69-fp64-variance-floor1e-8-v1. The other G-NAN panels use the original recipe.", "",
        f"{sum(x['status'] == 'reproduced' for x in reproduced)} of 20 model/panel summaries reproduced.",
        f"The largest absolute mean or sample SD difference was {max_diff}.",
        "Expanded BH uses ten iteration means of four holdouts. Other panels summarize individual splits.",
        "The export uses existing predictions and includes scalar scores only."]
    if issues or mismatches:
        lines.extend(["", "## Unavailable or unverified results", ""])
        lines.extend(f"- {r['dataset']} {r['split']} {r['method']} — {r['issue']}" for r in issues)
        lines.extend(f"- {r['method']} {r['panel']} — aggregate reproduction exceeded tolerance"
                     for r in mismatches)
    (out / "note.md").write_text("\n".join(lines) + "\n")
    manifest = dict(schema="synrfp-request99-neural-yield-cells-v1", request_commit=REQUEST,
        release_status="partial" if issues or mismatches else "complete", expected_cells=276,
        exported_cells=len(exported), verified_summaries=sum(r["status"] == "reproduced" for r in reproduced),
        max_absolute_summary_difference=max_diff, new_fits=0, issues=issues,
        input_sha256={str(path): digest(path) for path in
                      (summary, splits, audit, previous_path, prior_summary, release, classic_table, index)},
        code_sha256={"export.py": digest(Path(__file__)), "REQUEST.md": digest(HERE / "REQUEST.md")},
        output_sha256={name: digest(out / name) for name in ("cells.csv", "reproduction.csv", "note.md")},
        packages={package: version(package) for package in ("numpy", "pandas")},
        per_cell_evidence=evidence)
    (out / "COMPLETE.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"{len(exported)}/276 cells, {manifest['verified_summaries']}/20 summaries, max difference {max_diff}")
    for issue in issues[:10]:
        print(issue)


if __name__ == "__main__":
    main()
