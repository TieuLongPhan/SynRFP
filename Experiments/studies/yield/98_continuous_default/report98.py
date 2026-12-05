"""Verify the full Part A grid and publish scalar comparisons and frozen verdicts."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd

from fit98 import ARMS, metric, path_for
from prepare98 import HERE, METHODS, RELEASE, REQUEST, check, read, require, sha, write

OUT = ("cells.csv", "replay.csv", "summary.csv", "note.md")
METRICS = ("r2", "mae", "rmse")


def collect(root, plan, binding, done):
    results, replay, hashes = [], [], {}
    target = {}
    driver = "cuda98.py" if done["backend"] == "torch_cuda" else "fit98.py"
    for dataset, source in plan["features"].items():
        with np.load(check(source["path"], source["sha256"]), allow_pickle=False) as encoded:
            target[dataset] = encoded["y"]
    for part in plan["splits"]:
        with np.load(check(part["selector"], part["selector_sha256"]), allow_pickle=False) as selectors:
            actual = target[part["dataset"]][selectors["test"]]
        for arm in ARMS:
            path = path_for(root, part, arm)
            r = read(path)
            require(r["arm"] == arm and r["plan_sha256"] == binding and r["backend"] == done["backend"]
                    and r["driver_sha256"] == sha(HERE/driver) and
                    all(r[k] == part[k] for k in ("panel", "split", "dataset", "n_train", "n_validation", "n_test",
                                                 "selector_sha256")), f"Fit provenance differs {path}")
            for file, digest in r["artifacts_sha256"].items():
                check(path.with_name(file), digest)
            pred = np.load(path.with_name("predictions.npy"), allow_pickle=False)
            measures = metric(actual, pred)
            require(all(np.isclose(measures[k], r[k], rtol=0, atol=1e-12) for k in METRICS), "Fit score replay failed")
            cols = ("panel", "dataset", "split", "arm", "learner", "n_train", "n_validation", "n_test",
                    "runtime_seconds", "epochs", "selected_epoch", "backend")
            results.append({k: r[k] for k in cols} | measures)
            hashes[str(path.relative_to(root))] = sha(path)
            if arm == "D":
                diff = measures["r2"] - part["released_r2"]
                replay.append(dict(panel=part["panel"], split=part["split"], released_r2=part["released_r2"],
                                   replayed_r2=measures["r2"], difference_r2=diff, absolute_difference_r2=abs(diff)))
    require(len(results) == 138 and len(replay) == 69, "Incomplete Part A fit grid")
    return pd.DataFrame(results), pd.DataFrame(replay), hashes


def summarize(cells):
    rows = []
    for (panel, arm), g in cells.groupby(["panel", "arm"]):
        items = [("split", g)]
        if panel == "ncs_cluster_ood":
            iteration = g.split.str.extract(r"^i(\d+)_f\d+$")[0]
            require(iteration.notna().all() and len(iteration.unique()) == 10, "Unexpected BH iteration roster")
            items.append(("iteration_mean", g.groupby(iteration)[list(METRICS)].mean()))
        for unit, values in items:
            row = dict(panel=panel, arm=arm, learner="mlp", aggregation_unit=unit, repeats=len(values),
                       n_splits=len(g), source="request98_refit" if arm in ARMS else "benchmark_release")
            for metric_name in METRICS:
                scores = values[metric_name].to_list()
                row[f"{metric_name}_mean"], row[f"{metric_name}_sd"] = mean(scores), stdev(scores)
            rows.append(row)
    return pd.DataFrame(rows)


def conclusion(summary, replay):
    panel = summary[summary.aggregation_unit == "split"].pivot(index="panel", columns="arm", values="r2_mean")
    stats = replay.groupby("panel").agg(mean_r2_difference=("difference_r2", "mean"),
        max_abs_split_difference=("absolute_difference_r2", "max"))
    diff = panel.DU - panel.D
    means = float(panel.DU.mean()), float(panel.drfp.mean())
    return dict(p1=bool((stats.mean_r2_difference.abs() <= .003).all()),
                p2=bool(diff["uspto_grouped"] > 0), p3=means[0] > means[1],
                p4=bool((diff > 0).all()), du_panel_mean=means[0], drfp_panel_mean=means[1],
                by_panel={k: dict(delta_r2=float(diff[k]), mean_replay_difference=float(stats.mean_r2_difference[k]),
                                  max_abs_split_replay_difference=float(stats.max_abs_split_difference[k]))
                          for k in panel.index})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    plan_path = args.root/"PLAN.json"
    plan, binding = read(plan_path), sha(plan_path)
    done = read(args.root/"FIT_COMPLETE.json")
    require(plan["request_commit"] == REQUEST and done["plan_sha256"] == binding and done["jobs"] == 138,
            "Incomplete or different fit closure")
    cells, replay, receipts = collect(args.root, plan, binding, done)
    source = pd.read_csv(check(RELEASE/"yield/cells.csv", plan["released_table_sha256"]), low_memory=False)
    panel_by_split = {(x["dataset"], x["split"]): x["panel"] for x in plan["splits"]}
    release = source[source.method.isin(METHODS) & (source.status == "complete")].copy()
    release["panel"] = [panel_by_split[(r.dataset, r.split)] for r in release.itertuples()]
    require(len(release) == 483 and release.groupby(["dataset", "split"]).method.nunique().eq(7).all(),
            "Incomplete benchmark score join")
    aligned = release[["panel", "split", "method", *METRICS]].rename(columns={"method": "arm"})
    summary = summarize(pd.concat([cells, aligned], ignore_index=True))
    decisions = conclusion(summary, replay)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("cells", cells), ("replay", replay), ("summary", summary)):
        table.to_csv(out/f"{name}.csv", index=False)
    lines = ["# Request 98 Part A", "",
        "D and D+U each use 69 released partitions across five yield panels.",
        "The original train, validation and test selectors, unscaled bits,",
        "target standardization and MLP settings were replayed. Both new arms",
        ("use the native CUDA loop on GPU 0. The release used GPU 1. The current"
         if done["backend"] == "torch_cuda" else "use the same numerical recipe on CPU."),
        ("PyTorch release is " + done["torch_version"] + ". The classical benchmark"
         if done["backend"] == "torch_cuda" else "The original published fits used CUDA."),
        ("panels were originally fitted with a different PyTorch version."
         if done["backend"] == "torch_cuda" else "The replay table quantifies the resulting score differences."),
        "Feature preflight matched the released D training, validation and test",
        "arrays exactly, including all 143,535 USPTO rows and three literal-source records.",
        "The seven published benchmark scores remain as released in the summary.",
        "The selection of D+U for continuous targets is exploratory.", "",
        "| Prediction | Verdict |", "|---|---|"]
    lines.extend(f"| P{i} | {'held' if decisions[f'p{i}'] else 'did not hold'} |" for i in range(1, 5))
    lines.extend(["", "| Panel | DU minus replayed D R² | Mean D replay minus release | Largest absolute split difference |",
                  "|---|---:|---:|---:|"])
    for panel, row in decisions["by_panel"].items():
        lines.append(f"| {panel} | {row['delta_r2']:+.6f} | {row['mean_replay_difference']:+.6f} | "
                     f"{row['max_abs_split_replay_difference']:.6f} |")
    lines.extend(["", f"Mean R² across the five panels was {decisions['du_panel_mean']:.6f} "
        f"for D+U and {decisions['drfp_panel_mean']:.6f} for DRFP.",
        "Part A covers the paired MLP fits and scalar yield table."])
    (out/"note.md").write_text("\n".join(lines) + "\n")
    write(out/"COMPLETE.json", dict(schema="synrfp-request98-part-a-v1", request_commit=REQUEST,
        parts_completed=["A"], fit_plan_sha256=binding, fit_completion=done, result_sha256=receipts,
        released_table_sha256=plan["released_table_sha256"], features=plan["features"],
        external_sources_sha256=plan["source_sha256"], decisions=decisions, packages=plan["packages"],
        preparation_seconds=plan["preparation_seconds"], outputs_sha256={k: sha(out/k) for k in OUT},
        code_sha256={k: sha(HERE/k) for k in ("REQUEST.md", "prepare98.py", "fit98.py", "cuda98.py", "report98.py")}))
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
