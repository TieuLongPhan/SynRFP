"""Verify Request 94 fit closure and publish the fold scores and rule calls."""
import argparse
import csv
import hashlib
import platform
import subprocess
from itertools import product
from pathlib import Path

import pandas as pd

from fit import CONFIGS, ENCODER_BASE, HERE, INPUTS, MODES, REQUEST, atomic_json, read, sha

SCORE_COLUMNS = (
    "endpoint", "task", "configuration", "mode", "repeat", "fold", "n_train", "n_validation",
    "n_test", "n_test_encoded", "indicator_count", "unseen_test_labels", "mcc",
    "balanced_accuracy", "rmse", "r2", "epochs", "selected_epoch", "best_validation_loss", "seconds",
)
OVERALL = "mean_over_18"


def collect(root, phase, names, plan_hash):
    directory = root / "fits"
    repeats = range(1 if phase == "primary" else 5)
    expected = set(product(names, CONFIGS, MODES, repeats, range(5)))
    found = set()
    rows = []
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("result.json")):
        cell = read(path)
        job = tuple(cell["job"])
        if (job not in expected or job in found or cell["plan_sha256"] != plan_hash or
                sha(path.with_name("best.pt")) != cell["weights_sha256"]):
            raise ValueError(f"Unexpected fit receipt: {path}")
        found.add(job)
        digest.update(f"{path.relative_to(directory)} {sha(path)}\n".encode())
        rows.append({key: cell[key] for key in SCORE_COLUMNS if key in cell})
    if found != expected:
        raise ValueError(f"Incomplete fit grid: {len(found)}/{len(expected)}")
    return pd.DataFrame(rows, columns=SCORE_COLUMNS), digest.hexdigest()


def summarized(cells, infos, predictions):
    summary = []
    join = ["configuration", "repeat", "fold"]
    sizes = ["n_train", "n_validation", "n_test", "n_test_encoded", "indicator_count"]
    for endpoint, info in infos.items():
        group = cells[cells.endpoint == endpoint]
        kind = info["task"]
        metric, second = ("mcc", "balanced_accuracy") if kind == "classification" else ("rmse", "r2")
        d, du = (group[group["mode"] == mode].set_index(join).sort_index() for mode in MODES)
        if not d[sizes].equals(du[sizes]):
            raise ValueError(f"Unmatched D and D+U selectors: {endpoint}")
        if kind == "classification" and not d.unseen_test_labels.equals(du.unseen_test_labels):
            raise ValueError(f"Unmatched unseen labels: {endpoint}")
        means = group.groupby(["configuration", "mode"])[[metric, second]].mean()
        common = dict(endpoint=endpoint, task=kind, metric=metric, secondary_metric=second,
                      improvement_unit="mcc" if kind == "classification" else "percent_rmse_reduction",
                      row_count=info["rows"], n_groups=info["groups"], folds_per_configuration=len(d) // len(CONFIGS))

        def row(name, d_score, du_score, d_second, du_second):
            effect = du_score - d_score
            if metric == "rmse" and d_score <= 0:
                raise ValueError(f"Cannot compute relative RMSE: {endpoint} {name}")
            return dict(common, configuration=name, d_mean=d_score, du_mean=du_score,
                        secondary_d_mean=d_second, secondary_du_mean=du_second,
                        du_minus_d=effect, improvement=effect if metric == "mcc" else -100 * effect / d_score)

        config_rows = []
        for config in CONFIGS:
            first, second_mean = means.loc[(config, "delta")], means.loc[(config, "delta_union")]
            config_rows.append(row(config, first[metric], second_mean[metric], first[second], second_mean[second]))
        prediction = predictions[endpoint]
        primary = prediction["prediction"]
        secondary = prediction.get("prediction_secondary")
        aggregate = row(OVERALL, d[metric].mean(), du[metric].mean(), d[second].mean(), du[second].mean())
        call = "gain" if aggregate["improvement"] > 0 else "no gain"
        aggregate.update(
            mean_configuration_improvement=sum(x["improvement"] for x in config_rows) / len(CONFIGS),
            configurations_favoring_du=sum(x["improvement"] > 0 for x in config_rows),
            observed_call=call, primary_prediction=primary, primary_hit=call == primary,
            secondary_prediction=secondary, secondary_hit=None if secondary is None else call == secondary,
            mixed_label_share=prediction.get("mixed_label_share"),
            ceiling_gain_pp=prediction.get("ceiling_gain_pp"),
            resolved_share=prediction.get("resolved_share"),
        )
        summary.extend(config_rows)
        summary.append(aggregate)
    return summary


def write_note(path, overall, encoding, completion, phase):
    form = "one unshuffled five-fold GroupKFold" if phase == "primary" else "five shuffled five-fold GroupKFold repeats"
    primary_hits = sum(row["primary_hit"] for row in overall)
    secondary = [row for row in overall if row["secondary_hit"] is not None]
    secondary_hits = sum(row["secondary_hit"] for row in secondary)
    lines = [
        "# Request 94 out-of-sample rule validation",
        "",
        f"The run completed {completion['jobs']:,} paired-design fits using {form}.",
        f"The primary rule predicted the observed direction on {primary_hits}/{len(overall)} endpoints.",
        f"The secondary classification rule predicted the observed direction on {secondary_hits}/{len(secondary)} endpoints.",
        "",
        "| Endpoint | Metric | D | D+U | Improvement | Configurations favouring D+U | Primary prediction | Observed |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in overall:
        suffix = "%" if r["metric"] == "rmse" else ""
        lines.append(f"| {r['endpoint']} | {r['metric'].upper()} | {r['d_mean']:.5f} | {r['du_mean']:.5f} | "
                     f"{r['improvement']:+.5f}{suffix} | {r['configurations_favoring_du']}/18 | "
                     f"{r['primary_prediction']} | {r['observed_call']} |")
    lines.extend([
        "",
        "The frozen prediction file is taken byte-for-byte from request " + REQUEST + ".",
        "The prediction statistics use labels from the frozen endpoint tables. They were",
        "fixed before fitting and independently reproduced with full token tuple equality.",
        "The check concerns direction on endpoints outside the main",
        "benchmark, with shared cohorts and related targets counted as separate endpoints.",
        "A strictly positive observed mean improvement is the prerecorded gain criterion.",
        "The percentages in the table are relative reductions in the mean RMSE over the",
        "matched configurations and folds. The mean of the per-configuration reductions",
        "is also available in the summary.",
        "",
        "D uses 2,048 signed-count bits. D+U allocates 1,024 bits to signed counts and",
        "1,024 to pooled counts. The two variants share the prescribed total bit budget.",
        "The original encoder was run on distinct input strings, then the original order",
        "and multiplicity were restored. Every frozen row remains eligible for its test fold.",
        "",
    ])
    for name, entry in encoding["outputs"].items():
        if entry["encoded"] < entry["rows"]:
            lines.append(f"{name} has {entry['rows'] - entry['encoded']:,} encoder refusals. "
                         "These rows retain the prescribed zero fingerprints.")
    lines.extend([
        "HiTEA yield and phosphatase conversion receive the same frozen recipe or enzyme",
        "indicators in both modes. Regression targets are standardized using fitting rows",
        "and transformed back before scoring. The inner validation holds out 10% of each",
        "outer training fold at seed 42. Classification stratifies where possible, with a",
        "fallback preserving at least one fitting example per available class. Labels",
        "unseen in the outer training fold cannot be predicted and count as errors.",
        "",
        "One 512-unit ReLU layer uses Adam, learning rate 0.001, weight decay 0.0001 and",
        "batches of 256. The checkpoint with minimum validation loss is selected.",
        "A patience of 15 epochs and minimum improvement of 0.0001 apply within the",
        "200-epoch cap. The optimizer seed is 42 in both modes and every fold.",
        "",
        f"Encoding took {encoding['seconds']:.1f} seconds with {encoding['jobs']} CPU workers.",
        f"Fitting took {completion['wall_seconds']:.1f} seconds with {completion['workers']} CPU workers.",
        "The completion receipt records input, code and result hashes and package versions.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--phase", choices=("primary", "shuffled"), default="primary")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root / args.phase
    plan_path = root / "FIT_PLAN.json"
    plan = read(plan_path)
    plan_hash = sha(plan_path)
    completion = read(root / "FIT_COMPLETE.json")
    encoding_path = args.root / "features" / "ENCODING_COMPLETE.json"
    encoding = read(encoding_path)
    if (plan_hash != completion["plan_sha256"] or plan["request_commit"] != REQUEST or
            plan["fit_driver_sha256"] != sha(HERE / "fit.py") or plan["phase"] != args.phase or
            plan["encoding_manifest_sha256"] != sha(encoding_path) or
            encoding["driver_sha256"] != sha(HERE / "encode.py") or
            sha(HERE.parent / "20_focused_factorial" / "encode_factorial.py") != encoding["encoder_sha256"]):
        raise ValueError("Training protocol and encoding receipt do not match")
    replay_path = args.root / "PREDICTIONS_REPLAY.json"
    replay = read(replay_path)
    infos = {r["endpoint"]: r for r in read(INPUTS / "endpoints.json")}
    predictions = {r["endpoint"]: r for r in read(INPUTS / "predictions.json")["predictions"]}
    if (replay["predictions_sha256"] != encoding["inputs_sha256"]["predictions.json"] or
            replay["driver_sha256"] != sha(HERE / "predict.py") or
            {row["endpoint"] for row in replay["endpoints"]} != predictions.keys() or any(
                row["prediction"] != predictions[row["endpoint"]]["prediction"] for row in replay["endpoints"])):
        raise ValueError("Frozen prediction replay differs")
    encoder_paths = ["synrfp", "Experiments/synrfp_exp", "Experiments/20_focused_factorial/encode_factorial.py"]
    repo = HERE.parents[1]
    subprocess.run(["git", "diff", "--exit-code", ENCODER_BASE, "--", *encoder_paths],
                   cwd=repo, check=True, stdout=subprocess.DEVNULL)
    encoder_commit = subprocess.check_output(["git", "rev-parse", ENCODER_BASE], cwd=repo, text=True).strip()
    for endpoint, digest in plan["selector_sha256"].items():
        if sha(root / f"splits_{endpoint}.npz") != digest:
            raise ValueError(f"Wrong fold selectors: {endpoint}")
    for name, digest in encoding["inputs_sha256"].items():
        if sha(INPUTS / name) != digest:
            raise ValueError(f"Changed protocol input: {name}")
    cells, digest = collect(root, args.phase, infos, plan_hash)
    if len(cells) != plan["jobs"] or len(cells) != completion["jobs"]:
        raise ValueError("Fit count differs from sealed grid")
    rows = summarized(cells, infos, predictions)
    overall = [x for x in rows if x["configuration"] == OVERALL]
    out = args.output or (HERE if args.phase == "primary" else HERE / "shuffled_folds")
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv", index=False)
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_note(out / "note.md", overall, encoding, completion, args.phase)
    receipt = dict(schema="synrfp-request94-rule-validation-v1", request_commit=REQUEST,
                   encoder_base_commit=encoder_commit, phase=args.phase,
                   frozen_prediction_replay=replay, frozen_prediction_replay_sha256=sha(replay_path),
                   input_sha256=encoding["inputs_sha256"], code_sha256={
                       f: sha(HERE / f) for f in ("REQUEST.md", "encode.py", "predict.py", "fit.py", "report.py")},
                   fit_plan_sha256=plan_hash, fit_receipts_digest=digest, fit_completion=completion,
                   environment=dict(platform=platform.platform(), python=platform.python_version()),
                   models_verified=len(cells), encoding=encoding, fit_plan=plan,
                   outputs_sha256={f: sha(out / f) for f in ("cells.csv", "summary.csv", "note.md")})
    atomic_json(out / "COMPLETE.json", receipt)
    print(pd.DataFrame(overall)[["endpoint", "improvement", "configurations_favoring_du",
                                 "primary_hit", "secondary_hit"]].to_string(index=False))


if __name__ == "__main__":
    main()
