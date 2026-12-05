"""Verify Request 103 family grids and publish the frozen paired summaries."""

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


SCOPES = {
    "classification": ("mcc", "D", 14, 25, ("MLP",), 0.005),
    "yield": ("r2", "DU", 5, None, ("MLP",), 0.005),
    "barriers_grouped": ("rmse", "DU", 9, 5, ("MLP",), 1.0),
    "barriers_random": ("rmse", "DU", 9, 25, ("MLP",), 1.0),
}
ARMS = ("D", "DU", "sides")
CELL_KEYS = ("family", "dataset", "split", "arm", "learner")
CELL_COLUMNS = (*CELL_KEYS, "block", "mcc", "r2", "rmse", "mae", "n_train", "n_test", "runtime_seconds")
PROVENANCE_COLUMNS = ("split_sha256", "n_unfeaturised_test", "n_validation", "units", "metric_source",
                      "score_origin", "origin", "backend")
REPLAY_COLUMNS = ("family", "dataset", "arm", "learner", "metric", "replay_splits",
                  "released_mean", "replayed_mean", "tolerance", "decision")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def json_write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(np.array(values)[order] * np.arange(len(order), 0, -1)))
    return adjusted


def paired_change(sides, other, metric):
    if metric == "rmse":
        require(np.all(other > 0), "RMSE reduction needs a positive reference")
        return 100 * (other - sides) / other
    return sides - other


def family_data(runtime, family):
    directory = runtime / family
    receipt_path = directory / "COMPLETE.json"
    receipt = json.loads(receipt_path.read_text())
    require(receipt["status"] == "complete" and receipt["family"] == family, f"Invalid receipt for {family}")
    for name in ("cells.csv", "replay.csv"):
        require(sha(directory / name) == receipt["outputs_sha256"][name], f"Changed {family}/{name}")
    cells = pd.read_csv(directory / "cells.csv", dtype={"split": str, "block": str})
    replay = pd.read_csv(directory / "replay.csv")
    require(set(CELL_COLUMNS) <= set(cells), f"Missing columns in {family} cells")
    require(set(REPLAY_COLUMNS) <= set(replay), f"Missing columns in {family} replays")
    cells = cells.loc[:, [*CELL_COLUMNS, *(col for col in PROVENANCE_COLUMNS if col in cells)]]
    metric, default, dataset_count, split_count, learners, _ = SCOPES[family]
    require(cells.family.eq(family).all() and replay.family.eq(family).all(), "Foreign result family")
    require(cells.dataset.nunique() == dataset_count and set(cells.learner) == set(learners), "Unexpected family scope")
    require(not cells.loc[:, list(CELL_KEYS) + ["block"]].isna().any().any(), "Incomplete cell keys")
    require(not cells.duplicated(list(CELL_KEYS)).any(), "Duplicate result cell")
    require(np.isfinite(cells[metric]).all(), "Nonfinite primary scores")
    require((cells[["n_train", "n_test"]] > 0).all().all(), "Invalid paired rows")
    require(set(cells.arm) == set(ARMS), "Wrong result arms")
    require(not replay.duplicated(["dataset", "arm", "learner"]).any(), "Duplicate replay")
    replay_arms = ARMS if family == "yield" else ("D", "DU")
    expected = {(d, arm, learner) for d in cells.dataset.unique() for arm in replay_arms for learner in learners}
    require(set(zip(replay.dataset, replay.arm, replay.learner)) == expected, "Missing comparator replay or unexpected replay")
    require(replay.metric.str.lower().eq(metric).all() and replay.decision.notna().all(), "Invalid replay decision")
    if family == "classification":
        require(len(cells) == 1050 and len(replay) == 28, "Wrong amended classification grid")
        d_replay, du_release = replay[replay.arm.eq("D")], replay[replay.arm.eq("DU")]
        require(d_replay.replay_splits.eq(5).all() and np.isfinite(d_replay.replayed_mean).all() and
                d_replay.decision.isin(("release_replayed", "refit_after_replay")).all(),
                "Classification D requires five MLP replay scores per dataset")
        require(du_release.replay_splits.eq(0).all() and du_release.replayed_mean.isna().all() and
                du_release.decision.eq("released, not replayed").all() and
                cells.loc[cells.arm.eq("DU"), "metric_source"].eq("released, not replayed").all(),
                "Classification D+U must use released scores without model replay")
    excluded = receipt.get("verdict_exclude_datasets", [])
    require(len(excluded) == (1 if family == "yield" else 0) and set(excluded) <= set(cells.dataset),
            "Missing or extra verdict exclusion")
    combinations = cells.groupby(["dataset", "learner"], sort=True)
    require(len(combinations) == dataset_count * len(learners), "Missing dataset/learner pair")
    rows = []
    for (dataset, learner), cohort in combinations:
        counts = cohort.groupby("split", sort=False)
        require(counts.size().eq(len(ARMS)).all(), "Missing split comparator")
        require(counts[["n_train", "n_test", "block"]].nunique().eq(1).all().all(),
                "Comparators disagree on the split counts or block")
        for key in ("split_sha256", "n_unfeaturised_test"):
            if key in cohort:
                require(counts[key].nunique().eq(1).all(), f"Comparators disagree on {key}")
        scores = cohort.pivot(index="split", columns="arm", values=metric)
        require(len(scores) == split_count if split_count else len(scores) in (4, 5, 10, 40), "Wrong split count")
        blocks = cohort.drop_duplicates("split").set_index("split")["block"]
        require(blocks.nunique() == (10 if dataset in excluded else len(scores)), "Wrong comparison blocks")
        require(dataset not in excluded or len(scores) == 40, "Expanded BH subset changed")
        if dataset in excluded:
            require(blocks.value_counts().eq(4).all(), "Expanded BH needs four folds per iteration")
        comparator = "DU" if default == "D" else "D"
        delta = paired_change(scores.sides, scores[default], metric).groupby(blocks).mean()
        other_delta = paired_change(scores.sides, scores[comparator], metric).groupby(blocks).mean()
        block_scores = scores.groupby(blocks).mean()
        p_value = np.nan
        if len(delta) > 5:
            p_value = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
        rows.append(dict(family=family, dataset=dataset, learner=learner, metric=metric, splits=len(scores),
                         blocks=len(delta), default_arm=default, secondary_arm=comparator,
                         mean_D=block_scores.D.mean(), mean_DU=block_scores.DU.mean(), mean_sides=block_scores.sides.mean(),
                         sides_minus_default=delta.mean(), sides_minus_secondary=other_delta.mean(),
                         difference_units="percent_rmse_reduction" if metric == "rmse" else metric,
                         p_value=p_value, verdict_included=dataset not in excluded))
    datasets = pd.DataFrame(rows)
    datasets["p_holm"] = np.nan
    if family == "yield":
        require(sorted(datasets.splits.tolist()) == [4, 5, 10, 10, 40], "Wrong yield panel split counts")
    summaries = []
    for learner, cohort in datasets.groupby("learner", sort=True):
        tested = cohort.p_value.dropna()
        datasets.loc[tested.index, "p_holm"] = holm(tested.to_numpy())
        primary = datasets.loc[cohort.index]
        primary = primary[primary.verdict_included]
        value = primary.sides_minus_default
        sides, default_count = int((value > 0).sum()), int((value < 0).sum())
        mean = float(value.mean())
        threshold = SCOPES[family][-1]
        if abs(mean) < threshold:
            verdict = "equivalent in practice"
        elif mean < 0 and default_count > len(value) / 2:
            verdict = "default supported"
        elif mean > 0 and sides > len(value) / 2:
            verdict = "sides preferred"
        else:
            verdict = "mixed"
        summaries.append(dict(family=family, learner=learner, datasets=len(value), mean_sides_minus_default=mean,
                              difference_units=primary.difference_units.iloc[0], favor_sides=sides,
                              favor_default=default_count, tied=len(value)-sides-default_count,
                              significant_sides=int(((primary.p_holm < .05) & (value > 0)).sum()),
                              significant_default=int(((primary.p_holm < .05) & (value < 0)).sum()),
                              verdict=verdict))
    return cells, replay, datasets, pd.DataFrame(summaries), sha(receipt_path), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    available = [family for family in SCOPES if (args.runtime / family / "COMPLETE.json").is_file()]
    require(available and available == list(SCOPES)[:len(available)], "Families must publish in amended order")
    data = [family_data(args.runtime, family) for family in available]
    args.out.mkdir(parents=True, exist_ok=True)
    filenames = ("cells.csv", "replay.csv", "datasets.csv", "families.csv")
    for idx, name in enumerate(filenames):
        pd.concat([entry[idx] for entry in data], ignore_index=True).to_csv(args.out / name, index=False)
    families = pd.concat([entry[3] for entry in data], ignore_index=True)
    note_path = args.out / "note.md"
    if not note_path.is_file():
        note_path = Path(__file__).resolve().parent / "publication_metadata/note.md"
    preamble = note_path.read_text().split("\n## Family results\n", 1)[0].rstrip()
    notes = [preamble, "", "## Family results", ""]
    for row in families.itertuples(index=False):
        notes.append(f"- {row.family}, {row.learner}. Mean paired change {row.mean_sides_minus_default:+.6f} "
                     f"{row.difference_units} across {row.datasets} datasets. Verdict {row.verdict}.")
    notes += ["", "Tests use paired Wilcoxon signed ranks with Holm adjustment within each family and learner. "
              "Grouped barriers and yield endpoints with five or fewer blocks have descriptive differences. "
              "Expanded Buchwald–Hartwig pairs are averaged within each of ten iterations and excluded from the yield verdict."]
    (args.out / "note.md").write_text("\n".join(notes) + "\n")
    complete = len(available) == len(SCOPES)
    final_admission = args.runtime / "ADMITTED.json"
    early_admission = args.runtime / "CLASSIFICATION_ADMITTED.json"
    admission = final_admission if final_admission.is_file() else early_admission
    require(final_admission.is_file() or available == ["classification"], "Only classification can be published early")
    status = dict(status="complete" if complete else "partial", request=103, completed=available,
                  pending=[family for family in SCOPES if family not in available],
                  admission=json.loads(admission.read_text()), admission_sha256=sha(admission),
                  family_receipts={family: entry[5] for family, entry in zip(available, data, strict=True)},
                  family_receipt_sha256={family: entry[4] for family, entry in zip(available, data, strict=True)},
                  outputs_sha256={name: sha(args.out / name) for name in (*filenames, "note.md")})
    if early_admission.is_file():
        status.update(classification_admission=json.loads(early_admission.read_text()),
                      classification_admission_sha256=sha(early_admission))
    json_write(args.out / "STATUS.json", status)
    if complete:
        json_write(args.out / "COMPLETE.json", status)


if __name__ == "__main__":
    main()
