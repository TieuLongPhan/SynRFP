"""Verify the SynRFP yield-ablation release and rebuild the paper artifacts."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isclose
from statistics import mean
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from rdkit import Chem

from style import schwaller_style as style
from common import MMAxes, draw_mol  # noqa: E402
style.apply_style(7)


ROOT = Path(__file__).resolve().parents[2]
COMMIT = "654968ec04990a238c115095641ddefbf9f7957a"
EXPERIMENT = "Experiments/73_context_attribution"
RELEASE = f"{EXPERIMENT}/publication_metadata/e1-e2712ad3"
GAP_COMMIT = "b1f51d1603cceea067c2bd1b0e6cd3ff3b6a11c8"
GAP_RELEASE = f"{EXPERIMENT}/publication_metadata/e3-5f949724"
GAP_ARMS = ("d_pooled", "d_rehash", "d2048")
GAP_FIELDS = ("gap_mse", "gap_mse_zero", "gap_mse_reduction_from_zero")
DATASETS = {"bh": "Buchwald--Hartwig", "suzuki": "Suzuki--Miyaura"}
PUBLIC_FILES = ("results.csv", "paired.csv", "grouped_oof.csv", "manifest.json")
SENSITIVITY = ROOT / "code" / "studies" / "attribution" / "results" / "3bbcf24"


def git_blob(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])


def csv_rows(content):
    return list(csv.DictReader(StringIO(content.decode())))


def sensitivity_results():
    receipt = json.loads((SENSITIVITY / "COMPLETE.json").read_text())
    for name, digest in receipt["outputs_sha256"].items():
        if sha256((SENSITIVITY / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for sensitivity artifact {name}")
    rows = csv_rows((SENSITIVITY / "ablation.csv").read_bytes())
    fits = {(r["dataset"], r["place"], r["cond_multihot"], r["split"], r["arm"]): r for r in rows}
    folds = [f"random{i}" for i in range(10)] + [f"group{i}" for i in range(5)]
    arms = (*GAP_ARMS, "d1024")
    expected = {(d, p, c, s, a) for d in DATASETS for p in "RAS" for c in "01" for s in folds for a in arms}
    if receipt["phase"] != "complete" or receipt["fits"] != len(rows) or set(fits) != expected or len(rows) != 720:
        raise ValueError("Unexpected attribution sensitivity fit grid")
    summaries = csv_rows((SENSITIVITY / "analysis" / "paired.csv").read_bytes())
    classes = {r["dataset"]: r for r in csv_rows((SENSITIVITY / "exact_delta_classes.csv").read_bytes())
             if r["place"] == "S"}

    selected = []
    for dataset in DATASETS:
        n_rows = int(classes[dataset]["n"])
        grouped_tests = []
        with np.load(SENSITIVITY / f"splits_{dataset}.npz", allow_pickle=False) as splits:
            for fold in folds:
                train, test = splits[f"{fold}_train"], splits[f"{fold}_test"]
                if not np.array_equal(np.sort(np.concatenate((train, test))), np.arange(n_rows)):
                    raise ValueError(f"Invalid split indices for {dataset} {fold}")
                if any(int(fits[dataset, p, c, fold, arm]["n_test"]) != len(test)
                       for p in "RAS" for c in "01" for arm in arms):
                    raise ValueError(f"Test count differs from split archive for {dataset} {fold}")
                if fold.startswith("group"):
                    grouped_tests.append(fold)
            if not np.array_equal(np.sort(np.concatenate([splits[f"{s}_test"] for s in grouped_tests])),
                                  np.arange(n_rows)):
                raise ValueError(f"Grouped tests do not cover {dataset} exactly once")

        # The exact-count check reports sample variance over the cohort.
        total_ss = (n_rows - 1) * float(classes[dataset]["total_var"])
        for control in ("d_rehash", "d2048"):
            pooled = [fits[dataset, "S", "1", fold, "d_pooled"] for fold in grouped_tests]
            reference = [fits[dataset, "S", "1", fold, control] for fold in grouped_tests]
            effects = [float(p["r2"]) - float(r["r2"]) for p, r in zip(pooled, reference, strict=True)]
            row, = (r for r in summaries if (r["dataset"], r["place"], r["cond_multihot"],
                    r["family"], r["contrast"]) == (dataset, "S", "1", "group", f"d_pooled-{control}"))
            if (not isclose(mean(effects), float(row["mean"]), abs_tol=1e-10)
                    or sum(effect > 0 for effect in effects) != int(row["n_positive"])):
                raise ValueError(f"Paired summary differs from fit scores for {dataset} {control}")
            if dataset == "bh" and control == "d_rehash":
                lower, upper = float(row["lo"]), float(row["hi"])
                meets_rule = float(row["mean"]) > 0.01 and (lower > 0 or upper < 0)
                if meets_rule != receipt["bh_meets_runbook_positive_context_rule"]:
                    raise ValueError("Buchwald–Hartwig result disagrees with the frozen runbook rule")
            pooled_effect = fsum(int(r["n_test"]) * (float(r["rmse"])**2 - float(p["rmse"])**2)
                                  for p, r in zip(pooled, reference, strict=True)) / total_ss
            selected.append((row, control, pooled_effect))
    return selected


def write_sensitivity_table(directory, selected):
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Screen & Comparator & Mean fold change [95\% interval] & Folds improved & Pooled change \\",
             r"\midrule"]
    values = []
    for row, control, pooled_effect in selected:
        label = "Two delta sketches" if control == "d_rehash" else "2,048-bit delta"
        if row["dataset"] == "bh" and control == "d_rehash":
            label += r"\(^{\ast}\)"
        estimate, lo, hi = (float(row[name]) for name in ("mean", "lo", "hi"))
        lines.append(f'{DATASETS[row["dataset"]]} & {label} & '
                     rf'\({estimate:+.3f}\;[{lo:+.3f},\,{hi:+.3f}]\) & '
                     rf'{row["n_positive"]}/{row["n_splits"]} & \({pooled_effect:+.3f}\) \\')
        if control == "d_rehash":
            prefix = "RepeatBh" if row["dataset"] == "bh" else "RepeatSuzuki"
            values.extend(rf"\newcommand{{\{prefix}{label}}}{{{value:+.3f}}}"
                          for label, value in (("Fold", estimate), ("Pooled", pooled_effect)))
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (directory / "sensitivity_table.tex").write_text("\n".join(lines) + "\n")
    (directory / "sensitivity_values.tex").write_text("\n".join(values) + "\n")


def read_release(repo):
    receipt_bytes = git_blob(repo, COMMIT, f"{RELEASE}/COMPLETE.json")
    receipt = json.loads(receipt_bytes)
    if receipt["phase"] != "complete" or receipt["cells"] != 720:
        raise ValueError("Expected 720 completed fits")
    files = {name: git_blob(repo, COMMIT, f"{RELEASE}/{name}") for name in PUBLIC_FILES}
    for name, content in files.items():
        if sha256(content).hexdigest() != receipt["outputs_sha256"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
    manifest = json.loads(files["manifest.json"])
    feature_receipt = manifest["feature_receipt"]
    revision = receipt["source_revision"]
    if revision != feature_receipt["source_revision"] or feature_receipt["dirty_encoder"]:
        raise ValueError("Unexpected feature code provenance")
    for name, digest in (("features.py", feature_receipt["feature_code_sha256"]),
                         ("run_ablation.py", manifest["runner_sha256"])):
        if sha256(git_blob(repo, revision, f"{EXPERIMENT}/{name}")).hexdigest() != digest:
            raise ValueError(f"Source checksum mismatch for {name}")

    key = ("dataset", "split", "placement", "conditions")
    for name, suffix in (("results.csv", ("arm",)), ("paired.csv", ("left", "right"))):
        rows = csv_rows(files[name])
        keys = {tuple(row[column] for column in key + suffix) for row in rows}
        if len(keys) != len(rows) or len(rows) != receipt["cells"]:
            raise ValueError(f"Unexpected fit or contrast coverage in {name}")

    rows = csv_rows(files["grouped_oof.csv"])
    grouped = {}
    for row in rows:
        key = tuple(row[column] for column in ("dataset", "placement", "conditions", "left", "right"))
        grouped[key] = row
        delta = float(row["left_r2"]) - float(row["right_r2"])
        coverage = feature_receipt["coverage"][row["dataset"]]
        if (not isclose(delta, float(row["delta_r2"]), abs_tol=1e-12)
                or int(row["n_test"]) != coverage["source_rows"]
                or int(row["n_groups"]) != coverage["groups"]
                or int(row["bootstrap_valid_draws"]) != manifest["bootstrap"]["draws"]):
            raise ValueError(f"Inconsistent grouped contrast {key}")
    primary = ("bh", "S", "True", "d_pooled", "d_rehash")
    if len(grouped) != 48 or len(rows) != 48 or [key for key, row in grouped.items()
            if row["primary"] == "True"] != [primary]:
        raise ValueError("Unexpected grouped contrast coverage or primary contrast")
    return {"COMPLETE.json": receipt_bytes, **files}, grouped


def read_gap_release(repo):
    receipt_bytes = git_blob(repo, GAP_COMMIT, f"{GAP_RELEASE}/status.json")
    receipt = json.loads(receipt_bytes)
    if receipt["phase"] != "complete" or receipt["fits"] != 27:
        raise ValueError("Expected 27 completed matched-gap fits")
    files = {}
    for name, digest in receipt["outputs_sha256"].items():
        content = git_blob(repo, GAP_COMMIT, f"{GAP_RELEASE}/{name}")
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for matched-gap artifact {name}")
        files[name] = content
    manifest = json.loads(files["manifest.json"])
    runner = git_blob(repo, manifest["worktree_commit"], f"{EXPERIMENT}/run_exact_delta_pairs.py")
    if (manifest["e1_release_commit"] != COMMIT or manifest["runner_dirty"]
            or sha256(runner).hexdigest() != manifest["runner_sha256"]
            or manifest["place"] != "S" or not manifest["condition_indicators"]):
        raise ValueError("Unexpected matched-gap protocol")

    holdouts = {row["split"]: row for row in manifest["holdouts"]}
    expected = {(split, arm) for split in holdouts for arm in GAP_ARMS}
    pairs = csv_rows(files["pair_gap_scores.csv"])
    fits = csv_rows(files["fit_scores.csv"])
    for cells in (pairs, fits):
        if len(cells) != 27 or {(row["split"], row["arm"]) for row in cells} != expected:
            raise ValueError("Incomplete or duplicated matched-gap experiment cells")
    for row in pairs:
        holdout = holdouts[row["split"]]
        if (row["delta_class"] != holdout["delta_class"]
                or int(row["matched_recipes"]) != holdout["matched_recipes"]):
            raise ValueError(f"Matched-pair coverage differs for {row['split']}")
        if row["arm"] != "d_pooled" and (
            row["identical_fingerprints"] != row["matched_recipes"]
            or abs(float(row["gap_mse_reduction_from_zero"])) > 1e-6
        ):
            raise ValueError(f"Delta control failed the zero-gap check for {row['split']}")
    classes = sorted({row["delta_class"] for row in holdouts.values()})
    summary = csv_rows(files["class_gap_scores.csv"])
    by_class = {(row["delta_class"], row["arm"]): row for row in summary}
    if (len(classes) != 3 or len(summary) != 12
            or set(by_class) != {(label, arm) for label in (*classes, "macro") for arm in GAP_ARMS}):
        raise ValueError("Unexpected matched-gap summary coverage")
    for (label, arm), row in by_class.items():
        inputs = ([by_class[part, arm] for part in classes] if label == "macro" else
                  [pair for pair in pairs if (pair["delta_class"], pair["arm"]) == (label, arm)])
        if len(inputs) != 3 or any(
            not isclose(float(row[field]), mean(float(value[field]) for value in inputs), abs_tol=1e-10)
            for field in GAP_FIELDS
        ):
            raise ValueError(f"Matched-gap mean does not match {label}, {arm}")
    pooled = [row for row in pairs if row["arm"] == "d_pooled"]
    if sum(int(row["matched_recipes"]) for row in pooled) != 2368:
        raise ValueError("Expected 2,368 recipe-matched yield gaps")
    averages = [by_class[label, "d_pooled"] for label in (*classes, "macro")]
    return {"status.json": receipt_bytes, **files}, pooled, averages


def gap_reduction(row):
    return float(row["gap_mse_reduction_from_zero"])


def write_gap_tables(directory, pairs, averages):
    identifiers = [row["delta_class"] for row in averages[:-1]]
    labels = [f"Class {i}" for i in range(1, len(identifiers) + 1)] + ["Equal-class mean"]
    total_gaps = sum(int(row["matched_recipes"]) for row in pairs)
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Signed-count class & Matched gaps & Zero-gap MSE & Pooled MSE & MSE reduction \\",
             r"\midrule"]
    for label, row in zip(labels, averages):
        count = (total_gaps if row["delta_class"] == "macro" else
                 sum(int(pair["matched_recipes"]) for pair in pairs if pair["delta_class"] == row["delta_class"]))
        lines.append(f'{label} & {count:,} & {float(row["gap_mse_zero"]):.2f} & '
                     rf'{float(row["gap_mse"]):.2f} & \({gap_reduction(row):+.2f}\) \\')
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (directory / "gap_table.tex").write_text("\n".join(lines) + "\n")
    overall = averages[-1]
    baseline = float(overall["gap_mse_zero"])
    values = {"Zero": f"{baseline:.2f}", "Pooled": f'{float(overall["gap_mse"]):.2f}',
              "Reduction": f"{100 * gap_reduction(overall) / baseline:.1f}", "Gaps": f"{total_gaps:,}",
              "Holdouts": str(len(pairs)), "ImprovedClasses": str(sum(gap_reduction(row) > 0 for row in averages[:-1]))}
    macros = []
    macros += [rf"\newcommand{{\Ethree{label}}}{{{value}}}" for label, value in values.items()]
    (directory / "values.tex").write_text("\n".join(macros) + "\n")


def contrast(grouped, dataset, comparator, placement="S", indicators="True"):
    return grouped[dataset, placement, indicators, "d_pooled", comparator]


def effect(row):
    return tuple(float(row[name]) for name in
                 ("delta_r2", "delta_r2_ci95_low", "delta_r2_ci95_high"))


def write_tables(directory, grouped):
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{label}}}" for label in DATASETS.values()) + r" \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             r"Placement & Indicators" + r" & \(U\) & Two \(D\) & Change [95\% interval]" * 2 + r" \\",
             r"\midrule"]
    values = []
    for placement in ("R", "A", "S"):
        for indicators, flag in (("No", "False"), ("Yes", "True")):
            cells, marker = [], ""
            for dataset in DATASETS:
                row = contrast(grouped, dataset, "d_rehash", placement, flag)
                delta, low, high = effect(row)
                if row["primary"] == "True":
                    marker = r"\(^{\ast}\)"
                cells += [f'{float(row["left_r2"]):.3f}', f'{float(row["right_r2"]):.3f}',
                          rf"\({delta:+.3f}\;[{low:+.3f},\,{high:+.3f}]\)"]
            lines.append(f"{placement} & {indicators}{marker} & " + " & ".join(cells) + r" \\")
    for dataset in DATASETS:
        for comparator, kind in (("d_rehash", "Rehash"), ("d2048", "Delta")):
            prefix = f"Eone{'Bh' if dataset == 'bh' else 'Suzuki'}{kind}"
            row = contrast(grouped, dataset, comparator)
            delta, low, high = effect(row)
            for suffix, value in (("Gain", delta), ("Low", low), ("High", high)):
                values.append(rf"\newcommand{{\{prefix}{suffix}}}{{{value:+.3f}}}")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (directory / "key_contrasts.tex").write_text("\n".join(lines) + "\n")
    (directory / "values.tex").write_text("\n".join(values) + "\n")


def gap_panels(design, errors, pairs, averages):
    cv = MMAxes(design)
    forms = (("4-CF$_3$", "FC(F)(F)c1ccc(Br)cc1"), ("4-OMe", "COc1ccc(Br)cc1"), ("4-Et", "CCc1ccc(Br)cc1"))
    slot = cv.w / 3
    for k, (name, smiles) in enumerate(forms):
        x = slot * (k + .5)
        bromine = next(a.GetIdx() for a in Chem.MolFromSmiles(smiles).GetAtoms() if a.GetSymbol() == "Br")
        draw_mol(cv, smiles, (x, 19.5), bond=5.6, lw=.9, fontsize=6.4, color=style.TEXT, right=bromine,
                 label_scale=.55, thesis_colors=True)
        cv.text(x, 10.8, name, size=6.4, color=style.TEXT)
    cv.ax.add_patch(FancyBboxPatch((.8, 7.6), 2 * slot - 1.6, 21.4, boxstyle="round,pad=0,rounding_size=2.2",
                                   fc="none", ec=style.PRIMARY, lw=.7, ls=(0, (3, 2))))
    cv.text(slot, 3.6, "Held out together", size=6, color=style.PRIMARY)
    cv.text(2.5 * slot, 3.6, "Kept in fitting", size=6, color=style.MUTED)

    points = [[gap_reduction(pair) for pair in pairs if pair["delta_class"] == row["delta_class"]]
              for row in averages[:3]]
    jitter = np.random.default_rng(0)
    for k, values in enumerate(points):       # three holdouts per class: show the points themselves
        errors.scatter(k + jitter.uniform(-.2, .2, len(values)), values, s=20, color=style.PRIMARY, alpha=.65,
                       linewidths=0, zorder=3)
    errors.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
    errors.scatter([0, 1, 2], [gap_reduction(row) for row in averages[:3]], marker="D", s=20, color="white",
                   edgecolors=style.TEXT, linewidths=.7, zorder=7)
    errors.scatter([3.1], [gap_reduction(averages[-1])], marker="D", s=26, color=style.TEAL, edgecolors="white",
                   linewidths=.6, zorder=7)
    errors.yaxis.grid(True, color="#e5e7eb", lw=.5); errors.set_axisbelow(True)
    errors.set_xticks([0, 1, 2, 3.1])
    errors.set_xticklabels(["Aryl\nchlorides", "Aryl\niodides", "Aryl\nbromides", "Class\nmean"], fontsize=5.8)
    errors.tick_params(axis="x", length=0)
    errors.set(xlim=(-.7, 3.7), ylabel="Gap MSE reduction (points\u00b2)")
    errors.spines[["top", "right"]].set_visible(False)


ENCODINGS = (("2,048-bit D", "#4b5563"), ("two D sketches", "#b8bfc8"), ("D+U", style.PRIMARY))


def level_panel(axes, grouped):
    """Pooled out-of-fold R\u00b2 on grouped folds, indicators present, as bars for the three encodings."""
    placements = (("S", "outside graphs"), ("R", "reactant side"), ("A", "both sides"))
    for k, (ax, (dataset, name)) in enumerate(zip(axes, (("bh", "Buchwald\u2013Hartwig"),
                                                         ("suzuki", "Suzuki\u2013Miyaura")))):
        for i, (placement, _) in enumerate(placements):
            sketches = contrast(grouped, dataset, "d_rehash", placement, "True")
            wide = contrast(grouped, dataset, "d2048", placement, "True")
            values = (float(wide["right_r2"]), float(sketches["right_r2"]), float(wide["left_r2"]))
            best = max(round(v, 2) for v in values)
            for j, (value, (_, color)) in enumerate(zip(values, ENCODINGS)):
                y = i + .27 * (j - 1)
                ax.barh(y, value, height=.25, color=color, lw=0)
                ax.text(value + .012, y, f"{value:.2f}", va="center", fontsize=5.2, color=style.TEXT,
                        fontweight="bold" if round(value, 2) == best else "normal")
        ax.set(xlim=(0, .80), ylim=(2.5, -.5), xticks=[])
        ax.set_yticks(range(3), [label for _, label in placements] if k == 0 else [""] * 3, fontsize=5.8)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.set_title(name, fontsize=6.2, fontweight="bold", pad=2)


def plot(grouped, pairs, averages):
    style.apply_style(7)
    screens = (("bh", "Buchwald\u2013Hartwig"), ("suzuki", "Suzuki\u2013Miyaura"))
    placements = (("S", "Conditions outside graphs"), ("R", "Conditions on reactant side"),
                  ("A", "Conditions on both sides"))
    controls = (("d_rehash", "two D sketches", "#b8bfc8"), ("d2048", "2,048-bit D", "#4b5563"))
    W, H = 160.0, 142.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def mm(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    design, errors = mm(1.5, 104.5, 92.5, 31.5), mm(110, 109, 49.5, 27)
    outside, reactant, both = mm(12, 55, 81, 34), mm(104, 55, 55, 34), mm(12, 7.5, 81, 34)
    levels = (mm(114.5, 3, 20.5, 33), mm(138.5, 3, 20.5, 33))
    source = ROOT / "data" / "context_attribution" / "source_data" / "paired.csv"
    paired = pd.read_csv(source)
    paired = paired[(paired.left == "d_pooled") & (paired.split_type == "grouped")]
    xs = [0, .95, 2.35, 3.3, 5.4, 6.35, 7.75, 8.7]
    for ax, (placement, heading) in zip((outside, reactant, both), placements):
        samples, colors, keys = [], [], []
        for dataset, _ in screens:
            for indicators in (True, False):
                for comparator, _, color in controls:
                    cut = paired[(paired.dataset == dataset) & (paired.placement == placement)
                                 & (paired.conditions == indicators) & (paired.right == comparator)]
                    samples.append(cut.delta_r2.to_numpy())
                    colors.append(color)
                    keys.append((dataset, indicators, comparator))
        style.violin_box(ax, xs, samples, colors, width=.8, box_width=.28, dot_size=5)
        for x, (dataset, indicators, comparator) in zip(xs, keys):
            row = contrast(grouped, dataset, comparator, placement, str(indicators))
            delta, _, _ = effect(row)
            primary = row["primary"] == "True"
            ax.scatter([x], [delta], marker="D", s=30 if primary else 13, color="white",
                       edgecolors="#f59e0b" if primary else style.TEXT, linewidths=1.8 if primary else .7, zorder=7)
        style.group_separators(ax, [4.35])
        ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
        ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
        ax.set_xticks([.47, 2.82, 5.87, 8.22])
        ax.set_xticklabels(["with\nindicators", "without", "with\nindicators", "without"], fontsize=5.6)
        for centre, (_, name) in zip((1.65, 7.05), screens):
            ax.text(centre, .985, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.2,
                    fontweight="bold")
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-.7, 9.4); ax.set_ylim(-.3, .90)
        if ax is not reactant:
            ax.set_ylabel("Change in R\u00b2 with D+U", fontsize=6.5, labelpad=1)
        ax.spines[["top", "right"]].set_visible(False)
    level_panel(levels, grouped)
    gap_panels(design, errors, pairs, averages)
    handles = [Patch(facecolor=color, label=label) for label, color in ENCODINGS]
    handles.append(Line2D([], [], marker="D", color="white", mec=style.TEXT, ls="", markersize=4,
                          label="pooled estimate (c to e)"))
    # one key for c to f, on its own line between the holdout panels and the panels it describes
    fig.text(12 / W, 99.0 / H, "Key to c\u2013f", fontsize=6.2, fontweight="bold", va="center", color=style.TEXT)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(29 / W, 99.0 / H), ncol=4, frameon=False,
               fontsize=6.2, handlelength=.9, handletextpad=.4, columnspacing=2.0, borderaxespad=0)
    titles = (("a", 1, 139, "Precursor holdout (aryl bromides)"), ("b", 97, 139, "Yield gaps, same conditions"),
              ("c", 1, 92, "Conditions outside graphs"), ("d", 97, 92, "Conditions on reactant side"),
              ("e", 1, 44.5, "Conditions on both sides"), ("f", 97, 44.5, "Pooled R\u00b2, indicators present"))
    for letter, x, y, title in titles:
        fig.text(x / W, y / H, letter, fontsize=9, fontweight="bold", va="center", ha="left")
        fig.text((x + 5) / W, y / H, title, fontsize=6.8, fontweight="bold", va="center", ha="left")
    target = ROOT / "figures" / "main" / "context_attribution.pdf"
    fig.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("synrfp_repo", type=Path, help="SynRFP Git checkout with the fetched result commit")
    args = parser.parse_args()
    files, grouped = read_release(args.synrfp_repo)
    gap_files, pairs, averages = read_gap_release(args.synrfp_repo)
    sensitivity = sensitivity_results()
    directory = ROOT / "data" / "context_attribution"
    source = directory / "source_data"
    source.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (source / name).write_bytes(content)
    write_tables(directory, grouped)
    write_sensitivity_table(directory, sensitivity)
    gap_directory = directory / "e3"
    gap_directory.mkdir(exist_ok=True)
    for name, content in gap_files.items():
        (gap_directory / name).write_bytes(content)
    write_gap_tables(gap_directory, pairs, averages)
    plot(grouped, pairs, averages)


if __name__ == "__main__":
    main()
