"""Verify the target-dependence releases and build their paper displays."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from io import BytesIO, StringIO
import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem

from style import schwaller_style as style
from common import MMAxes, draw_mol, mol_coords  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
REVISION = "5c27f7d96d36c600359e02cce990100630427a49"
RELEASE = "Experiments/74_context_dependence/publication_metadata/quantumpioneer_v1"
EM_REVISION = "832e158885a35a3cac85c4c78d94e83921a8fca5"
EM_FREEZE = "84476f87587fb85675859ff5fe88bc39621a3978"
EM_RELEASE = "Experiments/74_context_dependence/publication_metadata/enzymemap_v1"
TARGETS = {"barrier": "Barrier", "deltaHrxn": "Reaction enthalpy"}
EM_TARGETS = {"ec_level_2": "EC level 2", "bond_edit_multiset": "Bond edits"}
ARMS = {
    "d2048": "2,048-bit delta",
    "d_rehash": "Two delta sketches",
    "d1024": "1,024-bit delta",
    "reactant_context": "Delta + reactant context",
    "d_pooled": "Delta + pooled context",
}


def fit_key(row):
    return row["target"], row["arm"], int(row["seed"])


def git_file(repo, revision, directory, name):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{directory}/{name}"]
    )


def release_files(repo, revision, directory, hashes_key):
    receipt = json.loads(git_file(repo, revision, directory, "RELEASE.json"))
    files = {}
    for name, checksum in receipt[hashes_key].items():
        contents = git_file(repo, revision, directory, name)
        if sha256(contents).hexdigest() != checksum:
            raise ValueError(f"Changed release file {directory}/{name}")
        files[name] = contents
    return receipt, files


def read_release(repo):
    receipt, files = release_files(repo, REVISION, RELEASE, "contents_sha256")
    scores = json.loads(files["scores.json"])
    prediction = json.loads(files["prediction.json"])
    interaction = scores["interaction"]
    fits = list(csv.DictReader(StringIO(files["fit_scores.csv"].decode())))
    native = {fit_key(row): row for row in scores["native_metrics"]}
    expected = {(t, a, s) for t in TARGETS for a in ARMS for s in (17, 29, 43)}
    if len(fits) != receipt["fit_count"] or set(native) != expected or {fit_key(row) for row in fits} != expected:
        raise ValueError("Incomplete QuantumPioneer fit grid")
    if not all(float(row[m]) == native[fit_key(row)][m] for row in fits for m in ("rmse", "mae")):
        raise ValueError("Published fit scores disagree with the summary")
    if (prediction["heldout_outcomes_scored"] or not prediction["diagnostic"]["coverage_passes"]
            or prediction["predicted_higher_gain_target"] != interaction["higher_ranked_target"]
            or prediction["frozen_utc"] >= json.loads(files["status.json"])["completed_utc"]):
        raise ValueError("Published result disagrees with the frozen prediction")

    with np.load(BytesIO(files["paired_bootstrap_draws.npz"]), allow_pickle=False) as archive:
        draws = archive["draws"]
        keys = [tuple(key) for key in archive["contrasts"]]
    gains = {(row["target"], row["comparator"]): row for row in scores["normalized_gain"]}
    if draws.shape != (10_000, 8) or set(keys) != set(gains):
        raise ValueError("Incomplete paired bootstrap release")
    for index, key in enumerate(keys):
        np.testing.assert_allclose(np.quantile(draws[:, index], [.025, .975]), gains[key]["interval"])
    high = interaction["higher_ranked_target"]
    low, = (target for target in TARGETS if target != high)
    difference = draws[:, keys.index((high, "d2048"))] - draws[:, keys.index((low, "d2048"))]
    np.testing.assert_allclose(np.quantile(difference, [.025, .975]), interaction["interval"])
    np.testing.assert_allclose(gains[high, "d2048"]["gain"] - gains[low, "d2048"]["gain"],
                               interaction["gain_difference"])

    synthetic = list(csv.DictReader(StringIO(files["synthetic/fit_scores.csv"].decode())))
    if len(synthetic) != json.loads(files["synthetic/COMPLETE.json"])["fits"] or len(synthetic) != 150:
        raise ValueError("Incomplete synthetic control")
    return scores, prediction, native, gains, difference, synthetic


def read_enzymemap(repo):
    receipt, files = release_files(repo, EM_REVISION, EM_RELEASE, "files_sha256")
    scores = json.loads(files["scores.json"])
    prediction = json.loads(files["prediction.json"])
    verified = json.loads(files["VERIFIED.json"])
    plan = json.loads(files["plan.json"])
    coverage = json.loads(files["input_coverage.json"])["splits"]
    status = json.loads(files["status.json"])
    fits = list(csv.DictReader(StringIO(files["fit_scores.csv"].decode())))
    fit_receipts = json.loads(files["fit_receipts.json"])
    expected = {(t, a, s) for t in EM_TARGETS for a in ARMS for s in (17, 29, 43)}
    if (receipt["status"] != "verified" or status["phase"] != "complete"
            or len(fits) != len(fit_receipts) or len(fits) != len(expected)
            or len(fits) != receipt["fit_count"] or len(fits) != status["verified_fits"]
            or {fit_key(row) for row in fits} != expected
            or {fit_key(row) for row in fit_receipts} != expected
            or any(row["plan_sha256"] != sha256(files["plan.json"]).hexdigest() for row in fit_receipts)):
        raise ValueError("Incomplete EnzymeMap fit grid")
    frozen_prediction = git_file(repo, EM_FREEZE, EM_RELEASE, "prediction.json")
    subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor",
                    EM_FREEZE, receipt["analysis_commit"]], check=True)
    predicted = prediction["higher_gain_target"]
    interaction = scores["interaction"]
    if (files["prediction.json"] != frozen_prediction
            or plan["prediction_sha256"] != sha256(frozen_prediction).hexdigest()
            or verified["prediction_sha256"] != plan["prediction_sha256"]
            or prediction["scope"] != "training_only" or prediction["model_fits"]
            or not verified["training_only"] or verified["heldout_model_fits"]
            or not prediction["coverage_passes"] or predicted != interaction["higher_ranked_target"]
            or datetime.fromisoformat(verified["verified_utc"]) >= datetime.fromisoformat(status["utc"])):
        raise ValueError("EnzymeMap result disagrees with the frozen prediction")
    if (scores["bootstrap_draws"] != 10_000 or scores["gain_unit"] != "group_weighted_error_fraction"
            or scores["rows"] != coverage["test"]["admitted_rows"]
            or scores["groups"] != coverage["test"]["retained_group_count"]):
        raise ValueError("Inconsistent EnzymeMap scoring population or scale")
    gains = {(row["target"], row["comparator"]): row for row in scores["estimates"]}
    if len(gains) != len(scores["estimates"]) or set(gains) != {
        (target, arm) for target in EM_TARGETS for arm in ARMS if arm != "d_pooled"
    }:
        raise ValueError("Incomplete EnzymeMap contrasts")
    # The release contains per-fit scores and published endpoints of intervals.
    # The group-level losses needed for a new bootstrap are held by the authors.
    accuracy = {fit_key(row): float(row["group_accuracy"]) for row in fits}
    for (target, arm), row in gains.items():
        differences = [accuracy[target, "d_pooled", seed] - accuracy[target, arm, seed]
                       for seed in (17, 29, 43)]
        np.testing.assert_allclose(np.mean(differences), row["gain"], atol=1e-12)
    other = interaction["other_target"]
    if set((predicted, other)) != set(EM_TARGETS):
        raise ValueError("Incorrect EnzymeMap target contrast")
    np.testing.assert_allclose(gains[predicted, "d2048"]["gain"] - gains[other, "d2048"]["gain"],
                               interaction["gain_difference"], atol=1e-12)
    return scores, prediction, fits, gains, coverage


def formatted_effect(estimate, interval, decimals=4):
    lower, upper = interval
    return rf"{estimate:+.{decimals}f}\;[{lower:+.{decimals}f},\,{upper:+.{decimals}f}]"


def write_table(path, columns, rows):
    lines = [rf"\begin{{tabular}}{{@{{}}l{'r' * (len(columns) - 1)}@{{}}}}", r"\toprule",
             " & ".join(columns) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n")


def write_results(directory, scores, prediction, native, gains):
    interaction = scores["interaction"]
    contrast_rows = [[label, *(rf"\({formatted_effect(gains[t, arm]['gain'], gains[t, arm]['interval'])}\)"
                               for t in TARGETS)] for arm, label in ARMS.items() if arm != "d_pooled"]
    write_table(directory / "contrasts.tex", ["Comparator", *TARGETS.values()], contrast_rows)
    error_rows = []
    for arm, label in ARMS.items():
        values = []
        for target in TARGETS:
            for metric in ("rmse", "mae"):
                per_seed = [row[metric] for (t, a, _), row in native.items() if (t, a) == (target, arm)]
                values.append(rf"\({np.mean(per_seed):.3f}\pm{np.std(per_seed, ddof=1):.3f}\)")
        error_rows.append([label, *values])
    write_table(directory / "native_errors.tex",
                ["Encoding", "Barrier RMSE", "Barrier MAE", "Enthalpy RMSE", "Enthalpy MAE"], error_rows)
    macros = {
        "QPTestRows": f"{scores['n_rows']:,}".replace(",", "{,}"),
        "QPTestGroups": f"{scores['n_groups']:,}".replace(",", "{,}"),
        "QPCoverage": f"{100 * prediction['diagnostic']['coverage']:.1f}",
        "QPBarrierGain": formatted_effect(gains["barrier", "d2048"]["gain"],
                                          gains["barrier", "d2048"]["interval"]),
        "QPEnthalpyGain": formatted_effect(gains["deltaHrxn", "d2048"]["gain"],
                                           gains["deltaHrxn", "d2048"]["interval"]),
        "QPInteraction": formatted_effect(interaction["gain_difference"], interaction["interval"]),
    }
    (directory / "values.tex").write_text(
        "\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()) + "\n"
    )


def percentage_point_effect(row, estimate_key="gain"):
    return formatted_effect(100 * row[estimate_key], [100 * limit for limit in row["interval"]], 2)


def write_enzymemap_figure_values(path, prediction, fits):
    """Per-seed EnzymeMap values: the training-only rule and the test errors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "target", "seed", "percent"))
        for target, value in prediction["group_weighted_delta_minus_context_error"].items():
            writer.writerow(("training_error_cut", target, "", 100 * value))
        for row in fits:
            if row["arm"] in ("d2048", "d_pooled"):
                writer.writerow((f"test_error_{row['arm']}", row["target"], row["seed"],
                                 100 * (1 - float(row["group_accuracy"]))))


def write_enzymemap_results(directory, scores, prediction, fits, gains, coverage):
    contrasts = [[label, *(rf"\({percentage_point_effect(gains[target, arm])}\)"
                           for target in EM_TARGETS)]
                 for arm, label in ARMS.items() if arm != "d_pooled"]
    write_table(directory / "enzymemap_contrasts.tex", ["Comparator", *EM_TARGETS.values()], contrasts)

    errors = []
    for arm, label in ARMS.items():
        values = []
        for target in EM_TARGETS:
            rows = [row for row in fits if row["arm"] == arm and row["target"] == target]
            for metric in ("group_accuracy", "accuracy"):
                per_seed = [100 * (1 - float(row[metric])) for row in rows]
                values.append(rf"\({np.mean(per_seed):.2f}\pm{np.std(per_seed, ddof=1):.2f}\)")
        errors.append([label, *values])
    write_table(directory / "enzymemap_errors.tex",
                ["Encoding", "EC group error", "EC row error", "Bond-edit group error", "Bond-edit row error"], errors)

    columns = ["Partition", "Source rows", "Retained rows", "Source groups", "Retained groups", "Unequal composition"]
    keys = ("source_rows", "admitted_rows", "source_group_count", "retained_group_count")
    rows = [[name.capitalize(), *(f"{coverage[name][key]:,}" for key in keys),
             f"{coverage[name]['refused_composition_counts']['unbalanced']:,}"]
            for name in ("train", "validation", "test")]
    write_table(directory / "enzymemap_coverage.tex", columns, rows)

    interaction = scores["interaction"]
    counts = {
        "EMTestRows": scores["rows"], "EMTestGroups": scores["groups"],
        "EMTestSourceRows": coverage["test"]["source_rows"],
        "EMTrainRows": coverage["train"]["admitted_rows"],
        "EMValidationRows": coverage["validation"]["admitted_rows"],
        "EMQueryRows": prediction["eligible_queries"], "EMQueryGroups": prediction["query_groups"],
        "EMExactClasses": prediction["exact_delta_classes"],
    }
    macros = {
        **{key: f"{count:,}".replace(",", "{,}") for key, count in counts.items()},
        "EMTrainingCoverage": f"{100 * prediction['coverage_fraction']:.1f}",
        "EMTestAdmission": f"{100 * scores['rows'] / coverage['test']['source_rows']:.1f}",
        "EMECGain": percentage_point_effect(gains["ec_level_2", "d2048"]),
        "EMBondGain": percentage_point_effect(gains["bond_edit_multiset", "d2048"]),
        "EMInteraction": percentage_point_effect(interaction, "gain_difference"),
        "EMInteractionPoint": f"{100 * interaction['gain_difference']:.2f}",
    }
    (directory / "enzymemap_values.tex").write_text(
        "\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()) + "\n"
    )


def synthetic_gains(synthetic):
    losses = {(int(r["grid_seed"]), float(r["a"]), r["task"], r["arm"]): float(r["loss"])
              for r in synthetic}
    levels = sorted({key[1] for key in losses})
    grids = sorted({key[0] for key in losses})
    gains = {(task, arm): np.array([[losses[g, a, task, "d2048"] - losses[g, a, task, arm]
                                   for a in levels] for g in grids])
             for task in ("regression", "classification") for arm in ("d_pooled", "shuffled_pooled")}
    return grids, levels, gains


def primary_effects(scores, gains, em_scores, em_gains):
    pairs = (
        ("QuantumPioneer", TARGETS, gains, scores["interaction"], 1, "normalized MSE"),
        ("EnzymeMap", EM_TARGETS, em_gains, em_scores["interaction"], 100, "percentage points"),
    )
    panels = {}
    for (gains_panel, contrast_panel), (dataset, labels, estimates, interaction, scale, unit) in zip(
        (("c", "d"), ("e", "f")), pairs
    ):
        panels[gains_panel] = [(dataset, label, scale * estimates[target, "d2048"]["gain"],
                               *(scale * limit for limit in estimates[target, "d2048"]["interval"]), unit)
                              for target, label in labels.items()]
        higher = labels[interaction["higher_ranked_target"]]
        other = next(label for label in labels.values() if label != higher)
        panels[contrast_panel] = [(dataset, f"{higher} minus {other.lower()}",
                                   scale * interaction["gain_difference"],
                                   *(scale * limit for limit in interaction["interval"]), unit)]
    return panels


EC_NAMES = {"1": "Oxidoreductases", "2": "Transferases", "3": "Hydrolases", "4": "Lyases",
            "5": "Isomerases", "6": "Ligases"}
GAIN_C, LOSS_C = "#5402a4", "#6b7280"   # D+U purple, D grey, as in Fig. 1
FIRST_C, SECOND_C = "#1b9aa6", "#e08a00"  # target the rule ranked first, and the other target
CENTER = "#e5484d"                        # transferred group or inverted center


def draw_reaction(cv, items):
    """items: (kind, content, x fraction, bond length in mm); kinds are mol, text and arrow."""
    y = cv.h / 2 - .3
    for kind, content, fraction, bond in items:
        x = fraction * cv.w
        if kind == "arrow":
            cv.arrow((x - 3.6, y), (x + 3.6, y), color=style.TEXT, lw=.7, ms=6)
        elif kind == "text":
            cv.text(x, y, content, size=7.4, color=style.TEXT)
        else:
            pos = draw_mol(cv, content, (x, y), bond=bond, lw=1.0, fontsize=7.4, color=style.TEXT, label_scale=.62,
                           thesis_colors=True)
            for atom in Chem.MolFromSmiles(content).GetAtoms():
                if atom.GetNumRadicalElectrons():
                    px, py = pos[atom.GetIdx()]
                    cv.ax.plot([px + 1.9], [py + 1.7], "o", ms=2.2, color=style.TEXT, mew=0)


def read_ec_composition():
    """Request 77: EC main class of EnzymeMap reactions that gain or lose with pooled context."""
    frame = pd.read_csv(ROOT / "data" / "case_composition" / "enzymemap_composition.csv", dtype={"label": str})
    main = frame[frame.statistic == "ec_main"].set_index("label")
    test = frame[(frame.statistic == "composition_test") & (frame.label.str.contains("main"))].iloc[0]
    return main, test


ARMS_SHOWN = (("d1024", "D 1,024"), ("d_rehash", "two D\nsketches"), ("d2048", "D 2,048"),
              ("reactant_context", "D +\nreactant"))


def violin(ax, x, values, color, width):
    """Violin of bootstrap draws with the 95% interval as a box and the median in white."""
    body = ax.violinplot([values], positions=[x], widths=width, showextrema=False, points=200)["bodies"][0]
    body.set_facecolor(color); body.set_edgecolor(color); body.set_linewidth(.5); body.set_alpha(.32)
    low, q1, median, q3, high = np.percentile(values, [2.5, 25, 50, 75, 97.5])
    ax.plot([x, x], [low, high], color=color, lw=.9, zorder=3)
    for end in (low, high):
        ax.plot([x - width * .13, x + width * .13], [end, end], color=color, lw=.9, zorder=3)
    ax.add_patch(plt.Rectangle((x - width * .16, q1), width * .32, q3 - q1, fc=color, ec="none", zorder=4))
    ax.plot([x - width * .16, x + width * .16], [median, median], color="white", lw=1.2, zorder=5)
    return low, high


def significance(ax, x, low, high, y):
    mark = "*" if low > 0 or high < 0 else "ns"
    ax.text(x, y, mark, ha="center", va="bottom", fontsize=9 if mark == "*" else 5.8, color=style.TEXT)


def draw_gains(ax, draws, gains, errors, targets, scale, ylim, ylabel, fmt):
    """Reduction in test error by D+U against each other encoding, for the two targets of one dataset."""
    ax.axhline(0, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=1)
    for x, (arm, _) in enumerate(ARMS_SHOWN):
        for offset, (target, _, color) in zip((-.21, .21), targets):
            values = scale * draws[f"{target}__vs_{arm}"]
            np.testing.assert_allclose(np.quantile(values, [.025, .975]),
                                       scale * np.asarray(gains[target, arm]["interval"]))
            low, high = violin(ax, x + offset, values, color, .4)
            significance(ax, x + offset, low, high, values.max() + .01 * (ylim[1] - ylim[0]))
            ax.text(x + offset, -.215, fmt.format(errors[target][arm]), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=5.8, color=color)
    ax.set(xticks=range(len(ARMS_SHOWN)), xlim=(-.55, len(ARMS_SHOWN) - .45), ylim=ylim, ylabel=ylabel)
    ax.set_xticklabels([label for _, label in ARMS_SHOWN], fontsize=6, linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.yaxis.grid(True, color="#eceef1", lw=.5); ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=color, ec="none") for *_, color in targets]
    names = [f"{name} (D+U {fmt.format(errors[target]['d_pooled'])})" for target, name, _ in targets]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.2, frameon=False,
              handlelength=.8, handleheight=.8, handletextpad=.4, columnspacing=1.0, borderaxespad=.2)


def draw_contrast(ax, draws, targets, scale, interaction, ylim, digits):
    """Gain of the target ranked first minus the gain of the other one, against the 2,048-bit delta."""
    first, second = targets[0][0], targets[1][0]
    values = scale * (draws[f"{first}__vs_d2048"] - draws[f"{second}__vs_d2048"])
    np.testing.assert_allclose(np.quantile(values, [.025, .975]), scale * np.asarray(interaction["interval"]))
    ax.axhline(0, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=1)
    low, high = violin(ax, 0, values, "#374151", .66)
    significance(ax, 0, low, high, values.max() + .01 * (ylim[1] - ylim[0]))
    estimate = scale * interaction["gain_difference"]
    ax.text(0, -.04, f"{estimate:+.{digits}f}\n[{low:+.{digits}f}, {high:+.{digits}f}]",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=style.TEXT)
    ax.set(xticks=[], xlim=(-.55, .55), ylim=ylim)
    ax.yaxis.grid(True, color="#eceef1", lw=.5); ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def red_bond(ax, positions, mol, i, j, bond):
    """Redraw one bond of an unlabelled or terminal group in the reaction-center colour."""
    p, q = positions[i], positions[j]
    u = (q - p) / np.hypot(*(q - p))
    n = np.array([-u[1], u[0]])
    labelled = [mol.GetAtomWithIdx(k).GetSymbol() != "C" for k in (i, j)]
    a, b = p + u * 1.25 * labelled[0], q - u * 1.25 * labelled[1]
    double = mol.GetBondBetweenAtoms(i, j).GetBondTypeAsDouble() == 2
    for shift in ((bond * .085, -bond * .085) if double else (0,)):
        ax.plot(*zip(a + n * shift, b + n * shift), color=CENTER, lw=1.05, zorder=2.5, solid_capstyle="round")


def draw_transfer(cv, smiles, center, bond):
    """A transaminase partner with the group that moves (amino or carbonyl oxygen) in red."""
    mol = Chem.MolFromSmiles(smiles)
    match = (mol.GetSubstructMatches(Chem.MolFromSmarts("[CX4;!$(C(=O)O)][NH2]"))
             or mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3;!$(C(=O)O)]=O")))
    if len(match) != 1:
        raise ValueError(f"Expected one transferred group in {smiles}")
    carbon, hetero = match[0]
    positions = draw_mol(cv, smiles, center, bond=bond, lw=.85, fontsize=6.2, color=style.TEXT, label_scale=.5,
                         atom_color={hetero: CENTER})
    red_bond(cv.ax, positions, mol, carbon, hetero, bond)


def draw_sugar(cv, smiles, center, bond, inverted):
    """A sugar phosphate with wedged and hashed bonds from its recorded stereocenters, one drawn in red."""
    mol, xy = mol_coords(smiles, None, False)
    stereo = Chem.Mol(mol)
    conformer = Chem.Conformer(stereo.GetNumAtoms())
    for k, (x, y) in enumerate(xy):
        conformer.SetAtomPosition(k, (float(x), float(y), 0.0))
    stereo.RemoveAllConformers()
    stereo.AddConformer(conformer)
    Chem.WedgeMolBonds(stereo, stereo.GetConformer())
    wedges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondDir()) for b in stereo.GetBonds()
              if b.GetBondDir() in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH)]
    if inverted not in [i for i, *_ in wedges]:
        raise ValueError("The inverted center carries no wedge")
    hidden = {mol.GetBondBetweenAtoms(i, j).GetIdx() for i, j, _ in wedges}
    red = {j: CENTER for i, j, _ in wedges if i == inverted}
    positions = draw_mol(cv, smiles, center, bond=bond, lw=.85, fontsize=6.2, color=style.TEXT, label_scale=.5,
                         coords=xy, mol=mol, atom_color=red, skip=hidden)
    for i, j, direction in wedges:
        color = CENTER if i == inverted else style.TEXT
        p, q = positions[i], positions[j]
        u = (q - p) / np.hypot(*(q - p))
        n = np.array([-u[1], u[0]])
        end = q - u * (1.25 if mol.GetAtomWithIdx(j).GetSymbol() != "C" else 0)
        if direction == Chem.BondDir.BEGINWEDGE:
            cv.ax.add_patch(plt.Polygon([p, end + n * .55, end - n * .55], fc=color, ec="none", zorder=2.5))
        else:
            for t in np.linspace(.15, 1, 5):
                m = p + (end - p) * t
                cv.ax.plot(*zip(m + n * .58 * t, m - n * .58 * t), color=color, lw=.7, zorder=2.5)


def draw_example(cv, case, only):
    """One held-out EnzymeMap reaction from data/chemistry_cases/case_f.csv, titled by the fingerprint that got it."""
    row = pd.read_csv(ROOT / "data" / "chemistry_cases" / "case_f.csv").set_index("case_id").loc[case]
    left, right = (side.split(".") for side in row.reaction.split(">>"))
    cv.text(5.5, cv.h - 2.2, f"Correct only with {only}", size=6.8, color=style.TEXT, ha="left", weight="bold")
    y = cv.h * .52
    two = len(left) == 2
    slots = (((left[0], .09), ("+", .19), (left[1], .32), (">", .50), (right[0], .65), ("+", .755),
              (right[1], .88)) if two else ((left[0], .23), (">", .50), (right[0], .77)))
    for item, fraction in slots:
        x = fraction * cv.w
        if item == ">":
            reach = 4.0
            cv.arrow((x - reach, y), (x + reach, y), color=style.TEXT, lw=.8, ms=7)
        elif item == "+":
            cv.text(x, y, "+", size=8, color=style.MUTED)
        elif two:
            draw_transfer(cv, item, (x, y), 5.6)
        else:
            draw_sugar(cv, item, (x, y), 4.8, inverted=6)
    cv.text(cv.w / 2, 2.0, f"EC {row.true_ec_label}: D predicts {row.pred_D_ec}, D+U {row.pred_DU_ec}",
            size=6.6, color=style.TEXT)


def draw_main_figure(path, native, gains, em_fits, em_gains, interaction, em_interaction):
    style.apply_style(7)
    main, _ = read_ec_composition()
    draws = np.load(ROOT / "data" / "target_dependence" / "source_data" / "gain_draws.npz")
    arms = [arm for arm, _ in ARMS_SHOWN] + ["d_pooled"]
    qp = {target: {arm: np.mean([row["rmse"] for (t, a, _), row in native.items() if (t, a) == (target, arm)])
                   for arm in arms} for target in TARGETS}
    em = {target: {arm: np.mean([100 * (1 - float(row["group_accuracy"])) for row in em_fits
                                 if (row["target"], row["arm"]) == (target, arm)])
                   for arm in arms} for target in EM_TARGETS}
    qp_targets = (("deltaHrxn", "Enthalpy", FIRST_C), ("barrier", "Barrier", SECOND_C))
    em_targets = (("ec_level_2", "EC class", FIRST_C), ("bond_edit_multiset", "Bond edits", SECOND_C))
    if interaction["higher_ranked_target"] != "deltaHrxn" or em_interaction["higher_ranked_target"] != "ec_level_2":
        raise ValueError("Targets are not in the order the rule ranked them")

    W, H = 160.0, 140.5
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def mm(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    strips = [MMAxes(mm(12, 123.5, 104, 12)), MMAxes(mm(12, 66, 104, 12))]
    a, b = mm(15, 91, 101, 28), mm(130, 91, 29, 43.5)
    c, d = mm(15, 33.5, 101, 28), mm(130, 33.5, 29, 43.5)
    left_example, right_example = mm(0, 0, 87, 24), mm(86, 0, 74, 24)
    draw_gains(a, draws, em_gains, em, em_targets, 100, (-4.2, 6.8), "Error reduced by D+U\n(percentage points)",
               "{:.1f}")
    draw_contrast(b, draws, em_targets, 100, em_interaction, (-1.5, 9.0), 2)
    draw_gains(c, draws, gains, qp, qp_targets, 100, (-.7, 4.9), "Error reduced by D+U\n(normalized MSE \u00d7 100)",
               "{:.2f}")
    draw_contrast(d, draws, qp_targets, 100, interaction, (-1.8, 1.8), 2)
    for ax, unit in ((a, "error %"), (c, "RMSE")):
        ax.text(-.02, -.215, unit, transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=style.MUTED)
    fig.canvas.draw()
    draw_reaction(strips[1], [
        ("text", "HOO•", .07, 0), ("mol", "CC(CC=O)C1CC1", .28, 5.4), ("arrow", "", .51, 0),
        ("mol", "C[C](CC=O)C1CC1", .72, 5.4), ("text", "H$_2$O$_2$", .94, 0)])
    draw_reaction(strips[0], [
        ("mol", "CCO", .15, 7.4), ("text", "NAD$^+$", .33, 0), ("arrow", "", .51, 0),
        ("mol", "CC=O", .71, 7.4), ("text", "NADH", .90, 0)])
    draw_example(MMAxes(left_example), "F_enzymemap_gain_01", "D+U")
    draw_example(MMAxes(right_example), "F_enzymemap_loss_05", "D")
    fig.align_ylabels([a, c])
    for letter, x, y in (("a", 1, 137.5), ("b", 119, 137.5), ("c", 1, 80), ("d", 119, 80), ("e", 1, 21.8),
                         ("f", 87, 21.8)):
        fig.text(x / W, y / H, letter, fontweight="bold", fontsize=9, va="center", ha="left")
        if letter in "bd":
            fig.text((x + 4.5) / W, y / H, "Difference of the targets", fontweight="bold", fontsize=6.8,
                     va="center", ha="left")
    for y, name in ((137.5, "EnzymeMap"), (80, "QuantumPioneer")):
        fig.text(5.5 / W, y / H, name, fontweight="bold", fontsize=6.8, va="center", ha="left")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_plot_values(path, grids, levels, controlled_gains, effects):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("panel", "source", "target_or_contrast", "encoding", "grid_seed", "context_weight",
                         "estimate", "interval_lower", "interval_upper", "unit"))
        for panel, task, unit in (("a", "regression", "normalized MSE"), ("b", "classification", "error fraction")):
            for (key, arm), values in controlled_gains.items():
                if key != task:
                    continue
                for grid, row in zip(grids, values):
                    writer.writerows((panel, "synthetic", task, arm, grid, level, estimate, "", "", unit)
                                     for level, estimate in zip(levels, row))
        for panel, rows in effects.items():
            writer.writerows(({'c':'a_gain','d':'a_contrast','e':'b_gain','f':'b_contrast'}[panel], dataset, target, "d_pooled", "", "", point, low, high, unit)
                             for dataset, target, point, low, high, unit in rows)


def write_micro_errors(path, fits):
    """Reaction-weighted test error (mean over seeds), beside the group-weighted error of the main analysis."""
    lines = []
    for target, tag in (("ec_level_2", "EC"), ("bond_edit_multiset", "Bond")):
        for arm, name in (("d2048", "Delta"), ("d_pooled", "Pooled")):
            values = [100 * (1 - float(r["accuracy"])) for r in fits if (r["target"], r["arm"]) == (target, arm)]
            if len(values) != 3:
                raise ValueError("Expected three seeds")
            lines.append(rf"\newcommand{{\EMMicro{tag}{name}}}{{{np.mean(values):.1f}}}")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synrfp", type=Path)
    args = parser.parse_args()
    scores, prediction, native, gains, difference, synthetic = read_release(args.synrfp)
    em_scores, em_prediction, em_fits, em_gains, em_coverage = read_enzymemap(args.synrfp)
    directory = ROOT / "data" / "target_dependence"
    directory.mkdir(parents=True, exist_ok=True)
    write_results(directory, scores, prediction, native, gains)
    write_enzymemap_results(directory, em_scores, em_prediction, em_fits, em_gains, em_coverage)
    write_enzymemap_figure_values(directory / "source_data" / "enzymemap_figure.csv", em_prediction, em_fits)
    write_micro_errors(directory / "enzymemap_micro.tex", em_fits)
    grids, levels, controlled_gains = synthetic_gains(synthetic)
    effects = primary_effects(scores, gains, em_scores, em_gains)
    draw_main_figure(ROOT / "figures" / "main" / "target_dependence_main.pdf", native, gains, em_fits, em_gains,
                     scores["interaction"], em_scores["interaction"])
    write_plot_values(directory / "source_data" / "main_figure.csv", grids, levels, controlled_gains, effects)
    print("Verified 60 held-out fits and 150 synthetic fits, and replayed 10,000 QuantumPioneer draws.")


if __name__ == "__main__":
    main()
