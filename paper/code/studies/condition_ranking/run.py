"""Reproduce the held-out alcohol condition-selection experiment and its figure."""

import argparse
import hashlib
import io
import json
import logging
import platform
import subprocess
import sys
import tarfile
import tempfile
from functools import partial
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import matplotlib as mpl
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import schwaller_style as style
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "schematics"))
from common import MMAxes, draw_mol, mol_coords  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "https://raw.githubusercontent.com/doyle-lab-ucla/ochem-data/e739f4d4d2002218fd225de5e8b2e6c235cabd6b/deoxyF/rxns/smiles.csv"
DATA_HASH = "96c4007501888659f1a55c2900a0287d0371e7ce5bf578a8c46d15643db671dc"
SYN_REV = "37cc5e64e6345696592d807a9c3cde5d13426a6e"
LABELS = {
    "training_mean": "Training condition mean",
    "substrate_morgan": "Substrate Morgan",
    "drfp": "DRFP",
    "delta1024": "Delta (1,024)",
    "delta2048": "Delta (2,048)",
    "delta_repeat": "Delta + second delta",
    "delta_pooled": "Delta + pooled",
}


def intended_product(substrate):
    molecule = Chem.MolFromSmiles(substrate)
    alcohol = Chem.MolFromSmarts("[C;X4]-[O;H1;X2;+0]")
    candidates = set()
    for _, oxygen in molecule.GetSubstructMatches(alcohol):
        product = Chem.RWMol(molecule)
        product.ReplaceAtom(oxygen, Chem.Atom(9))
        Chem.SanitizeMol(product)
        candidates.add(Chem.MolToSmiles(product, isomericSmiles=False))
    return candidates


def load_screen(raw):
    if hashlib.sha256(raw).hexdigest() != DATA_HASH:
        raise ValueError("Source digest does not match the pinned 740-reaction screen")
    records = pd.read_csv(io.BytesIO(raw)).rename(
        columns={
            "base_SMILES": "base",
            "fluoride_SMILES": "fluoride",
            "substrate_SMILES": "substrate",
            "index": "source_index",
        }
    )
    records["yield"] = pd.to_numeric(records["yield"], errors="raise")
    keys = ["substrate", "base", "fluoride"]
    if records.duplicated(keys).any() or records[keys + ["yield"]].isna().any().any():
        raise ValueError("Unexpected duplicate or missing assay")
    molecules = []
    exclusions = []
    for substrate in sorted(records.substrate.unique()):
        group = Chem.MolToSmiles(Chem.MolFromSmiles(substrate), isomericSmiles=False)
        products = intended_product(substrate)
        if len(products) == 1:
            molecules.append((substrate, group, products.pop()))
        else:
            exclusions.append(
                {"substrate": substrate, "candidate_products": len(products)}
            )
    molecules = pd.DataFrame(
        molecules, columns=["substrate", "group", "intended_product"]
    )
    eligible = records.merge(molecules, on="substrate", validate="many_to_one")
    for field in ("base", "fluoride"):
        eligible[field] = eligible[field].map(
            lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
        )
    if (
        not (eligible.groupby("substrate").size() == 20).all()
        or eligible.duplicated(keys).any()
    ):
        raise ValueError("Condition ranking requires complete distinct alternatives")
    return eligible.sort_values(keys).reset_index(drop=True), exclusions


def make_profiles(group_molecules):
    from drfp import DrfpEncoder
    # Imported after placing the pinned SynRFP source tree on sys.path.
    from synrfp.encode.core import fingerprint_from_tokens
    from synrfp.graph.reaction import Reaction
    from synrfp.tokenizers.wl import WLTokenizer

    tokenizer = WLTokenizer(
        node_attrs=["element", "aromatic", "charge", "hcount"], edge_attrs=["order"]
    )
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    by_method = {name: [] for name in LABELS if name != "training_mean"}
    for substrate, product in group_molecules:
        rsmi = f"{substrate}>>{product}"
        reaction = Reaction.from_rsmi(rsmi)
        left = tokenizer.tokens_graph(reaction.reactant, 2)
        right = tokenizer.tokens_graph(reaction.product, 2)

        sketch = partial(fingerprint_from_tokens, left, right, sketch="parity")
        d = sketch(bits=1024)
        by_method["delta1024"].append(d)
        by_method["delta2048"].append(sketch(bits=2048))
        by_method["delta_repeat"].append(np.r_[d, sketch(bits=1024, seed=2)])
        by_method["delta_pooled"].append(np.r_[d, sketch(bits=1024, mode="union")])
        by_method["substrate_morgan"].append(
            morgan.GetFingerprintAsNumPy(Chem.MolFromSmiles(substrate))
        )
        by_method["drfp"].append(
            DrfpEncoder.encode([rsmi], n_folded_length=2048, radius=3)[0]
        )
    return by_method


def fit_and_rank(rows):
    unique = rows[["group", "intended_product"]].drop_duplicates().sort_values("group")
    if unique.group.duplicated().any():
        raise ValueError(
            "Inconsistent intended constitutional product within a substrate group"
        )
    groups = pd.Categorical(rows.group, categories=unique.group).codes
    base, fluoride = rows.base.to_numpy(), rows.fluoride.to_numpy()
    condition_kernel = (
        (1.0 + np.equal.outer(base, base))
        * (1.0 + np.equal.outer(fluoride, fluoride))
        / 4
    )
    targets = rows["yield"].to_numpy(dtype=float)
    profiles = make_profiles(unique.itertuples(index=False, name=None))
    kernels = {}
    for name, fingerprints in profiles.items():
        x = np.asarray(fingerprints, dtype=float)
        shared = x @ x.T
        union = x.sum(axis=1)[:, None] + x.sum(axis=1)[None, :] - shared
        similarity = np.divide(shared, union, out=np.ones_like(shared), where=union > 0)
        kernels[name] = (1 + similarity[np.ix_(groups, groups)]) / 2 * condition_kernel
    scores = {name: np.full(len(rows), np.nan) for name in LABELS}
    for group in np.unique(groups):
        test = np.flatnonzero(groups == group)
        train = np.flatnonzero(groups != group)
        means = rows.iloc[train].groupby(["base", "fluoride"])["yield"].mean()
        scores["training_mean"][test] = means.loc[
            list(zip(base[test], fluoride[test]))
        ].to_numpy()
        center = targets[train].mean()
        for name, kernel in kernels.items():
            matrix = kernel[np.ix_(train, train)].copy()
            matrix.flat[:: len(train) + 1] += 0.1
            weights = solve(matrix, targets[train] - center, assume_a="pos")
            scores[name][test] = kernel[np.ix_(test, train)] @ weights + center
    predictions = rows.copy()
    regrets = []
    for name, prediction in scores.items():
        if not np.isfinite(prediction).all():
            raise ValueError(f"Incomplete predictions for {name}")
        predictions[name] = prediction
        for substrate, panel in predictions.groupby("substrate", sort=True):
            picked = ranked_conditions(panel, name).head(3)
            best = panel["yield"].max()
            achieved = picked["yield"].max()
            regrets.append(
                (name, substrate, panel.group.iloc[0], best, achieved, best - achieved)
            )
    return predictions, pd.DataFrame(
        regrets, columns=["method", "substrate", "group", "best", "top3_best", "regret"]
    )


def summarize(regrets):
    pivot = regrets.pivot(
        index=["group", "substrate"], columns="method", values="regret"
    )[list(LABELS)]
    grouped = pivot.groupby(level="group")
    sums = grouped.sum().to_numpy()
    counts = grouped.size().to_numpy()
    draws = np.random.default_rng(2026).integers(len(counts), size=(10000, len(counts)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    ref = list(LABELS).index("delta2048")
    rows = []
    for i, name in enumerate(LABELS):
        values = pivot[name]
        lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
        gain_lo, gain_hi = np.quantile(boot[:, ref] - boot[:, i], [0.025, 0.975])
        rows.append(
            (
                name,
                values.mean(),
                lo,
                hi,
                (pivot.delta2048 - values).mean(),
                gain_lo,
                gain_hi,
                int((values == 0).sum()),
                len(values),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "method",
            "mean_regret",
            "lo",
            "hi",
            "gain_over_delta",
            "gain_lo",
            "gain_hi",
            "exact_best_recovered",
            "n_substrates",
        ],
    )


def write_paper_values(summary, regrets, out):
    indexed = summary.set_index("method")
    ref, ctx = indexed.loc["delta2048"], indexed.loc["delta_pooled"]
    wide = regrets.pivot(index="substrate", columns="method", values="regret")
    change = wide.delta2048 - wide.delta_pooled
    values = {
        "Delta": f"{ref.mean_regret:.2f}",
        "Pooled": f"{ctx.mean_regret:.2f}",
        "Gain": f"{ctx.gain_over_delta:.2f}",
        "Low": f"{ctx.gain_lo:.2f}",
        "High": f"{ctx.gain_hi:.2f}",
        "Baseline": f"{indexed.loc['training_mean', 'mean_regret']:.2f}",
        "Ties": str(int((change == 0).sum())),
        "Count": str(len(change)),
        "Groups": str(regrets.group.nunique()),
    }
    (out / "values.tex").write_text(
        "".join(
            rf"\newcommand{{\Rank{name}}}{{{value}}}" + "\n"
            for name, value in values.items()
        )
    )
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Encoding or rule & Mean regret & Gain over delta (interval) & Best in three \\",
        r"\midrule",
    ]
    for row in summary.itertuples():
        gain = (
            r"\textemdash"
            if row.method == "delta2048"
            else rf"\({row.gain_over_delta:.2f}\;[{row.gain_lo:.2f},\,{row.gain_hi:.2f}]\)"
        )
        label = LABELS[row.method]
        if row.method != "training_mean":
            label = rf"\texttt{{{label}}}"
        lines.append(
            rf"{label} & {row.mean_regret:.2f} & {gain} & {row.exact_best_recovered}/{row.n_substrates} \\"
        )
    (out / "summary.tex").write_text(
        "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    )


def ranked_conditions(panel, method):
    return panel.sort_values([method, "base", "fluoride"], ascending=[False, True, True])


def budget_scores(predictions):
    """Evaluate shortlist sizes using the saved order and tie-breaking rule."""
    scores = {}
    for method in LABELS:
        rows = []
        for _, panel in predictions.groupby("substrate", sort=True):
            ranked = ranked_conditions(panel, method)
            measured = ranked["yield"].to_numpy()
            rows.append(measured.max() - np.maximum.accumulate(measured)[:10])
        regrets = np.asarray(rows)
        scores[method] = (regrets.mean(axis=0), (regrets == 0).mean(axis=0))
    return scores


BASES = {"C1CCC2=NCCCN2CC1": "DBU", "CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1": "BTPP",
         "CN(C)C(=NC(C)(C)C)N(C)C": "BTMG", "CN1CCCN2CCCN=C12": "MTBD"}
FLUORIDES = {"O=S(=O)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F": "PBSF", "O=S(=O)(F)c1ccc(C(F)(F)F)cc1": "4-CF3-PhSO2F",
             "O=S(=O)(F)c1ccc(Cl)cc1": "4-Cl-PhSO2F", "O=S(=O)(F)c1ccccn1": "PyFluor",
             "O=[N+]([O-])c1ccc(S(=O)(=O)F)cc1": "4-NO2-PhSO2F"}


def tint(color, amount=.78):
    r, g, b = mpl.colors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


FIG_LABELS = {"training_mean": "Training mean", "substrate_morgan": "Substrate Morgan", "drfp": "DRFP",
              "delta1024": "D (1,024)", "delta2048": "D (2,048)", "delta_repeat": "Two D sketches",
              "delta_pooled": "D+U"}
FLUORIDE_ORDER = (("PBSF", "PBSF"), ("4-NO2-PhSO2F", "4-NO$_2$"), ("4-CF3-PhSO2F", "4-CF$_3$"),
                  ("4-Cl-PhSO2F", "4-Cl"), ("PyFluor", "PyFluor"))
BASE_ORDER = ("DBU", "MTBD", "BTMG", "BTPP")
# The alcohols whose best-of-three yield differs between D and D+U, by the substrate string of the assay.
CHANGED_NAMES = {
    "OCCCCC1=CC=CC=C1": "4-Phenyl-1-butanol",
    "FC(C=C1)=CC=C1C2=CC(CO)=NO2": "(Fluorophenyl)isoxazole\nmethanol",
    "OCC1=C(N=C(N1CC2=CC=C(C3=C(C4=NN=NN4C(C5=CC=CC=C5)(C6=CC=CC=C6)C7=CC=CC=C7)C=CC=C3)C=C2)CCCC)Cl":
        "Trityl losartan",
    "OCCC(C1=C(N2C(C3=CC=C(Cl)C=C3)=O)C=CC(OC)=C1)=C2C": "Indomethacin alcohol",
    "OCCN(CC)C(C=C1)=CC=C1/N=N/C2=CC=C([N+]([O-])=O)C=C2Cl": "Disperse Red 13",
    "OCN1C(C)=CC(C)=N1": "(Dimethylpyrazolyl)\nmethanol",
}


def yield_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list("yield", ["#f5faf9", "#b1ded7", "#4fa89d", "#0b4f4a"])


def component_strip(cv):
    """The four bases and five sulfonyl fluorides of the screen, drawn."""
    base_smiles = {name: smiles for smiles, name in BASES.items()}
    fluoride_smiles = {name: smiles for smiles, name in FLUORIDES.items()}
    items = [(name, base_smiles[name]) for name in BASE_ORDER]
    items += [(label, fluoride_smiles[name]) for name, label in FLUORIDE_ORDER]
    slot = cv.w / len(items)
    for k, (label, smiles) in enumerate(items):
        x = slot * (k + .5)
        draw_mol(cv, smiles, (x, cv.h * .47), bond=2.35, lw=.6, fontsize=4.4, color=style.TEXT, label_scale=.34,
                 thesis_colors=True)
        cv.text(x, 1.2, label, size=5.6, color=style.TEXT)
    for start, end, title in ((0, 4, "Bases"), (4, 9, "Sulfonyl fluorides")):
        cv.ax.plot([slot * start + 1.5, slot * end - 1.5], [cv.h - 3.4] * 2, color=style.GREY, lw=.6)
        cv.text(slot * (start + end) / 2, cv.h - 1.2, title, size=6.4, color=style.TEXT, weight="bold")


def yield_map(ax, predictions):
    """Measured yields as a plate: one column per alcohol, one row per base and sulfonyl fluoride."""
    frame = predictions.assign(b=predictions.base.map(BASES), f=predictions.fluoride.map(FLUORIDES))
    table = frame.pivot(index="substrate", columns=["b", "f"], values="yield")
    columns = [(base, f) for base in BASE_ORDER for f, _ in FLUORIDE_ORDER]
    table = table[columns].loc[table.max(axis=1).sort_values(ascending=False).index]
    rows = np.array([5.8 * (k // 5) + (k % 5) for k in range(20)])
    x = np.tile(np.arange(len(table)), 20)
    y = np.repeat(rows, len(table))
    values = table.to_numpy().T.ravel()
    image = ax.scatter(x, y, s=24, c=values, cmap=yield_cmap(), vmin=0, vmax=100, linewidths=.35,
                       edgecolors="#b9d4d0")
    ax.set(xlim=(-.8, len(table) - .2), ylim=(rows[-1] + .8, -.8), xticks=[], yticks=rows)
    ax.set_yticklabels([label for _ in BASE_ORDER for _, label in FLUORIDE_ORDER], fontsize=4.8)
    ax.tick_params(axis="y", length=0, pad=1)
    for k, base in enumerate(BASE_ORDER):
        ax.text(-.085, 5.8 * k + 2, base, transform=ax.get_yaxis_transform(), ha="center", va="center",
                rotation=90, fontsize=6.2, fontweight="bold")
    ax.set_xlabel(f"{len(table)} alcohols, ordered by their best yield", fontsize=6.4, labelpad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def example_plate(fig, place, predictions, colors):
    """One held-out alcohol: the three conditions chosen by D and by D+U, and the best measured one."""
    candidates = []
    for _, panel in predictions.groupby("substrate", sort=True):
        delta = ranked_conditions(panel, "delta2048").head(3)
        pooled = ranked_conditions(panel, "delta_pooled").head(3)
        best, best_delta, best_pooled = panel["yield"].max(), delta["yield"].max(), pooled["yield"].max()
        different = len(set(delta.source_index) ^ set(pooled.source_index))
        if different and best_delta == best_pooled and best_delta < best:
            candidates.append((different, delta, pooled, panel))
    if not candidates:
        raise ValueError("Expected a tie between different shortlists with positive regret")
    _, delta, pooled, example = max(candidates, key=lambda candidate: candidate[0])

    cv = MMAxes(place(86, 91, 72, 13.5))
    row = example.iloc[0]
    for smiles, x in ((row.substrate, .22), (row.intended_product, .78)):
        draw_mol(cv, smiles, (cv.w * x, cv.h * .52), bond=4.3, lw=.85, fontsize=6.2, color=style.TEXT,
                 label_scale=.5, thesis_colors=True)
    cv.arrow((cv.w * .44, cv.h * .52), (cv.w * .56, cv.h * .52), color=style.MUTED, lw=.7, ms=6)

    ax = place(111, 63.5, 43, 27)
    top = example.loc[example["yield"].idxmax()]
    groups = (("Chosen with D", list(delta.to_dict("records")), colors[0]),
              ("Chosen with D+U", list(pooled.to_dict("records")), colors[1]),
              ("Best measured", [top.to_dict()], "#0b4f4a"))
    names = dict(FLUORIDE_ORDER)
    y = 0.0
    for title, entries, color in groups:
        ax.text(-.5, y, title, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6,
                fontweight="bold", clip_on=False)
        y += 1
        for entry in entries:
            value = entry["yield"]
            ax.barh(y, value, height=.82, color=color, lw=0)
            ax.text(-.03, y, f"{BASES[entry['base']]} + {names[FLUORIDES[entry['fluoride']]]}",
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.6, clip_on=False)
            ax.text(value + 1.2, y, f"{value:g}%", va="center", fontsize=5.8,
                    fontweight="bold" if value == top["yield"] else "normal")
            y += 1
    ax.axvline(top["yield"], color=style.TEXT, lw=.6, ls=(0, (2, 2)), zorder=0)
    ax.set(xlim=(0, 80), ylim=(y - .4, -.6), xticks=[], yticks=[])
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def changed_alcohols(fig, place, regrets, colors):
    """The alcohols whose best-of-three yield differs between D and D+U: structure and the two yields."""
    wide = regrets.pivot(index="substrate", columns="method", values="top3_best")
    changed = wide[wide.delta2048 != wide.delta_pooled]
    if set(changed.index) != set(CHANGED_NAMES):
        raise ValueError("The set of changed alcohols differs from the named set")
    order = (changed.delta_pooled - changed.delta2048).sort_values(ascending=False).index
    cw, ch = 36.0, 25.0
    for k, key in enumerate(order):
        x0, y0 = 1.0 + cw * (k % 3), 27.0 - ch * (k // 3)
        cv = MMAxes(place(x0, y0, cw - 1.0, ch - 1.0))
        cv.text(cv.w / 2, cv.h - 1.3, CHANGED_NAMES[key].replace("\n", " "), size=5.8, color=style.TEXT, weight="bold")
        # long axis horizontal, bond length as large as the space above the bars allows
        mol, xy = mol_coords(key, None, False)
        xy = xy - xy.mean(axis=0)
        _, _, axes = np.linalg.svd(xy, full_matrices=False)
        xy = xy @ axes.T
        span = np.ptp(xy, axis=0) / 1.5
        top, bottom = cv.h - 3.2, 5.2
        bond = min(4.4, (cv.w - 5.0) / max(span[0], .1), (top - bottom - 2.2) / max(span[1], .1))
        middle = (xy.max(axis=0) + xy.min(axis=0)) / 2
        draw_mol(cv, key, (cv.w / 2, (top + bottom) / 2), bond=bond, lw=.7, fontsize=min(6.0, 1.6 + bond * 1.1),
                 color=style.TEXT, label_scale=min(.5, bond * .12), coords=xy - middle, mol=mol, thesis_colors=True)
        d, du = changed.delta2048[key], changed.delta_pooled[key]
        # best of three with D and with D+U, as plain text; the higher yield is bold
        for x, name, value in ((cv.w / 2 - 8.0, "D", d), (cv.w / 2 + 8.0, "D+U", du)):
            cv.text(x, 2.3, f"{name}: {value:g}% yield", size=6.0, color=style.TEXT,
                    weight="bold" if value == max(d, du) else "normal")


def plot(summary, regrets, predictions, out):
    style.apply_style(7)
    W, H = 160.0, 194.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def place(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    context, delta, drfp, baseline = style.PRIMARY, style.GREY, style.BASELINE_COLORS["drfp"], "#8c2d2d"
    method_color = {"training_mean": baseline, "substrate_morgan": "#9a9a2e", "drfp": drfp,
                    "delta1024": "#d1d5db", "delta2048": style.GREY, "delta_repeat": "#b8bfc8",
                    "delta_pooled": style.PRIMARY}
    component_strip(MMAxes(place(3, 172, 154, 18)))
    axa = place(16, 118, 130, 50)
    image = yield_map(axa, predictions)
    bar = fig.colorbar(image, cax=place(149, 118, 2, 50), ticks=[0, 50, 100])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=5.6)
    bar.set_label("Yield (%)", fontsize=6, labelpad=1)
    axb = place(23, 69, 47, 35)
    axe = place(123, 32.5, 34, 17.5)
    axf = place(123, 7.5, 34, 16)
    methods = summary.method.tolist()
    for i, row in enumerate(summary.itertuples()):
        values = regrets.loc[regrets.method.eq(row.method), "regret"].to_numpy()
        color = method_color[row.method]
        style.violin_units(axb, [i], [values], [color], horizontal=True, width=.85, dot_size=3, seed=i)
        axb.text(1.02, i, f"{row.mean_regret:.2f}", transform=axb.get_yaxis_transform(), va="center", fontsize=6)
    axb.text(1.02, -.85, "mean", transform=axb.get_yaxis_transform(), va="center", fontsize=5.8, color=style.MUTED)
    axb.set(yticks=range(len(methods)), yticklabels=[FIG_LABELS[m] for m in methods],
            ylim=(len(methods) - .4, -.6), xlim=(0, None), xlabel="Regret after three choices (points)")
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)

    example_plate(fig, place, predictions, (delta, context))
    changed_alcohols(fig, place, regrets, (delta, context))

    scores = budget_scores(predictions)
    shortlist = np.arange(1, 11)
    for row in summary.itertuples():
        mean, recovered = scores[row.method]
        if not np.isclose(mean[2], row.mean_regret) or not np.isclose(
            recovered[2] * row.n_substrates, row.exact_best_recovered
        ):
            raise ValueError(f"Saved top-three scores do not reproduce for {row.method}")
    for method, color in (("training_mean", baseline), ("drfp", drfp), ("delta2048", delta),
                          ("delta_pooled", context)):
        mean, recovered = scores[method]
        axe.plot(shortlist, mean, color=color, lw=1.5, marker="o", ms=2.6, label=FIG_LABELS[method])
        axf.plot(shortlist, 100 * recovered, color=color, lw=1.5, marker="o", ms=2.6)
    for ax in (axe, axf):
        ax.tick_params(labelsize=5.6, pad=1)
        ax.axvline(3, color=style.GREY, lw=.5, ls=":")
        ax.set(xticks=[1, 3, 5, 7, 10])
        ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    axe.set_ylabel("Mean regret (points)", fontsize=6, labelpad=1)
    axf.set_ylabel("Best recovered (%)", fontsize=6, labelpad=1)
    axf.set_xlabel("Shortlist size", fontsize=6, labelpad=1)
    axe.legend(loc="upper right", fontsize=5.4, handlelength=1, frameon=False, handletextpad=.3)

    for ax in (axb, axe, axf):
        ax.spines[["top", "right"]].set_visible(False)
    for letter, x, y, title in (("a", 1, 192, ""), ("b", 1, 109, "Regret across the 36 alcohols"),
                                ("c", 84, 109, "One held-out alcohol and its measured yields"),
                                ("d", 1, 55, "Six alcohols whose result changes"), ("e", 112, 55, "Regret by size"),
                                ("f", 112, 27, "Recovery by size")):
        fig.text(x / W, y / H, letter, fontsize=9, weight="bold", va="center", ha="left")
        fig.text((x + 5) / W, y / H, title, fontsize=6.8, weight="bold", va="center", ha="left")
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def rebuild_saved_figure(out, figure):
    path = out / "metadata.json"
    manifest = json.loads(path.read_text())
    frames = []
    for stem in ("summary", "substrate_regret", "predictions"):
        source = out / f"{stem}.csv"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != manifest["sha256"][str(source.relative_to(ROOT))]:
            raise ValueError(f"Saved condition-ranking data failed checksum verification: {source}")
        frames.append(pd.read_csv(source))
    plot(*frames, figure)
    for artifact in (Path(__file__).resolve(), figure):
        manifest["sha256"][str(artifact.relative_to(ROOT))] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest["plot_rebuild"] = {"matplotlib": mpl.__version__, "input": "saved held-out scores"}
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synrfp", type=Path)
    mode.add_argument("--plot-only", action="store_true", help="Rebuild the figure from checked saved scores")
    p.add_argument(
        "--source-csv", type=Path, help="Use an offline copy of the pinned public assay"
    )
    args = p.parse_args()
    out = ROOT / "data/condition_ranking"
    figure = ROOT / "figures/main/condition_ranking.pdf"
    if args.plot_only:
        rebuild_saved_figure(out, figure)
        return
    raw = (
        args.source_csv.read_bytes()
        if args.source_csv
        else urlopen(SOURCE, timeout=30).read()
    )
    screen, exclusions = load_screen(raw)
    source = subprocess.check_output(
        ["git", "-C", str(args.synrfp), "archive", SYN_REV, "synrfp"]
    )
    with (
        tempfile.TemporaryDirectory() as temp,
        tarfile.open(fileobj=io.BytesIO(source)) as archive,
    ):
        archive.extractall(temp, filter="data")
        sys.path.insert(0, temp)
        predictions, regrets = fit_and_rank(screen)
    summary = summarize(regrets)
    out.mkdir(exist_ok=True)
    for name, frame in (
        ("predictions", predictions),
        ("substrate_regret", regrets),
        ("summary", summary),
    ):
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    figure.parent.mkdir(exist_ok=True)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plot(summary, regrets, predictions, figure)
    write_paper_values(summary, regrets, out)
    files = [
        out / f"{stem}.csv" for stem in ("predictions", "substrate_regret", "summary")
    ]
    files += [
        out / "values.tex",
        out / "summary.tex",
        figure,
        Path(__file__),
    ]
    manifest = {
        "source": SOURCE,
        "source_sha256": DATA_HASH,
        "synrfp_revision": SYN_REV,
        "source_rows": 740,
        "eligible_rows": len(screen),
        "substrates": screen.substrate.nunique(),
        "groups": screen.group.nunique(),
        "excluded": exclusions,
        "python": platform.python_version(),
        "versions": {
            n: version(n)
            for n in (
                "rdkit",
                "drfp",
                "synkit",
                "numpy",
                "scipy",
                "pandas",
                "matplotlib",
                "networkx",
            )
        },
        "sha256": {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
    }
    (out / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
