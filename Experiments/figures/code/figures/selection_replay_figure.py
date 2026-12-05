import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import style

SOURCES = (
    ("chemlex_amide_conversion", "ChemLex"),
    ("general_scope_aryl_yield", "Imidazole"),
    ("hte_os_suzuki_lc_area", "HTE OS"),
    ("mannich_enantiomeric_excess", "Mannich"),
    ("slap_lcms_ratio", "SLAP"),
    ("marts_db_mechanism", "MARTS"),
    ("metxbiodb_human_phase_ii", "MetXBioDB"),
    ("nicolit_mechanism", "NiCOlit"),
)
POLICIES = (
    ("rule_shortfall", style.PRIMARY),
    ("nested_shortfall", style.HIGHLIGHT),
)


def load_folds(repo):
    directory = ROOT / "data/selection_replay"
    commit, path = (directory / "SOURCE_COMMIT.txt").read_text().split()
    receipt = json.loads(
        subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{commit}:{path}/COMPLETE.json"]
        )
    )
    fold_file = directory / "folds.csv"
    if (
        sha256(fold_file.read_bytes()).hexdigest()
        != receipt["outputs_sha256"]["folds.csv"]
    ):
        raise ValueError("Selection replay fold scores failed checksum verification")
    folds = pd.read_csv(fold_file)
    key = ["placement", "source_id", "repeat", "fold"]
    if len(folds) != receipt["folds"] or folds.duplicated(key).any():
        raise ValueError(
            "Selection replay fold roster is incomplete or contains duplicate keys"
        )
    return folds[folds.placement.eq("primary")]


def plot(folds):
    style.apply_style(7)
    fig, (scores, table) = plt.subplots(
        1,
        2,
        figsize=(7.1, 3.15),
        width_ratios=(2.7, 1),
        gridspec_kw={
            "left": 0.14,
            "right": 0.99,
            "bottom": 0.16,
            "top": 0.88,
            "wspace": 0.05,
        },
    )
    positions = [0, 1, 2, 3, 4, 5.55, 6.55, 7.55]
    rng = np.random.default_rng(108)
    for position, (source, _) in zip(positions, SOURCES, strict=True):
        rows = folds[folds.source_id.eq(source)]
        if len(rows) != 25 or rows.task.nunique() != 1:
            raise ValueError(f"{source} must have 25 comparable folds")
        scale = 100 if rows.task.iloc[0] == "classification" else 1
        values = rows.du_minus_d.to_numpy() * scale
        color = style.PRIMARY if scale == 1 else style.HIGHLIGHT
        if np.ptp(values) > 0:
            violin = scores.violinplot(
                values,
                positions=[position],
                orientation="horizontal",
                widths=0.75,
                showextrema=False,
            )["bodies"][0]
            violin.set(facecolor=color, edgecolor=color, alpha=0.25)
        scores.scatter(
            values,
            position + rng.uniform(-0.13, 0.13, len(values)),
            s=5,
            color=color,
            alpha=0.55,
            linewidth=0,
        )
        q1, q3 = np.percentile(values, [25, 75])
        scores.hlines(position, q1, q3, color=color, lw=2.2)
        scores.scatter(
            values.mean(),
            position,
            marker="D",
            s=18,
            color="white",
            edgecolor=style.TEXT,
            linewidth=0.55,
            zorder=4,
        )
        shortfalls = [-rows[metric].mean() * scale for metric, _ in POLICIES]
        selections = [rows.rule_choice.eq("DU").sum(), rows.nested_pick_du.sum()]
        for i, ((_, color), shortfall, selected) in enumerate(
            zip(POLICIES, shortfalls, selections, strict=True)
        ):
            table.scatter(
                0.03 + 0.21 * i,
                position,
                s=12,
                color=color,
                alpha=selected / 25,
                linewidth=0,
            )
            table.text(
                0.15 + 0.21 * i, position, str(selected), va="center", ha="center"
            )
            table.text(
                0.62 + 0.25 * i,
                position,
                f"{shortfall + 0.0:.2f}",
                va="center",
                ha="center",
                weight="bold" if shortfall < shortfalls[1 - i] else "normal",
            )

    scores.set(
        yticks=positions,
        yticklabels=[label for _, label in SOURCES],
        xlabel="Gain from D+U (% of D RMSE or MCC points)",
        ylim=(8.05, -0.65),
    )
    scores.axvline(0, color=style.MUTED, ls="--", lw=0.65, zorder=0)
    scores.axhline(4.78, color=style.GRID, lw=0.6)
    scores.tick_params(axis="y", length=0)
    scores.spines["left"].set_visible(False)
    table.set(xlim=(0, 1), ylim=scores.get_ylim())
    table.axis("off")
    for x, text in ((0.21, "Folds choosing D+U"), (0.75, "Mean shortfall")):
        table.text(x, 1.12, text, transform=table.transAxes, ha="center", weight="bold")
    for x, text in ((0.15, "1% rule"), (0.36, "CV"), (0.62, "1% rule"), (0.87, "CV")):
        table.text(x, 1.035, text, transform=table.transAxes, ha="center")
    figure = ROOT / "figures/si/selection_replay.pdf"
    fig.savefig(figure, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the external-source policy replay from the released 25 folds per "
            "source."
        )
    )
    parser.add_argument("--synrfp", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    plot(load_folds(args.synrfp))


if __name__ == "__main__":
    main()
