"""Shared Matplotlib style for SynRFP result figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

FONT_PREFERENCES = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
PALETTE = ["#5402a4", "#808080", "#db5b68", "#a3328c", "#ee7d4f", "#faaa35", "#1b9aa6"]
PRIMARY, SUPERVISED, TERTIARY, MAGENTA, CORAL, SECONDARY, HIGHLIGHT = PALETTE
PURPLE, GREY, ORANGE, TEAL = PRIMARY, SUPERVISED, SECONDARY, HIGHLIGHT
# Colour key of the paper. Grey is D, purple U and D+U, orange S (Fig. 1). Design factors and
# non-channel contrasts use blues, and every baseline keeps one colour in all figures.
FACTOR_COLORS = ("#08306b", "#2f6fb5", "#7fb3d5", "#c6dbef", "#cfcfcf")
DARK_BLUE, LIGHT_BLUE = FACTOR_COLORS[0], FACTOR_COLORS[2]
BASELINE_COLORS = {
    "drfp": "#3a8f5c",
    "crxnfp": "#8c6d46",
    "rdkit_diff": "#db5b68",
    "rdkit_struct": "#9a9a2e",
    "rxnfp_mlm": "#d9739f",
    "rxnfp_ft": "#d9739f",
    "rxnfp_ft_da": "#8b3a62",
    "graph": "#1a1a1a",
}
MODEL_COLORS = {"knn": PRIMARY, "mlp": TERTIARY, "xgb": SECONDARY}
TEXT = "#1a1a1a"
MUTED = "#777777"
GRID = "#e5e5e5"
POINT_GREY = "#bdbdbd"
PANEL = "#ffffff"
REFERENCE_PANEL = "#f1f3f5"
DIVERGING = LinearSegmentedColormap.from_list("signed", [TERTIARY, "white", PRIMARY])
SEQUENTIAL = LinearSegmentedColormap.from_list("magnitude", ["white", PRIMARY])


def style_params(base_size=9):
    return {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_PREFERENCES,
        "font.size": base_size,
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": base_size,
        "axes.titleweight": "bold",
        "axes.labelsize": base_size,
        "axes.titlepad": 7,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.labelspacing": 0.4,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT,
        "axes.titlecolor": TEXT,
        "text.color": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1,
        "lines.markersize": 4,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }


def apply_style(base_size=9):
    mpl.rcParams.update(style_params(base_size))


def panel_label(ax, label, x=0, y=1.035, *, fontsize=9):
    ax.text(
        x,
        y,
        label.lower(),
        transform=ax.transAxes,
        color=TEXT,
        weight="bold",
        fontsize=max(11, fontsize + 1),
        ha="left",
        va="bottom",
        clip_on=False,
    )


def _tint(color, amount=0.78):
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def violin_box(
    ax,
    positions,
    samples,
    colors,
    width=0.8,
    box_width=0.26,
    dot_size=7,
    seed=0,
    jitter=0.16,
):
    """Vertical violins with a coloured interquartile box, white median line and translucent units."""
    import numpy as np

    rng = np.random.default_rng(seed)
    for k, (p, vals) in enumerate(zip(positions, samples)):
        vals = np.asarray(vals, float)
        color = colors if isinstance(colors, str) else colors[k]
        if len(vals) >= 4 and np.ptp(vals) > 0:
            body = ax.violinplot(
                [vals], positions=[p], widths=width, showextrema=False
            )["bodies"][0]
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.5)
            body.set_alpha(0.22)
        ax.scatter(
            p + rng.uniform(-jitter, jitter, len(vals)),
            vals,
            s=dot_size,
            color=color,
            linewidths=0,
            alpha=0.5,
            zorder=3,
        )
        if len(vals) >= 3:
            ax.boxplot(
                vals,
                positions=[p],
                widths=box_width,
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
                boxprops=dict(facecolor=color, edgecolor=color, lw=0.6),
                medianprops=dict(color="white", lw=1.4),
                whiskerprops=dict(color=color, lw=0.8),
                capprops=dict(color=color, lw=0.8),
                zorder=4,
            )
        else:
            ax.scatter(
                [p],
                [vals.mean()],
                s=16,
                marker="D",
                color=color,
                edgecolors="white",
                linewidths=0.5,
                zorder=5,
            )


def group_separators(ax, xs):
    for x in xs:
        ax.axvline(x, color="#c9ced4", lw=0.7, ls=(0, (3, 3)), zorder=0)


def letter_badge(ax, letter, x=-0.06, y=1.04, color=None):
    """Bold lowercase panel letter, as in Fig. 1."""
    ax.text(
        x - 0.02,
        y,
        letter.lower(),
        transform=ax.transAxes,
        ha="left",
        va="center",
        color=TEXT,
        fontsize=9,
        fontweight="bold",
        zorder=10,
        clip_on=False,
    )


def violin_units(
    ax,
    positions,
    samples,
    colors,
    horizontal=True,
    width=0.72,
    dot_size=3.0,
    seed=0,
    jitter=0.12,
):
    """Violins of the units behind each score, with the interquartile range, median dot, mean diamond and units.

    Samples with fewer than four units are drawn as dots with the mean only.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    for k, (p, vals) in enumerate(zip(positions, samples)):
        vals = np.asarray(vals, float)
        color = colors if isinstance(colors, str) else colors[k]
        if len(vals) >= 4 and np.ptp(vals) > 0:
            body = ax.violinplot(
                [vals],
                positions=[p],
                vert=not horizontal,
                widths=width,
                showextrema=False,
            )["bodies"][0]
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.7)
            body.set_alpha(0.45)
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            if horizontal:
                ax.plot(
                    [q1, q3],
                    [p, p],
                    color=TEXT,
                    lw=2.6,
                    solid_capstyle="butt",
                    zorder=4,
                )
                ax.scatter(
                    [med],
                    [p],
                    s=9,
                    color="white",
                    edgecolors=TEXT,
                    linewidths=0.5,
                    zorder=5,
                )
            else:
                ax.plot(
                    [p, p],
                    [q1, q3],
                    color=TEXT,
                    lw=2.6,
                    solid_capstyle="butt",
                    zorder=4,
                )
                ax.scatter(
                    [p],
                    [med],
                    s=9,
                    color="white",
                    edgecolors=TEXT,
                    linewidths=0.5,
                    zorder=5,
                )
        off = p + rng.uniform(-jitter, jitter, len(vals))
        ax.scatter(
            vals if horizontal else off,
            off if horizontal else vals,
            s=dot_size,
            color=TEXT,
            linewidths=0,
            alpha=0.55,
            zorder=3,
        )
        m = vals.mean()
        ax.scatter(
            [m] if horizontal else [p],
            [p] if horizontal else [m],
            s=18,
            marker="D",
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
        )


def bars_with_dots(
    ax,
    positions,
    means,
    colors,
    points=None,
    errors=None,
    horizontal=True,
    width=0.62,
    dot_size=3.2,
    jitter=0.16,
    seed=0,
    zero_line=True,
):
    """Violin summaries of the units behind each mean (name kept for the existing callers).

    Rows without units show the mean as a diamond with its error bar.
    """
    import numpy as np

    means = np.asarray(means, float)
    if points is not None:
        violin_units(
            ax,
            positions,
            points,
            colors,
            horizontal=horizontal,
            width=width * 1.2,
            dot_size=dot_size,
            seed=seed,
            jitter=jitter * 0.75,
        )
    for k, (p, m) in enumerate(zip(positions, means)):
        color = colors if isinstance(colors, str) else colors[k]
        if points is None or len(points[k]) == 0:
            if errors is not None:
                e = float(np.asarray(errors, float)[k])
                ax.plot(
                    [m - e, m + e] if horizontal else [p, p],
                    [p, p] if horizontal else [m - e, m + e],
                    color=color,
                    lw=1.2,
                    zorder=3,
                    solid_capstyle="butt",
                )
            ax.scatter(
                [m] if horizontal else [p],
                [p] if horizontal else [m],
                s=22,
                marker="D",
                color=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=6,
            )
    if zero_line:
        (ax.axvline if horizontal else ax.axhline)(0, color=TEXT, lw=0.6, zorder=1)


def band(ax, x, mean, low, high, color, label=None, lw=1.1, alpha=0.22, marker=None):
    ax.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0, zorder=1)
    ax.plot(x, mean, color=color, lw=lw, label=label, marker=marker, ms=3, zorder=3)


def finish_figure(fig):
    # Leave only explicit separators and reference lines.
    for ax in fig.axes:
        ax.grid(False, which="both")


MONO_FILE = "/usr/share/fonts/lm/lmmono10-regular.otf"  # Latin Modern Mono, the \texttt face of the SI
SOFTWARE = (
    "SynRFP",
    "SynCat",
    "SynTemp",
    "DRFP",
    "cRXNFP",
    "RXNFP",
    "RDKit",
    "D-MPNN",
    "G-NAN",
    "YieldBERT",
    "T5Chem",
    "Parrot",
)


def mono_ticks(ax, axis="x"):
    """Set software and fingerprint names among the tick labels in the typewriter face, as \\texttt in the text."""
    from matplotlib.font_manager import FontProperties

    if not Path(MONO_FILE).exists():
        return
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for t in labels:
        if t.get_text().startswith(SOFTWARE):
            t.set_fontproperties(
                FontProperties(fname=MONO_FILE, size=t.get_fontsize() + 0.4)
            )


# One marker per method wherever symbols identify methods (matplotlib marker codes; the TikZ example
# figures draw the same shapes). Diamonds are kept for means, so no method uses them.
METHOD_MARKER = {
    "observed": "o",
    "synrfp_default": "s",
    "synrfp_optimal": "*",
    "drfp": "^",
    "crxnfp": "h",
    "rdkit_diff": "v",
    "rdkit_struct": "p",
    "rxnfp_mlm": "P",
}
