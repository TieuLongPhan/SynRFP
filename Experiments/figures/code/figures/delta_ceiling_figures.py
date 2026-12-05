"""SI figure: how often exact signed counts leave labels mixed, and whether pooled counts resolve it.

Reads data/delta_ceiling/endpoint_summary.csv (SynRFP request 74, commit in SOURCE_COMMIT.txt).
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from style import schwaller_style as style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3", "mech_1": "Mech L1",
          "mech_2": "Mech L2", "schneider_b": "Schneider B", "schneider_ub": "Schneider UB",
          "syntemp_r0": "SynTemp R0", "syntemp_r1": "SynTemp R1", "syntemp_r2": "SynTemp R2", "tpl_b": "TPL B",
          "tpl_ub": "TPL UB", "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB"}

OFFSET = {"ecreact_1": (-4, -7), "ecreact_2": (4, -8), "ecreact_3": (4, 2), "schneider_ub": (3, 4),
          "syntemp_r0": (4, 4), "mech_2": (3, 3), "mech_1": (-2, -9), "uspto50k_b": (-4, 5), "uspto50k_ub": (4, -3),
          "syntemp_r2": (4, 2), "syntemp_r1": (4, -2)}
data = pd.read_csv(ROOT / "data/delta_ceiling/endpoint_summary.csv")
wl = data[data.tokenizer == "wl_r2"]
d = wl[wl.channel_set == "D"].set_index("endpoint")
du = wl[wl.channel_set == "D+U"].set_index("endpoint")
order = d.sort_values("published_mlp_context_mcc_change", ascending=False).index
share = 100 * d.collision_share
effect = d.published_mlp_context_mcc_change
rho, p = spearmanr(share, effect)

style.apply_style(7)
from matplotlib.colors import LinearSegmentedColormap
GAIN, LOSS = style.PRIMARY, style.TERTIARY
rows = list(order)
changes = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/context_score_changes.csv")
ami = changes[changes.task.eq("clustering")].groupby("dataset").benefit_difference.mean()
common = [e for e in ami.index if e in d.index]
rho_c, p_c = spearmanr(share[common], ami[common])
piv = data.pivot_table(index=["tokenizer", "endpoint"], columns="channel_set", values="ceiling")
gain = ((piv["D+U"] - piv["D"]) * 100).unstack(0)

# Table instead of a figure: one row per classification endpoint, gainers first.
def num(v, fmt):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "\u2013".replace("\u2013", "--")
    t = fmt.format(v)
    return t.replace("-", "$-$") if t.startswith("-") else t


lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Mixed-label share (\%)} & Ceiling gain & \multicolumn{2}{c}{Change, D+U $-$ D} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
         r"Benchmark & D & D+U & (points) & MLP MCC & k-means AMI \\", r"\midrule"]
for k, e in enumerate(rows):
    if k == 6:
        lines.append(r"\midrule")
    lines.append(" & ".join([LABELS[e], num(100 * d.collision_share[e], "{:.2f}"),
                             num(100 * du.collision_share[e], "{:.2f}"), num(gain.loc[e, "wl_r2"], "{:.2f}"),
                             num(effect[e], "{:+.3f}"), num(ami.get(e, np.nan), "{:+.3f}")]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular*}"]
(ROOT / "data/delta_ceiling/mixed_label_table.tex").write_text("\n".join(lines).replace("SynTemp", r"\texttt{SynTemp}") + "\n")
print("wrote mixed_label_table.tex", f"rho={rho:.3f} p={p:.4f} clustering rho={rho_c:.3f} p={p_c:.3f}")
