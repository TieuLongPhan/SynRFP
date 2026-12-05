"""SI table from SynRFP request 78: exact signed-count classes for the nine barrier datasets."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/clustering_barrier"
NAMES = {"b97xd3": "B97XD3", "cyclo": "Cyclo", "e2": "E2", "e2sn2": "E2/SN2", "gdb7": "GDB7",
         "rdb7": "RDB7", "rgd1": "RGD1", "sn2": "SN2", "snar": "SNAr"}
d = pd.read_csv(DATA / "barrier_groups.csv").sort_values("published_mean_rmse_reduction_pct", ascending=False)
lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Reactions in repeated classes (\%)} & & \\",
         r"\cmidrule(lr){3-4}",
         r"Dataset & Reactions & D & D+U & Variance resolved (\%) & RMSE reduction (\%) \\", r"\midrule"]
for _, r in d.iterrows():
    lines.append(" & ".join([NAMES[r.dataset], f"{int(r.n_reactions):,}", f"{100 * r.D_repeated_reaction_share:.1f}",
                             f"{100 * r.DU_repeated_reaction_share:.1f}",
                             f"{100 * r.within_variance_reduction_fraction_of_dataset:.2f}",
                             f"{r.published_mean_rmse_reduction_pct:+.1f}".replace("-", "\\(-\\)")]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular*}"]
(DATA / "barrier_table.tex").write_text("\n".join(lines) + "\n")
print("wrote", DATA / "barrier_table.tex")
