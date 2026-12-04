"""SI table of the full-width controls (request 108, part A, data/width_control). Prints the tabular."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
g = pd.read_csv(ROOT / "data/width_control/grouped_oof.csv").set_index(
    ["dataset", "placement", "conditions", "left", "right"]).sort_index()
PLACES = (("R", "Reactants"), ("A", "Both sides"), ("S", "Outside"))


def cell(key, left, right):
    row = g.loc[key + (left, right)]
    return rf"\({row.delta_r2:+.3f}\;[{row.delta_r2_ci95_low:+.3f},\,{row.delta_r2_ci95_high:+.3f}]\)"


lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{\(R^2\)} & \multicolumn{2}{c}{Change in \(R^2\) with \(D+U\) [95\% interval]} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
         r"Placement & Indicators & \(D\) 2,048 & \(D\) 4,096 & \(D+U\) & "
         r"over \(D\) 2,048 & over \(D\) 4,096 \\"]
for dataset, name in (("bh", "Buchwald--Hartwig"), ("suzuki", "Suzuki--Miyaura")):
    lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\"]
    for placement, label in PLACES:
        for flag, indicators in ((False, "No"), (True, "Yes")):
            key = (dataset, placement, flag)
            first = g.loc[key + ("d2048_u2048", "d2048")]
            second = g.loc[key + ("d2048_u2048", "d4096")]
            mark = r"\(^{\ast}\)" if (dataset, placement, flag) == ("bh", "S", True) else ""
            lines.append(f"{label} & {indicators}{mark} & {first.right_r2:.3f} & {second.right_r2:.3f} & "
                         f"{first.left_r2:.3f} & {cell(key, 'd2048_u2048', 'd2048')} & "
                         f"{cell(key, 'd2048_u2048', 'd4096')} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
table = "\n".join(lines)
(ROOT / "data/width_control/table.tex").write_text(table + "\n")
print(table)
