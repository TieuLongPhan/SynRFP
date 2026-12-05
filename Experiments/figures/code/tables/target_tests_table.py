"""SI S6.2: the four tests of the training-only target ordering in one table.

The target named by the rule is listed first. Reads data/target_dependence/source_data/main_figure.csv and
data/ecreact_target_pairs/*.csv. Writes data/target_dependence/target_tests.tex.
"""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[2] / "data"
main = pd.read_csv(D / "target_dependence/source_data/main_figure.csv")
levels = pd.read_csv(D / "ecreact_target_pairs/ec_level_pairs.csv").set_index(["target", "metric"])
edits = pd.read_csv(D / "ecreact_target_pairs/ecreact_target_pair.csv")
edits = edits[(edits.scope == "all_mapped") & (edits.comparator == "d2048")].set_index("target")


def shared(panel, name):
    r = main[(main.panel == panel) & (main.target_or_contrast == name)].iloc[0]
    return r.estimate, r.interval_lower, r.interval_upper


def level(name):
    return tuple(100 * levels.loc[(name, "gain_error"), c] for c in ("estimate", "ci_low", "ci_high"))


def edit(name):
    return tuple(100 * edits.loc[name, c] for c in ("estimate", "ci_low", "ci_high"))


def cell(v, digits):
    return rf"\({v[0]:+.{digits}f}\;[{v[1]:+.{digits}f},\,{v[2]:+.{digits}f}]\)"


tests = (
    ("EnzymeMap", "points", 2, ("EC class", shared("b_gain", "EC level 2")), ("Bond edits", shared("b_gain", "Bond edits")),
     shared("b_contrast", "EC level 2 minus bond edits")),
    ("QuantumPioneer", "normalized MSE", 4, ("Enthalpy", shared("a_gain", "Reaction enthalpy")),
     ("Barrier", shared("a_gain", "Barrier")), shared("a_contrast", "Reaction enthalpy minus barrier")),
    ("ECReact, EC levels", "points", 2, ("EC level 3", level("L3")), ("EC level 1", level("L1")), level("L3_minus_L1")),
    ("ECReact, bonds", "points", 2, ("EC level 2", edit("ec_level_2")), ("Bond edits", edit("bond_edit_multiset")),
     edit("ec_level_2_minus_bond_edit")),
)
lines = [r"\begin{tabular}{@{}llrrl@{}}", r"\toprule",
         r"Test and unit & Target & Gain from context [95\% interval] & Difference [95\% interval] & Gained more? \\",
         r"\midrule"]
for k, (name, unit, digits, first, second, difference) in enumerate(tests):
    outcome = "yes" if difference[1] > 0 else "unclear"
    assert outcome == ("yes" if name == "EnzymeMap" else "unclear")
    if k:
        lines.append(r"\addlinespace")
    lines.append(f"{name} & {first[0]} & {cell(first[1], digits)} & {cell(difference, digits)} & {outcome}" + r" \\")
    lines.append(f"{unit} & {second[0]} & {cell(second[1], digits)} & &" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(D / "target_dependence/target_tests.tex").write_text("\n".join(lines) + "\n")
print("wrote target_tests.tex")
