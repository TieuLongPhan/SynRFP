"""Wedge and configuration drawing shared by the stereochemistry figures."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

from rdkit import Chem
import numpy as np
import pandas as pd
from reaction import (ROOT)

GREY, RED = "#9aa3ad", "#e0525e"
d = pd.read_csv(ROOT / "data/stereo_ecreact/stereo_only_rescues.csv").set_index("r_id")
CASES = [  # r_id, configuration change (CIP, RDKit), short name
    ("ecreact_156961", "(Z) to (E)", "Maleate to fumarate"),
    ("ecreact_81393", "C3 (R) to (S)", "Ketopentose 3-epimerization"),
    ("ecreact_81419", "C4 (R) to (S)", "Aldohexose 4-epimerization"),
    ("ecreact_110110", "(Z) to not specified", "Aconitate isomerization"),
]
chk = pd.read_csv(ROOT / "data/stereo_example/ecreact_stereograph.csv").set_index("r_id")
GREEN = "#2fa37a"


def resolved(r, name):
    """Nonempty signed delta, different from the reverse, unchanged under every renumbering."""
    return (not r[f"{name}_empty"]) and (not r[f"{name}_equals_reverse"]) and r[f"{name}_renum_unchanged"] == 1


def status(c, key):
    """Plain-language result for one input: why it fails, or that it resolves the reaction."""
    if c[f"{key}_empty"]:
        return "D empty", False
    if c[f"{key}_renum_unchanged"] < 1:
        return "D changes with atom order", False
    if c[f"{key}_equals_reverse"]:
        return "D equal to the reverse", False
    return "resolved", True


from rdkit.Chem import rdDepictor
from common import draw_mol


def stereo_coords(smi):
    """RDKit 2D coordinates that keep double-bond geometry, wedges assigned by RDKit. No mirroring."""
    m = Chem.MolFromSmiles(smi)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    Chem.WedgeMolBonds(m, m.GetConformer())
    xy = np.array([[m.GetConformer().GetAtomPosition(i).x, m.GetConformer().GetAtomPosition(i).y]
                   for i in range(m.GetNumAtoms())])
    xy = xy - xy.mean(axis=0)
    _, v = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))     # rotate the long axis horizontal
    ang = np.arctan2(v[1, 1], v[0, 1])
    rot = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])  # proper rotation, det = +1
    return m, xy @ rot.T


CDK = {"O": "#FF0D0D", "N": "#3050F8", "S": "#C6C600", "P": "#FF8000", "F": "#1FF01F",
       "Cl": "#1FF01F", "Br": "#A62929", "I": "#940094"}   # CDK 2D atom colours, carbon black


def draw_stereo_rxn(cv, rxn, x0, x1, y, bond=6.2):
    left, right = rxn.split(">>")
    parts = [stereo_coords(left), None, stereo_coords(right)]
    widths = [(np.ptp(p[1][:, 0]) * bond / 1.5 + 7) if p else 9.0 for p in parts]
    x = (x0 + x1) / 2 - sum(widths) / 2
    for p, w in zip(parts, widths):
        if p is None:
            cv.arrow((x + 1.0, y), (x + w - 1.0, y), lw=.6, ms=5, color="#6b7280")
        else:
            draw_mol(cv, None, (x + w / 2, y), coords=p[1], mol=p[0], bond=bond, fontsize=5.6, label_scale=.8,
                     atom_color={a.GetIdx(): CDK[a.GetSymbol()] for a in p[0].GetAtoms() if a.GetSymbol() in CDK})
        x += w
