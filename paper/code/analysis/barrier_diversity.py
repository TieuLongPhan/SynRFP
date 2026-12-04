"""SI S7.6: label-free diversity of each barrier dataset against the RMSE gap to D-MPNN.

Diversity is computed from the standard SynRFP fingerprint (WL radius 2, parity, 2,048 bits, seed 1)
of the reactions with atom maps removed, on at most 5,000 reactions per dataset (seed 0):
  distinct  share of distinct fingerprints
  nn_sim    mean Tanimoto similarity of each reaction to its nearest other reaction
Inputs are the pooled benchmark datasets in SynProp (Data/cv5x5_all_v1, Data/regression for GDB7 and
B97XD3). The RMSE ratio is barrier configuration / D-MPNN on grouped folds
(data/benchmark_refresh/source_data). Writes data/barrier_diversity/diversity.csv, drawn by
code/tables/barrier_dmpnn_table.py.
Run:  PYTHONPATH=$SYNECO_DIR/SynRFP python code/analysis/barrier_diversity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from synrfp import synrfp

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
SP = Path(__import__("os").environ.get("SYNECO_DIR", Path.home() / "SynEco")) / "SynProp/Data"
SETS = {"cyclo": ("cv5x5_all_v1/barriers_cycloadd/pool.csv.gz", "rxn_smiles"),
        "e2": ("cv5x5_all_v1/barriers_e2/pool.csv.gz", "AAM"),
        "sn2": ("cv5x5_all_v1/barriers_sn2/pool.csv.gz", "AAM"),
        "e2sn2": ("cv5x5_all_v1/e2sn2/pool.csv.gz", "AAM"),
        "snar": ("cv5x5_all_v1/snar/pool.csv.gz", "AAM"),
        "rdb7": ("cv5x5_all_v1/barriers_rdb7/pool.csv.gz", "smiles"),
        "rgd1": ("cv5x5_all_v1/barriers_rgd1/pool.csv.gz", "smiles"),
        "gdb7": ("regression/wb97xd3.csv", None),
        "b97xd3": ("regression/b97d3.csv", None)}


def strip(side):
    m = Chem.MolFromSmiles(side)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


rows = []
for name, (path, col) in SETS.items():
    df = pd.read_csv(SP / path)
    rx = (df.rsmi + ">>" + df.psmi) if col is None else df[col]
    rx = rx.drop_duplicates().sample(min(5000, rx.nunique()), random_state=0)
    fps = []
    for r in rx:
        sides = [strip(s) for s in r.split(">>")[::2]] if r.count(">") > 2 else [strip(s) for s in r.split(">>")]
        if None in sides:
            continue
        fps.append(np.asarray(synrfp(">>".join(sides), tokenizer="wl", radius=2, sketch="parity", bits=2048, seed=1), bool))
    X = np.array(fps)
    inter = X.astype(np.int32) @ X.T.astype(np.int32)
    cnt = X.sum(1)
    union = cnt[:, None] + cnt[None, :] - inter
    sim = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    np.fill_diagonal(sim, -1)
    rows.append({"dataset": name, "n_total": len(df), "n_used": len(X),
                 "distinct": len({x.tobytes() for x in X}) / len(X), "nn_sim": sim.max(1).mean()})
    print(rows[-1])

div = pd.DataFrame(rows)
nb = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/barrier.csv")
g = nb[nb.protocol.str.endswith("group_kfold") & nb.method.eq("synrfp_optimal")].set_index("dataset").rmse_mean
dm = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/dmpnn_matched.csv")
dm = dm[dm.protocol.str.endswith("group_kfold")].set_index("dataset").rmse_mean
div["rmse_ratio"] = div.dataset.map(g / dm)
(ROOT / "data/barrier_diversity").mkdir(exist_ok=True)
div.to_csv(ROOT / "data/barrier_diversity/diversity.csv", index=False)
print(div.round(3).to_string())

from scipy.stats import spearmanr  # noqa: E402
rho = spearmanr(div.nn_sim, div.rmse_ratio)
print("spearman", round(rho.correlation, 3), round(rho.pvalue, 4))
