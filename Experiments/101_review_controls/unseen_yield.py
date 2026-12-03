"""SI S5.1: numeric yield on the same wholly unseen substrates as the success test.

Random forest regressors (500 trees, square-root feature sampling, seed 42) for yield with the signed delta D and
the default D+U, on the 40 released cluster holdouts. Holdouts, eligibility (at least 100 test reactions whose
aryl halide and amine are both absent from training) and the test over ten iterations follow
run100.py (request 100). Primary metric R2 on the unseen reactions.

  PYTHONPATH=<clean export> python unseen_yield.py BH_HTE_Curated_Dataset_v20260219.csv Yield OUT
Writes OUT/unseen_yield_{cells,tests}.csv.
"""
import ast
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor

SHA = "247473787c33fb22ee48a4177593188f2a2c6ef140756566fe4610fee89ba333"
LEFT = ["Aryl SMILES", "Amine SMILES", "Catalyst SMILES", "Base SMILES", "Solvent SMILES"]
NODE, EDGE = ["element", "aromatic", "charge", "hcount"], ["order"]
MIN_ROWS = 100
OUT = None


def encode(sides):
    from synkit.IO import smiles_to_graph
    from synrfp.encode.core import fingerprint_from_tokens
    from synrfp.graph.reaction import Reaction
    from synrfp.tokenizers.wl import WLTokenizer
    graphs = [smiles_to_graph(s, drop_non_aam=False, use_index_as_atom_map=False) for s in sides]
    assert all(g is not None for g in graphs), sides
    pair = Reaction.from_graph(*graphs)
    tok = WLTokenizer(node_attrs=NODE, edge_attrs=EDGE)
    r, p = (tok.tokens_graph(m, 2) for m in (pair.reactant, pair.product))
    d = fingerprint_from_tokens(r, p, bits=2048, seed=1, mode="delta")
    du = np.concatenate([fingerprint_from_tokens(r, p, bits=1024, seed=1, mode=m) for m in ("delta", "union")])
    return np.packbits(d), np.packbits(du)


def main():
    global OUT
    path, column, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(path, low_memory=False)
    for c in LEFT + ["Product SMILES"]:
        t[c] = t[c].astype(str).str.strip()
    sides = list(zip(t[LEFT].astype(str).agg(".".join, axis=1), t["Product SMILES"].astype(str)))
    with ProcessPoolExecutor(18) as pool:
        packed = list(pool.map(encode, sides, chunksize=100))
    x = {name: np.unpackbits(np.stack([p[k] for p in packed]), axis=1) for k, name in enumerate(("D", "D+U"))}
    y = t[column].to_numpy(float)
    assert np.isfinite(y).all()
    aryl, amine = t["Aryl SMILES"].to_numpy(str), t["Amine SMILES"].to_numpy(str)
    rows = []
    for i in range(10):
        part = np.array([ast.literal_eval(v) for v in t[f"iteration_{i} train_test"]])
        for fold in range(4):
            train, test = part[:, fold] == "train", part[:, fold] == "test"
            unseen = test & ~np.isin(aryl, aryl[train]) & ~np.isin(amine, amine[train])
            if unseen.sum() < MIN_ROWS or len(np.unique(t["labels"].to_numpy(int)[unseen])) < 2:
                continue
            for name, bits in x.items():
                forest = RandomForestRegressor(500, max_features="sqrt", random_state=42, n_jobs=18)
                forest.fit(bits[train], y[train])
                for scope, keep in (("unseen", unseen), ("all_test", test)):
                    error = y[keep] - forest.predict(bits[keep])
                    rows.append({"iteration": i, "fold": fold, "design": name, "scope": scope, "n": int(keep.sum()),
                                 "r2": 1 - np.sum(error ** 2) / np.sum((y[keep] - y[keep].mean()) ** 2),
                                 "rmse": np.sqrt(np.mean(error ** 2))})
            print(i, fold, flush=True)
    cells = pd.DataFrame(rows)
    cells.to_csv(OUT / "unseen_yield_cells.csv", index=False)
    it = cells.groupby(["scope", "iteration", "design"])[["r2", "rmse"]].mean()
    out = []
    for scope in ("unseen", "all_test"):
        for metric, sign in (("r2", 1), ("rmse", -1)):
            w = it.loc[scope][metric].unstack("design")
            d = w["D+U"] - w["D"]
            out.append({"scope": scope, "metric": metric, "iterations": len(d), "D": w["D"].mean(),
                        "D+U": w["D+U"].mean(), "difference": d.mean(), "wins": int((sign * d > 0).sum()),
                        "p_value": wilcoxon(d).pvalue})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "unseen_yield_tests.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
