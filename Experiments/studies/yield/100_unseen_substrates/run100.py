"""Request 100: does pooled context help on substrates absent from training?

Random forest success classifiers (500 trees, square-root feature sampling, balanced class weights, seed 42)
on the released success labels (yield above 10%) of the expanded Buchwald-Hartwig collection, for the signed
delta D and the default D+U (WL radius 2, parity, 2,048 bits). Each of the 40 released cluster holdouts is
fitted on its released training rows. Following Neves et al., scores are computed on test reactions whose
aryl halide and amine both do not occur in training.

Rule fixed before fitting: score a holdout only if at least 100 such reactions remain with both outcomes,
average the eligible holdouts within each of the ten iterations, and compare D+U with D over iterations with
a Wilcoxon signed-rank test. Primary metric ROC AUC. Balanced accuracy, F1 and average precision are
secondary.

Run with PYTHONPATH pointing to a clean export of SynRFP commit 89f3fb0b:
  python run100.py BH_HTE_Curated_Dataset_v20260219.csv --jobs 40
"""
import argparse
import ast
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

OUT = Path(__file__).resolve().parent / "publication_metadata/unseen_substrate_v1"
SHA = "247473787c33fb22ee48a4177593188f2a2c6ef140756566fe4610fee89ba333"
LEFT = ["Aryl SMILES", "Amine SMILES", "Catalyst SMILES", "Base SMILES", "Solvent SMILES"]
NODE, EDGE = ["element", "aromatic", "charge", "hcount"], ["order"]
MIN_ROWS = 100
METRICS = ("roc_auc", "balanced_accuracy", "f1", "average_precision")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = args.table
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    t = pd.read_csv(path, low_memory=False)
    for column in LEFT + ["Product SMILES"]:
        t[column] = t[column].astype(str).str.strip()
    sides = list(zip(t[LEFT].astype(str).agg(".".join, axis=1), t["Product SMILES"].astype(str)))

    # The component adapter must match the public encoder where the reaction string can be split safely.
    from synrfp import synrfp
    plain = [i for i, (a, b) in enumerate(sides) if ">" not in a][:200]
    for i in plain:
        want = synrfp(f"{sides[i][0]}>>{sides[i][1]}", tokenizer="wl", radius=2, sketch="parity", bits=2048,
                      seed=1, mode="delta", node_attrs=NODE, edge_attrs=EDGE)
        np.testing.assert_array_equal(np.unpackbits(encode(sides[i])[0]), np.asarray(want, np.uint8))

    with ProcessPoolExecutor(args.jobs) as pool:
        packed = list(pool.map(encode, sides, chunksize=100))
    x = {name: np.unpackbits(np.stack([p[k] for p in packed]), axis=1) for k, name in enumerate(("D", "D+U"))}
    print("encoded", len(sides), flush=True)

    label = t["labels"].to_numpy(int)
    aryl, amine = t["Aryl SMILES"].to_numpy(str), t["Amine SMILES"].to_numpy(str)
    rows = []
    for i in range(10):
        part = np.array([ast.literal_eval(v) for v in t[f"iteration_{i} train_test"]])
        for fold in range(4):
            train, test = part[:, fold] == "train", part[:, fold] == "test"
            unseen = test & ~np.isin(aryl, aryl[train]) & ~np.isin(amine, amine[train])
            if unseen.sum() < MIN_ROWS or len(np.unique(label[unseen])) < 2:
                continue
            for name, bits in x.items():
                forest = RandomForestClassifier(500, max_features="sqrt", class_weight="balanced",
                                                random_state=42, n_jobs=args.jobs).fit(bits[train], label[train])
                for scope, keep in (("unseen", unseen), ("all_test", test)):
                    prob = forest.predict_proba(bits[keep])[:, 1]
                    y, hat = label[keep], prob >= 0.5
                    rows.append({"iteration": i, "fold": fold, "design": name, "scope": scope, "n": int(keep.sum()),
                                 "positive_share": y.mean(), "roc_auc": roc_auc_score(y, prob),
                                 "balanced_accuracy": balanced_accuracy_score(y, hat), "f1": f1_score(y, hat),
                                 "average_precision": average_precision_score(y, prob)})
            print(i, fold, int(unseen.sum()), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "cells.csv", index=False)

    cells = pd.DataFrame(rows)
    it = cells.groupby(["scope", "iteration", "design"])[list(METRICS)].mean()
    out = []
    for scope in ("unseen", "all_test"):
        for metric in METRICS:
            w = it.loc[scope][metric].unstack("design")
            d = w["D+U"] - w["D"]
            out.append({"scope": scope, "metric": metric, "iterations": len(d), "D": w["D"].mean(),
                        "D+U": w["D+U"].mean(), "difference": d.mean(), "wins": int((d > 0).sum()),
                        "p_value": wilcoxon(d).pvalue, "primary": scope == "unseen" and metric == "roc_auc"})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "tests.csv", index=False)
    print(out.round(4).to_string(index=False))
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (Path(__file__).resolve(), OUT / "cells.csv", OUT / "tests.csv")}
    (OUT / "COMPLETE.json").write_text(json.dumps(
        {"input_sha256": SHA, "sha256": digest, "python": sys.version.split()[0],
         "versions": {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "rdkit", "synkit", "scipy")}},
        indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
