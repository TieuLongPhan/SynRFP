"""Token features for the attribution ablation (BH classic, Suzuki-Miyaura).

Each reaction is tokenized once per placement of condition components:
  R  conditions on the reactant side only (the factorial's convention)
  A  conditions on both sides (agents; they cancel in the signed delta)
  S  substrates only (conditions absent from the graph)
"""
from __future__ import annotations
import sys, pickle
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdChemReactions
RDLogger.DisableLog("rdApp.*")

import os
REPO = Path(os.environ.get("SYNRFP_DIR", Path(__file__).resolve().parents[4]))
sys.path[:0] = [str(REPO), str(REPO / "Experiments")]
from synrfp.graph.reaction import Reaction
from synrfp_exp.features import _tokenizer
from synrfp.encode.core import fingerprint_from_tokens

SR = Path(os.environ.get("SYNRXN_CLASSIC_YIELD", Path(os.environ.get("SYNECO_DIR", Path.home() / "SynEco")) / "SynRXN/Data/tables/studies/classic_yield"))
NODE, EDGE = ["element", "aromatic", "charge", "hcount"], ["order"]
ELEC = [Chem.MolFromSmarts(s) for s in ("[#6][Br,Cl,I]", "c-O-S(=O)(=O)C(F)(F)F")]
NUC = Chem.MolFromSmarts("[#6]-[B,B-]")
RXN = rdChemReactions.ReactionFromSmarts("[c:1][Cl,Br,I]>>[c:1]Nc1ccc(C)cc1")
ANILINE = "Cc1ccc(N)cc1"


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m else smi


def bh_rows():
    d = pd.read_csv(SR / "bh_classic.csv.gz")
    out = []
    for r in d.itertuples():
        ar = Chem.MolFromSmiles(r.aryl_halide_smiles)
        prods = {Chem.MolToSmiles(p[0]) for p in RXN.RunReactants((ar,))}
        if len(prods) != 1:
            continue
        cond = [r.ligand_smiles, r.additive_smiles, r.base_smiles]
        out.append(dict(id=r.sample_id, y=r.yield_pct, subs=[r.aryl_halide_smiles, ANILINE],
                        cond=cond, prod=[prods.pop()], group=r.aryl_halide_smiles))
    return out


def suzuki_rows():
    d = pd.read_csv(SR / "suzuki_native_reference.csv.gz")
    out, bad = [], 0
    for r in d.itertuples():
        left, right = r.author_reaction_smiles.split(">>")
        comps = left.replace("~", ".").split(".")
        subs, cond = [], []
        for c in comps:
            m = Chem.MolFromSmiles(c)
            if m is None:
                cond.append(c); continue
            if any(m.HasSubstructMatch(p) for p in ELEC) or (m.HasSubstructMatch(NUC) and "Pd" not in c):
                subs.append(c)
            else:
                cond.append(c)
        if len(subs) != 2:
            bad += 1; continue
        out.append(dict(id=r.sample_id, y=r.local_yield_pct, subs=subs, cond=cond,
                        prod=[right], group=tuple(sorted(subs))))
    print("suzuki rows kept", len(out), "dropped", bad)
    return out


def tokens(rec, place, tok, radius):
    subs, cond, prod = rec["subs"], rec["cond"], rec["prod"]
    if place == "R":
        rs, ps = subs + cond, prod
    elif place == "A":
        rs, ps = subs + cond, prod + cond
    elif place == "S":
        rs, ps = subs, prod
    rxn = Reaction.from_rsmi(".".join(rs) + ">>" + ".".join(ps), agents="both")
    return tok.tokens_graph(rxn.reactant, radius), tok.tokens_graph(rxn.product, radius)


def fp(tr, tp, arm):
    """arm: d1024, d2048, d_u (1024+1024 pooled), d_rehash (1024 seed1 + 1024 seed2)."""
    k = dict(sketch="parity", bbit=2)
    d1 = fingerprint_from_tokens(tr, tp, bits=1024, seed=1, mode="delta", **k)
    if arm == "d1024": return d1
    if arm == "d2048": return fingerprint_from_tokens(tr, tp, bits=2048, seed=1, mode="delta", **k)
    if arm == "d_pooled": return np.concatenate([d1, fingerprint_from_tokens(tr, tp, bits=1024, seed=1, mode="union", **k)])
    if arm == "d_rehash": return np.concatenate([d1, fingerprint_from_tokens(tr, tp, bits=1024, seed=2, mode="delta", **k)])
    raise ValueError(arm)


ARMS = ["d1024", "d2048", "d_pooled", "d_rehash"]
PLACES = ["R", "A", "S"]

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    tok = _tokenizer("wl", NODE, EDGE)
    for name, rows in (("bh", bh_rows()), ("suzuki", suzuki_rows())):
        X = {(p, a): [] for p in PLACES for a in ARMS}
        for rec in rows:
            for p in PLACES:
                tr, tp = tokens(rec, p, tok, 2)
                for a in ARMS:
                    X[(p, a)].append(fp(tr, tp, a))
        conds = sorted({canon(c) for r in rows for c in r["cond"]})
        idx = {c: i for i, c in enumerate(conds)}
        H = np.zeros((len(rows), len(conds)), np.uint8)
        for i, r in enumerate(rows):
            for c in r["cond"]: H[i, idx[canon(c)]] = 1
        np.savez_compressed(out / f"{name}.npz", y=np.array([r["y"] for r in rows]),
            group=np.array([str(r["group"]) for r in rows]), H=H,
            **{f"{p}_{a}": np.array(v, np.uint8) for (p, a), v in X.items()})
        print(name, len(rows), "cond onehot dim", H.shape[1])
