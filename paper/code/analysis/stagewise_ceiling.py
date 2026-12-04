"""Majority-label ceiling at each stage from counts to bits (WL radius 2, benchmark node and edge labels).

Stages for the signed delta D: exact counts, sign-only keys (what the unit-weight sketches see),
parity bits at 2,048 and 1,024. For D+U: exact (D, U) counts, sign-only D with the key set of U, and
the benchmark D+U layout of two 1,024-bit parity blocks. The ceiling is the in-sample accuracy of
predicting the majority label of each group of identical inputs, as in SI S3.4. Reactions that the
SynRFP parser refuses are excluded, as in the release.

Usage: python3 code/analysis/stagewise_ceiling.py <endpoint> [<endpoint> ...]
Writes data/stagewise_ceiling/<endpoint>.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

SYNRFP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SYNRFP))
from synrfp.encode.core import fingerprint_from_tokens  # noqa: E402
from synrfp.graph.reaction import Reaction  # noqa: E402
from synrfp.tokenizers.wl import WLTokenizer  # noqa: E402

RAW = Path(__import__("os").environ.get("SYNECO_DIR", Path.home() / "SynEco")) / "SynCat/Data/raw"
OUT = Path(__file__).resolve().parents[2] / "data/stagewise_ceiling"
ENDPOINTS = {  # file, reaction column, label column
    "schneider_b": ("schneider50k_balanced", "reactions", "y"),
    "schneider_ub": ("schneider50k_unbalanced", "rxn", "y"),
    "uspto50k_b": ("USPTO_50k_balanced", "reactions", "new_class"),
    "uspto50k_ub": ("USPTO_50k_unbalanced", "reactions", "new_class"),
    "syntemp_r0": ("Syntemp_cluster", "RSMI", "New_R0"),
    "syntemp_r1": ("Syntemp_cluster", "RSMI", "New_R1"),
    "syntemp_r2": ("Syntemp_cluster", "RSMI", "New_R2"),
    "tpl_b": ("USPTO_TPL_balanced", "rxn", "rxn_class"),
    "tpl_ub": ("USPTO_TPL_unbalanced", "rxn", "rxn_class"),
}
TOK = WLTokenizer(node_attrs=["element", "aromatic", "charge", "hcount"], edge_attrs=["order"])


def ceiling(keys, labels):
    groups = defaultdict(Counter)
    for k, y in zip(keys, labels):
        groups[k][y] += 1
    return sum(max(c.values()) for c in groups.values()) / len(labels), len(groups)


def bits(tr, tp, mode, width):
    return np.packbits(fingerprint_from_tokens(tr, tp, sketch="parity", bits=width, mode=mode, seed=1)).tobytes()


def run(endpoint):
    fname, rcol, ycol = ENDPOINTS[endpoint]
    df = pd.read_csv(RAW / f"{fname}.csv.gz", usecols=[rcol, ycol])
    stages = defaultdict(list)
    labels, refused, multi_rows, multi_keys, all_keys = [], 0, 0, 0, 0
    for rsmi, y in zip(df[rcol].astype(str), df[ycol]):
        try:
            rxn = Reaction.from_rsmi(rsmi, agents="both")
            tr, tp = TOK.tokens_graph(rxn.reactant, 2), TOK.tokens_graph(rxn.product, 2)
        except Exception:
            refused += 1
            continue
        d = {k: tp.get(k, 0) - tr.get(k, 0) for k in set(tr) | set(tp)}
        d = {k: v for k, v in d.items() if v}
        u = tr + tp
        nz = [abs(v) for v in d.values()]
        multi_rows += any(v > 1 for v in nz)
        multi_keys += sum(v > 1 for v in nz)
        all_keys += len(nz)
        d_exact = tuple(sorted(d.items()))
        d_sign = tuple(sorted((k, v > 0) for k, v in d.items()))
        u_exact, u_keys = tuple(sorted(u.items())), tuple(sorted(u))
        stages["D exact counts"].append(d_exact)
        stages["D sign-only keys"].append(d_sign)
        stages["D 2,048 bits"].append(bits(tr, tp, "delta", 2048))
        stages["D 1,024 bits"].append(bits(tr, tp, "delta", 1024))
        stages["D+U exact counts"].append((d_exact, u_exact))
        stages["D+U sign-only keys"].append((d_sign, u_keys))
        stages["D+U 1,024 + 1,024 bits"].append(bits(tr, tp, "delta", 1024) + bits(tr, tp, "union", 1024))
        labels.append(y)
    rows = []
    for stage, keys in stages.items():
        acc, n_groups = ceiling(keys, labels)
        rows.append({"endpoint": endpoint, "stage": stage, "ceiling": acc, "n_groups": n_groups,
                     "n_reactions": len(labels), "refused": refused})
    out = pd.DataFrame(rows)
    out["rows_with_multi_count_change"] = multi_rows / len(labels)
    out["delta_keys_with_multi_count_change"] = multi_keys / max(all_keys, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"{endpoint}.csv", index=False)
    print(out[["endpoint", "stage", "ceiling", "n_groups"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    for e in sys.argv[1:]:
        run(e)
