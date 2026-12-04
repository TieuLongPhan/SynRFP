"""Distinct complete parity fingerprints at 1,024 and 2,048 bits (counting only, no model fits).

For the six bond-change benchmarks and the channels D, U and D+S (WL radius 2, benchmark node and edge
labels, parity seed 1), count exact count classes, classes whose fingerprint is shared with another
exact class, and distinct fingerprints at both total widths. The narrower sketch is the exclusive-OR
fold of the wider one, so equal numbers of distinct fingerprints mean that no further classes merged.
The exact and colliding class counts are checked against data/chemistry_cases.

Usage: python3 code/analysis/fingerprint_collisions.py <export of synrfp at 37cc5e64>
Writes data/stagewise_ceiling/distinct_fingerprints.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
from synrfp.encode.core import fingerprint_from_tokens  # noqa: E402
from synrfp.graph.reaction import Reaction  # noqa: E402
from synrfp.tokenizers.wl import WLTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ECO = Path(__import__("os").environ.get("SYNECO_DIR", Path.home() / "SynEco"))
RAW = ECO / "SynCat/Data/raw"
MECH = ECO / "SynRFP/Experiments/data/mech31k.csv.gz"
SOURCES = {  # file, reaction column
    "mech_1": (MECH, "unmapped_reactions"),
    "mech_2": (MECH, "unmapped_reactions"),
    "syntemp_r1": (RAW / "Syntemp_cluster.csv.gz", "RSMI"),
    "syntemp_r2": (RAW / "Syntemp_cluster.csv.gz", "RSMI"),
    "uspto50k_b": (RAW / "USPTO_50k_balanced.csv.gz", "reactions"),
    "uspto50k_ub": (RAW / "USPTO_50k_unbalanced.csv.gz", "reactions"),
}
TOK = WLTokenizer(node_attrs=["element", "aromatic", "charge", "hcount"], edge_attrs=["order"])


def sketch(tr, tp, mode, width):
    return np.packbits(fingerprint_from_tokens(tr, tp, sketch="parity", bits=width, mode=mode, seed=1)).tobytes()


def encode(rsmi):
    try:
        rxn = Reaction.from_rsmi(rsmi, agents="both")
        tr, tp = TOK.tokens_graph(rxn.reactant, 2), TOK.tokens_graph(rxn.product, 2)
    except Exception:
        return None
    d = Counter({k: tp.get(k, 0) - tr.get(k, 0) for k in set(tr) | set(tp)})
    d = tuple(sorted((k, v) for k, v in d.items() if v))
    shared = {k: min(tr[k], tp[k]) for k in set(tr) & set(tp)}
    s_keys = Counter({k: 1 for k in shared})
    out = {"D": [d], "U": [tuple(sorted((tr + tp).items()))], "D+S": [(d, tuple(sorted(shared.items())))]}
    for width in (1024, 2048):
        out["D"].append(sketch(tr, tp, "delta", width))
        out["U"].append(sketch(tr, tp, "union", width))
        out["D+S"].append(sketch(tr, tp, "delta", width // 2) + sketch(Counter(), s_keys, "union", width // 2))
    return out


def count(rows, channel):
    exact = [r[channel][0] for r in rows]
    result = []
    for position, width in ((1, 1024), (2, 2048)):
        groups = defaultdict(set)
        for key, row in zip(exact, rows):
            groups[row[channel][position]].add(key)
        result.append({"channel_set": channel, "total_bits": width, "n_exact_classes": len(set(exact)),
                       "n_collision_classes": sum(len(g) for g in groups.values() if len(g) > 1),
                       "n_distinct_fingerprints": len(groups)})
    return result


def main():
    out, cache = [], {}
    with Pool(16) as pool:
        for endpoint, (path, column) in SOURCES.items():
            if (path, column) not in cache:
                rsmi = pd.read_csv(path, usecols=[column])[column].astype(str).tolist()
                cache[path, column] = pool.map(encode, rsmi, chunksize=200)
            encoded = cache[path, column]
            if endpoint == "mech_2":  # the level-2 panel drops the one class with six reactions
                level2 = pd.read_csv(path, usecols=["y2"]).y2
                rare = level2.map(level2.value_counts()) <= 6
                assert rare.sum() == 6
                encoded = [r for r, drop in zip(encoded, rare) if not drop]
            rows = [r for r in encoded if r is not None]
            for channel in ("D", "U", "D+S"):
                out += [{"endpoint": endpoint, "encoded_rows": len(rows), **r} for r in count(rows, channel)]
            print(endpoint, len(rows), flush=True)
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "data/stagewise_ceiling/distinct_fingerprints.csv", index=False)
    ref = pd.read_csv(ROOT / "data/chemistry_cases/fold_collision_summary.csv")
    ref = ref[(ref.tokenizer == "wl_r2") & (ref.seed == 1)]
    m = out.merge(ref, on=["endpoint", "channel_set", "total_bits"], suffixes=("", "_release"))
    assert len(m) == len(out)
    m["same_exact"] = m.n_exact_classes == m.n_exact_channel_classes
    m["same_collisions"] = m.n_collision_classes == m.n_collision_classes_release
    print(m[["endpoint", "channel_set", "total_bits", "encoded_rows", "encoded_rows_release", "n_exact_classes",
             "n_exact_channel_classes", "n_collision_classes", "n_collision_classes_release",
             "n_distinct_fingerprints"]].to_string(index=False))
    print("exact classes reproduce:", m.same_exact.all(), " collision classes reproduce:", m.same_collisions.all())


if __name__ == "__main__":
    main()
