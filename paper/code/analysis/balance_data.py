"""Source data for the SI figure on recorded reagents (data/balance_effect/).

Copies the score, count and per-class recall tables of SynRFP Experiments/96_balance_effect and recounts,
from the row-aligned inputs, which classes share exact signed counts once the recorded reagents are also
written on the product side.

The returned class_recall.csv numbers the Schneider classes by the string order of the original labels
("0", "1", "10", ...) but attaches names in numeric order. The names are reassigned here, and the recoding
is checked against every example row that the request returned.

Usage: python3 code/analysis/balance_data.py --synrfp <SynRFP checkout>
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
import argparse
import io
import json
import subprocess
from collections import Counter
from multiprocessing import Pool

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data/balance_effect"
RESULT = "2da87407"
INPUTS = "5711eb54"                                       # request commit, tagged archive/request/96-balance-effect
FOLDER = "Experiments/96_balance_effect"
ORDER = sorted(map(str, range(50)))                      # recoded label -> original Schneider label


def show(repo, ref, name):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{FOLDER}/{name}"])


def signed_counts(rsmi):
    sys.path.insert(0, str(HERE.parent / "studies/attribution"))
    from features import EDGE, NODE, Reaction, _tokenizer
    tok = _tokenizer("wl", NODE, EDGE)
    r = Reaction.from_rsmi(rsmi)
    a, b = tok.tokens_graph(r.reactant, 2), tok.tokens_graph(r.product, 2)
    return frozenset((k, b.get(k, 0) - a.get(k, 0)) for k in set(a) | set(b) if b.get(k, 0) != a.get(k, 0))


def main(repo):
    OUT.mkdir(parents=True, exist_ok=True)
    result = subprocess.check_output(["git", "-C", str(repo), "rev-parse", RESULT]).decode().strip()
    for name in ("summary.csv", "counts.csv"):
        (OUT / name).write_bytes(show(repo, result, name))
    table = pd.read_parquet(io.BytesIO(show(repo, INPUTS, "inputs/schneider.parquet")))
    names = pd.read_csv(ROOT / "data/class_names/schneider_class_names.csv").set_index("index")

    examples = pd.read_csv(io.BytesIO(show(repo, result, "examples.csv")))
    examples = examples[examples.dataset.eq("schneider")]
    position = lambda row_id: int(row_id.split("_")[1]) - 1
    checked = 0
    for _, r in examples.iterrows():
        assert table.rxn_ub.iloc[position(r.row_id)] == r.rxn_ub
        for rid, label in ((r.row_id, r.truth), (r.witness_row_id, r.witness_label)):
            if pd.notna(rid):
                assert int(ORDER[int(label)]) == table.y.iloc[position(rid)], rid
                checked += 1

    recall = pd.read_csv(io.BytesIO(show(repo, result, "class_recall.csv")))
    recall = recall[recall.dataset.eq("schneider")].copy()
    recall["label"] = [int(ORDER[k]) for k in recall.label]
    recall["class_code"] = names.loc[recall.label, "code"].to_numpy()
    recall["class_name"] = names.loc[recall.label, "name"].to_numpy()
    recall.sort_values(["arm", "mode", "learner", "label"]).to_csv(OUT / "class_recall.csv", index=False)

    with Pool(8) as pool:
        keys = pool.map(signed_counts, list(table.rxn_ub_copy), chunksize=200)
    groups = {}
    for key, label in zip(keys, table.y):
        groups.setdefault(key, Counter())[int(label)] += 1
    pairs, mixed = Counter(), 0
    for counts in groups.values():
        if len(counts) > 1:
            pairs[tuple(sorted(counts))] += sum(counts.values())
            mixed += sum(counts.values())
    released = pd.read_csv(OUT / "counts.csv").query("dataset == 'schneider' and arm == 'ub_copy'")
    assert abs(mixed / len(table) - released.mixed_delta_share.iloc[0]) < 1e-9, mixed
    pd.DataFrame([{"classes": " / ".join(names.loc[list(k), "name"]), "rows": v}
                  for k, v in pairs.most_common()]).to_csv(OUT / "mixed_class_groups.csv", index=False)

    # example pair: identical signed counts after copying, different classes
    a, b = position("sch_1055"), position("sch_13406")
    assert keys[a] == keys[b] and table.y.iloc[a] != table.y.iloc[b]
    assert signed_counts(table.rxn_ub.iloc[a]) != signed_counts(table.rxn_ub.iloc[b])
    pd.DataFrame([{"row_id": f"sch_{i + 1}", "class_name": names.loc[table.y.iloc[i], "name"],
                   "rxn_ub": table.rxn_ub.iloc[i]} for i in (a, b)]).to_csv(OUT / "example_pair.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps(
        {"synrfp_result_commit": result, "labels_checked_against_examples": checked,
         "class_names": "reassigned by string-order recoding", "mixed_rows_ub_copy": mixed}, indent=2) + "\n")
    print(pairs.most_common(5), mixed, "labels checked", checked)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synrfp", type=Path, required=True)
    main(ap.parse_args().synrfp)
