"""EnzymeMap reaction pairs with identical signed counts and different EC classes (SI S6 figure).

Checks the two illustrative pairs: identical signed WL radius-2 counts, different pooled counts, and
records the source EC numbers. Split names follow the group rule of SynRFP 68e3784c
(Experiments/74_context_dependence/enzymemap_cohort.py) on the candidate set before benchmark-overlap
exclusion.

Usage: python3 code/analysis/same_delta_pairs.py <export of synrfp 37cc5e64> <export of Experiments/74_context_dependence>
       <enzymemap_v2_brenda2023.csv.gz>
Writes data/target_dependence/source_data/same_delta_pairs.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import pandas as pd

sys.path[:0] = [sys.argv[1], sys.argv[2]]
from enzymemap_cohort import assign_groups, canonical_reaction, read_candidates, reverse_key  # noqa: E402
from synrfp.graph.reaction import Reaction  # noqa: E402
from synrfp.tokenizers.wl import WLTokenizer  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "data/target_dependence/source_data/same_delta_pairs.csv"
TOK = WLTokenizer(node_attrs=["element", "aromatic", "charge", "hcount"], edge_attrs=["order"])
PAIRS = {"aryl_acetate": ("CC(=O)Oc1ccc(O)cc1.O>>CC(=O)O.Oc1ccc(O)cc1",
                          "CC(=O)Oc1ccc(C(=N)N)cc1.O>>CC(=O)O.N=C(N)c1ccc(O)cc1"),
         "methyl_pentanoate": ("CCCCC(=O)OC.O>>CCCCC(=O)O.CO", "COC(=O)CCCCN.O>>CO.NCCCCC(=O)O")}


def counts(rsmi):
    x = Reaction.from_rsmi(rsmi, agents="both")
    a, b = TOK.tokens_graph(x.reactant, 2), TOK.tokens_graph(x.product, 2)
    return {k: b[k] - a[k] for k in set(a) | set(b) if b[k] != a[k]}, a + b


def main():
    source = pd.read_csv(sys.argv[3], usecols=["unmapped", "ec_num", "organism", "source", "steps"])
    candidates, _ = read_candidates(sys.argv[3], 16)
    split = {tuple(r["reverse_key"]): r["split"] for r in assign_groups(candidates)}
    rows = []
    for pair, reactions in PAIRS.items():
        (d1, u1), (d2, u2) = map(counts, reactions)
        assert d1 == d2 and d1 and u1 != u2
        for r in reactions:
            record = source[(source.unmapped == r) & (source.source == "direct") & (source.steps == "single")]
            assert record.ec_num.nunique() == 1
            rows.append({"pair": pair, "reaction": r, "ec_number": record.ec_num.iloc[0],
                         "organism": record.organism.iloc[0], "split": split[tuple(reverse_key(canonical_reaction(r)[0]))]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
