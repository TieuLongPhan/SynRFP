"""Which atoms of the Schneider examples in the main recording figure keep a WL environment in D.

An atom is marked when at least one of its radius 0 to 2 WL environments has no partner on the other side, so
the token it emits survives subtraction. Uses the tokenizer of SynRFP commit 37cc5e64 and checks that the two
esterifications with the acid on both sides have identical signed counts.

  python code/analysis/recording_highlights.py /path/to/SynRFP
Writes data/balance_effect/highlight_atoms.json.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
import io
import json
import subprocess
import tarfile
import tempfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
REVISION = "37cc5e64"
ACID, METHANOL = "OS(=O)(=O)O", "CO"
CASES = {
    "methyl": (["O=C(O)Cc1ccsc1", METHANOL], ["COC(=O)Cc1ccsc1"]),
    "reactant_side": (["O=C(O)Cc1ccc(Br)cc1", METHANOL, ACID], ["COC(=O)Cc1ccc(Br)cc1"]),
    "both_sides": (["O=C(O)Cc1ccc(Br)cc1", METHANOL, ACID], ["COC(=O)Cc1ccc(Br)cc1", ACID]),
}


def main():
    archive = subprocess.check_output(["git", "-C", sys.argv[1], "archive", REVISION, "synrfp"])
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as handle:
            handle.extractall(temp, filter="data")
        sys.path.insert(0, temp)
        from synrfp.graph.reaction import Reaction
        from synrfp.tokenizers.wl import WLTokenizer

        tokenizer = WLTokenizer()

        def provenance(smiles):
            graph = Reaction.from_rsmi(f"{smiles}>>{smiles}")[0]
            return graph, tokenizer.tokens_with_provenance(graph, 2)

        result, signed = {}, {}
        for name, sides in CASES.items():
            parsed = [[provenance(smiles) for smiles in side] for side in sides]
            counts = [Counter() for _ in sides]
            for total, side in zip(counts, parsed):
                for _, tokens in side:
                    total.update({t: len(roots) for t, roots in tokens.items()})
            signed[name] = {t: counts[1][t] - counts[0][t] for t in set(counts[0]) | set(counts[1])
                            if counts[1][t] != counts[0][t]}
            result[name] = []
            for k, (side, molecules) in enumerate(zip(sides, parsed)):
                entries = []
                for smiles, (graph, tokens) in zip(side, molecules):
                    marked = sorted({v for t, roots in tokens.items() if counts[1 - k][t] == 0 for v, _ in roots})
                    elements = [graph.nodes[v]["element"] for v in sorted(graph.nodes)]
                    entries.append({"smiles": smiles, "nodes": sorted(graph.nodes), "elements": elements,
                                    "marked": marked})
                result[name].append(entries)
        if signed["both_sides"] != signed["methyl"]:
            raise ValueError("The acid-on-both-sides esterification does not share D with methyl esterification")
        if signed["reactant_side"] == signed["methyl"]:
            raise ValueError("D should differ while the acid is only among the reactants")
    out = ROOT / "data/balance_effect/highlight_atoms.json"
    out.write_text(json.dumps({"synrfp_revision": REVISION, "cases": result}, indent=1) + "\n")
    print("wrote", out.name)


if __name__ == "__main__":
    main()
