"""Standard, stereo-tagged and stereograph reaction fingerprints used by the stereochemistry checks."""
import random
from pathlib import Path

import networkx as nx
from rdkit import Chem, RDLogger
from synkit.Graph.Stereo.canonical import _rdkit_graph_and_registry
from synkit.Graph.Stereo.configured import expand_configured_stereograph
from synkit.IO import rsmi_to_graph
from synrfp import synrfp
from synrfp.encode.engine import SynRFP
from synrfp.graph.molecule import Molecule
from synrfp.sketchers.parity_fold import ParityFold
from synrfp.tokenizers.wl import WLTokenizer

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
ATOM = ["element", "aromatic", "charge", "hcount"]
rng = random.Random(0)


def stereograph(smiles):
    out, off = nx.Graph(), 0
    for part in smiles.split("."):
        g, registry = _rdkit_graph_and_registry(Chem.MolFromSmiles(part))
        aux = expand_configured_stereograph(g, tuple(registry.values()), atom_color=tuple(ATOM), bond_color=("order",))
        nodes = list(aux.nodes())
        rng.shuffle(nodes)
        idx = {n: off + i for i, n in enumerate(nodes)}
        for n, d in aux.nodes(data=True):
            out.add_node(idx[n], color=str(d["color"]))
        out.add_edges_from((idx[u], idx[v], {"order": 1.0}) for u, v in aux.edges())
        off += len(nodes)
    return Molecule.from_nx_graph(out)


ENGINE = SynRFP(tokenizer=WLTokenizer(node_attrs=["color"], edge_attrs=["order"]), radius=6,
                sketch=ParityFold(bits=1024, seed=1))


def fp_sg(rsmi):
    r, p = rsmi.split(">>")
    return tuple(int(x) for x in ENGINE.fingerprint(stereograph(r), stereograph(p)).to_binary())


def fp_tag(rsmi):
    """Standard input graph with RDKit stereo labels: chiral tag on atoms, double-bond stereo (E/Z) on bonds."""
    graphs = rsmi_to_graph(rsmi, drop_non_aam=False, use_index_as_atom_map=False)
    for g, smi in zip(graphs, rsmi.split(">>")):
        m = Chem.MolFromSmiles(smi)
        for a in m.GetAtoms():
            g.nodes[a.GetIdx() + 1]["stereo"] = str(a.GetChiralTag())
        for u, v in g.edges():
            g.edges[u, v]["stereo"] = "STEREONONE"
        for b in m.GetBonds():                       # RDKit double-bond stereo (E/Z) as an edge label
            u, v = b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1
            if g.has_edge(u, v):
                g.edges[u, v]["stereo"] = str(b.GetStereo())
    eng = SynRFP(tokenizer=WLTokenizer(node_attrs=ATOM + ["stereo"], edge_attrs=["order", "stereo"]), radius=2,
                 sketch=ParityFold(bits=1024, seed=1))
    return tuple(int(x) for x in eng.fingerprint(*(Molecule.from_nx_graph(g) for g in graphs)).to_binary())


def fp_std(rsmi):
    return tuple(synrfp(rsmi, tokenizer="wl", radius=2, sketch="parity", bits=1024, seed=1))


def rewrite(rsmi):
    sides = []
    for side in rsmi.split(">>"):
        mols = [Chem.MolFromSmiles(x) for x in side.split(".")]
        rng.shuffle(mols)
        sides.append(".".join(Chem.MolToSmiles(m, doRandom=True, canonical=False) for m in mols))
    return ">>".join(sides)
