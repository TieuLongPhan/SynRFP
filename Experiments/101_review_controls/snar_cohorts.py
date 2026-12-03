"""Audit the historical mapped SNAr pool and the current SynRXN benchmark."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from synrfp.encode.core import fingerprint_from_tokens
from synrfp.graph.reaction import Reaction
from synrfp.tokenizers.wl import WLTokenizer

RDLogger.DisableLog("rdApp.*")
TOKENIZER = WLTokenizer(node_attrs=["element","aromatic","charge","hcount"],edge_attrs=["order"])


def sha(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def canonical(side):
    mol = Chem.MolFromSmiles(side)
    if mol is None:
        raise ValueError(f"Cannot canonicalize SNAr molecule {side}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def canonical_reaction(reaction):
    parts=reaction.split(">")
    assert len(parts)==3 and not parts[1]
    return canonical(parts[0]),canonical(parts[2])


def counts(frame):
    exact, bits, reactions, incidence = set(), set(), set(), Counter()
    for row in frame.itertuples(index=False):
        left,right=canonical_reaction(row.rxn)
        rxn=Reaction.from_rsmi(f"{left}>>{right}")
        r,p=(TOKENIZER.tokens_graph(g,2) for g in (rxn.reactant,rxn.product))
        edit=tuple(sorted((t,p[t]-r[t]) for t in p.keys()|r.keys() if p[t]!=r[t]))
        exact.add(edit)
        bits.add(fingerprint_from_tokens(r,p,mode="delta",sketch="parity",bits=2048,seed=1).tobytes())
        reactions.add((left,right))
        # Old atom-mapped records can include a leaving-group coproduct.
        # Key retains all reactants, matches main product only, and uses observed energy.
        major=max(right.split("."),key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms(),s))
        incidence[left,major,round(row.ea,6)]+=1
    return dict(rows=len(frame), distinct_canonical_reactions=len(reactions), distinct_exact_wl_r2_delta=len(exact),
                distinct_parity_2048=len(bits)),reactions,incidence


def main(old,new,author,out):
    files=[old/f"aam_{part}.csv" for part in ("train","val","test")]
    historical=pd.concat([pd.read_csv(p) for p in files],ignore_index=True).rename(
        columns={"AAM":"rxn","exp_activation_energy":"ea"})
    native=pd.read_csv(new)
    native["rxn"]=native.left+">>"+native.right
    a=pd.read_csv(author,encoding="cp1252")
    rows,keys,incidence=[],[],[]
    for cohort,frame,size in (("historical_mapped",historical,443),("current_synrxn",native,503)):
        assert len(frame)==size
        stats, react, inc=counts(frame)
        rows.append(dict(cohort=cohort,**stats))
        keys.append(react)
        incidence.append(inc)
    overlap=len(keys[0]&keys[1])
    overlap_main=sum((incidence[0]&incidence[1]).values())
    pd.DataFrame(rows).to_csv(out/"snar_counts.csv",index=False)
    receipt=dict(inputs_sha256={p.name:sha(p) for p in [*files,new,author]},
                 historical_partition_counts=[len(pd.read_csv(p)) for p in files],
                 author_table_rows=len(a),author_model_flag_counts=a.Model_Flag.value_counts().to_dict(),
                 strict_unique_canonical_overlap=overlap,
                 comparison_after_largest_product_and_energy_key=overlap_main)
    (out/"snar_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
