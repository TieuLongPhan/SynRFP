"""Request 101 H exact-count variance replay for SN2 and E2/SN2."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

KEEP_TARGETS = ("sn2","e2sn2")
SHARES = ("within_variance_reduction_fraction_of_dataset",
          "pooled_variance_reduction_fraction_of_dataset")
ARCHIVE = "publication_metadata/clustering_barrier_ceiling_v1"


def constitution(side):
    mol = Chem.MolFromSmiles(side)
    if mol is None:
        raise ValueError(f"Cannot read a released reaction side: {side}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def update_correlations(barrier, rows, out, new_effects):
    results = {}
    for field in SHARES:
        results[field] = barrier.correlate(rows,field)
    path = out/"barrier_no_identity_correlations.json"
    barrier.write(path, {"comparison_uses_refits":new_effects,"results":results})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request78",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--refit-summary",type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.request78))
    import barrier78 as barrier

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    archive = args.request78/ARCHIVE
    source = archive/"barrier_groups.csv"
    correlations = archive/"barrier_AUDIT.json"
    if args.refit_summary:
        base=pd.read_csv(out/"barrier_no_identity_variance.csv")
        refit=pd.read_csv(args.refit_summary).set_index("dataset")
        assert set(refit.index)==set(KEEP_TARGETS)
        for key,r in refit.iterrows():
            base.loc[base.dataset==key,"published_mean_rmse_reduction_pct"]=r.rmse_reduction_pct
        base.rename(columns={"published_mean_rmse_reduction_pct":"comparison_rmse_reduction_pct"}).to_csv(
            out/"barrier_no_identity_variance_refitted.csv",index=False)
        update_correlations(barrier,base.to_dict("records"),out,True)
        return
    baseline = pd.read_csv(source)
    baseline_proof = json.loads(correlations.read_text())
    assert set(baseline.dataset)==set(barrier.TARGETS)
    for field in SHARES:
        archived = baseline_proof["correlations"][field]
        computed = barrier.correlate(baseline.to_dict("records"),field)
        np.testing.assert_allclose([computed["spearman_rho"],computed["exact_permutation_p"]],
                                   [archived["spearman_rho"],archived["exact_permutation_p"]],atol=1e-12,rtol=0)

    barrier.TARGETS = KEEP_TARGETS
    pins=barrier.Pins()
    paper=barrier.paper_table(pins)
    values=barrier.prepare(pins)
    keys={}
    mask={}
    summary=[]
    removed_keys={}
    for key,(source_info,y) in values.items():
        frame,_,_=barrier.STATE["frames"][key]
        raw=np.concatenate([barrier.encode((key,start,min(start+512,len(y))))[3]
                            for start in range(0,len(y),512)])
        lhs=[constitution(s) for s in frame.left]
        rhs=[constitution(s) for s in frame.right]
        same=np.equal(lhs,rhs)
        empty=raw[:,0]==np.void(sha256(b"").digest())
        remove=empty & same
        assert remove.sum()==636,(key,int(remove.sum()))
        removed_keys[key]=Counter((a,float(b)) for a,b,flag in zip(lhs,y,remove,strict=True) if flag)
        mask[key]=~remove
        keys[key]=raw
        summary.append(dict(dataset=key,rows=len(y),removed=int(remove.sum()),kept=int((~remove).sum()),
                            exactly_empty_delta=int(empty.sum()),same_constitution=int(same.sum())))
    assert removed_keys["sn2"]==removed_keys["e2sn2"]
    for r in barrier.stats(keys,values,paper):
        archived=baseline.loc[baseline.dataset==r["dataset"]].iloc[0]
        np.testing.assert_allclose([r[f] for f in SHARES],[archived[f] for f in SHARES],atol=1e-12,rtol=0)
    kept_keys,kept_values={},{}
    for key,(src,y) in values.items():
        frame,packed,ok=barrier.STATE["frames"][key]
        keep=mask[key]
        barrier.STATE["frames"][key]=(frame[keep],packed,ok[keep])
        kept_values[key]=(src,y[keep])
        kept_keys[key]=keys[key][keep]
    replay=pd.DataFrame(barrier.stats(kept_keys,kept_values,paper))
    complete=pd.concat([baseline[~baseline.dataset.isin(KEEP_TARGETS)],replay]).sort_values("dataset")
    complete.to_csv(out/"barrier_no_identity_variance.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"barrier_no_identity_cohorts.csv",index=False)
    np.savez(out/"identity_selectors.npz",**mask)
    update_correlations(barrier,complete.to_dict("records"),out,False)
    barrier.write(out/"barrier_no_identity_count_receipt.json",
                  dict(input_sha256=pins.hashes,
                       request78_summary_sha256=barrier.digest(archive/"barrier_groups.csv"),
                       request78_audit_sha256=barrier.digest(correlations),
                       selector_sha256=barrier.digest(out/"identity_selectors.npz"),
                       identical_removed_multiset_across_endpoints=True))


if __name__=="__main__":
    main()
