"""Replay saved EnzymeMap disagreements and break them down by scaffold group."""
from importlib.metadata import version
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd

from common108 import OUTPUT, WORKSPACE, check, git_file, read, receipt, require, sha

ENZYME=WORKSPACE/"SynRFP-enzymemap-precheck"
ENZYME_REV="68e3784ccf2db4e4bea786bf0932402a14e002a2"
AUDIT=WORKSPACE/"SynRFP-case-audit"
AUDIT_REV="8997cbf47479985f513d7657a6bc3cd4094e0097"
ENE=Path("Experiments/74_context_dependence")
RUN=ENZYME/"Experiments/work/74_context_dependence"
MODEL=RUN/"enzymemap-replication-v1"
AUD=Path("Experiments/77_case_audit")


def main():
    start=monotonic()
    release=git_file(AUDIT,AUDIT_REV,AUD/"publication_metadata/case_audit_v1/COMPLETE.json")
    audited=check(release.parent/"AUDIT.json",read(release)["files_sha256"]["AUDIT.json"])
    archive=read(audited)
    for name in ("audit_io.py","external_audit.py"):
        check(git_file(AUDIT,AUDIT_REV,AUD/name),archive["code_sha256"][name])
    er=git_file(ENZYME,ENZYME_REV,ENE/"publication_metadata/enzymemap_v1/RELEASE.json")
    pins={str(p):sha(p) for p in (release,audited,er,Path(__file__))}
    for name in ("status.json","plan.json","fit_receipts.json"):
        p=check(MODEL/name,read(er)["files_sha256"][name])
        pins[str(p)]=sha(p)
    sys.path.insert(0,str(AUDIT/AUD))
    from audit_io import Archive
    from external_audit import ARMS, SEEDS, EC_SUBCLASS, eligibility, enzymes

    access=Archive()
    ids, labels, paired, prediction=enzymes(access)
    for path,digest in access.pins.items():
        if path in archive["input_sha256"]:
            require(archive["input_sha256"][path]==digest,f"Changed Request 77 input {path}")
    pins.update(access.pins)
    masks=eligibility(paired)
    isomerase=labels["ec_main"]=="5"
    carb=np.array([v=="5.1.3" or v.startswith("5.1.3.") for v in labels["ec_full"]])
    target=masks["loss"]&carb
    require(len(ids)==9631 and int(masks["gain"].sum())==546 and int(masks["loss"].sum())==236
            and int((masks["gain"]&(labels["ec_main"]=="2")).sum())==436
            and int((masks["loss"]&isomerase).sum())==98 and int(target.sum())==79,"Disagreement replay differs")

    cohort_path=RUN/"enzymemap-precheck-v1/cohort.csv.gz"
    cohort=pd.read_csv(check(cohort_path,pins[str(cohort_path)]),dtype=str).set_index("row_id",verify_integrity=True)
    test=cohort.loc[ids]
    require(test.split.eq("test").all(),"Foreign test assignment")
    group=test.group_id
    largest=group.value_counts()
    require(len(largest)==420 and int(largest.iloc[0])==8060,"Unexpected test group")
    subgroup=np.where(group.eq(largest.index[0]),"inside","outside")
    grouped=pd.DataFrame(dict(row_id=ids,group_id=group.to_numpy(),location=subgroup,
        ec_main=labels["ec_main"],true_subclass=labels["ec_subclass"],true_ec_full=labels["ec_full"],
        disagreement=np.select([masks["gain"],masks["loss"]],["DU_only","D_only"],default="other")))
    for arm in ARMS:
        short="D" if arm=="d2048" else "DU"
        for i,seed in enumerate(SEEDS):
            grouped[f"{short}_prediction_seed_{seed}"]=prediction["ec",arm][i]
    fit_plan=read(MODEL/"plan.json")
    saved_features=check(MODEL/"features.npz",read(MODEL/"features.json")["archive_sha256"])
    pins[str(saved_features)]=sha(saved_features)
    pins[str(MODEL/"features.json")]=sha(MODEL/"features.json")
    with np.load(saved_features,allow_pickle=False) as data:
        features=data["d2048"]
        feature_ids=data["row_ids"]
    train_n=fit_plan["partition_admitted"]["train"]
    val_n=fit_plan["partition_admitted"]["validation"]
    np.testing.assert_array_equal(feature_ids[train_n+val_n:],ids)
    require(cohort.loc[feature_ids[:train_n]].split.eq("train").all(),"Feature training rows changed")
    zero=~np.any(features,axis=1)

    sys.path.insert(0,str(ENZYME/ENE))
    for name in ("prepare_qp_features.py","paired_analysis.py"):
        path=git_file(ENZYME,ENZYME_REV,ENE/name)
        pins[str(path)]=sha(path)
    from prepare_qp_features import encode
    from audit_inputs import PINS
    zero_counts=np.zeros(len(ids),dtype=bool)
    for i in np.flatnonzero(target):
        index,row_id,packed,exact,_,error=encode((i,ids[i],test.reaction_smiles.iloc[i]))
        require(index==i and row_id==ids[i] and not error,"Replay failed on EC 5.1.3 witness")
        np.testing.assert_array_equal(packed["d2048"],features[train_n+val_n+i])
        zero_counts[i]=exact==b"[]"
    grouped["empty_signed_counts_ec513_loss"]=pd.array([bool(f) if m else None for f,m in zip(zero_counts,target)],dtype="boolean")
    grouped["zero_D_fingerprint"]=zero[train_n+val_n:]
    cases=grouped.loc[grouped.disagreement.ne("other")].copy()

    source=ENZYME/ENE/"inputs/enzymemap_v2_brenda2023.csv.gz"
    source=check(source,fit_plan["source_sha256"])
    raw=pd.read_csv(source,usecols=["ec_num"],dtype=str)
    indexes=cohort.loc[feature_ids[:train_n]].representative_source_index.astype(int)
    train_class=[EC_SUBCLASS.fullmatch(value.strip())[1] for value in raw.ec_num.iloc[indexes]]
    train=pd.DataFrame(dict(subclass=train_class,zero_D=zero[:train_n]))
    counts=train.groupby("subclass").zero_D.agg(n_training="size",n_zero_D="sum").reset_index()
    counts["share_of_zero_D"]=counts.n_zero_D/max(1,int(zero[:train_n].sum()))
    summary=[]
    for area,frame in (("all",cases),("inside",cases.loc[cases.location.eq("inside")]),
                        ("outside",cases.loc[cases.location.eq("outside")])):
        for arm in ("DU_only","D_only"):
            f=frame.loc[frame.disagreement.eq(arm)]
            dist=pd.crosstab(f.group_id,f.ec_main).reindex(columns=sorted(set(grouped.ec_main)),fill_value=0)
            equal=dist.div(dist.sum(axis=1),axis=0).mean()
            for label,count in dist.sum().items():
                summary.append(dict(location=area,disagreement=arm,ec_main=label,n=int(count),
                                    disagreement_total=len(f),groups=len(dist),
                                    raw_share=count/len(f) if len(f) else np.nan,group_weighted_share=equal[label]))
    out=OUTPUT/"C"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(summary).to_csv(out/"ec_main_by_scaffold.csv",index=False)
    counts.to_csv(out/"zero_D_training_class_counts.csv",index=False)
    cases.to_csv(out/"disagreement_predictions.csv",index=False)
    cases.loc[cases.row_id.isin(ids[target])].to_csv(out/"ec513_D_only.csv",index=False)
    note=["# Request 108C EnzymeMap disagreements","",
        "The saved predictions reproduce 546 D+U-only and 236 D-only reactions under the original three-seed rule. "
        "The largest group holds 8,060 of 9,631 test reactions. Group-weighted class shares average each contributing "
        "group’s within-group proportions equally for each disagreement direction and location.","",
        "| Location | D+U-only reactions | D-only reactions | Groups contributing either type |",
        "|---|---:|---:|---:|"]
    for area,f in cases.groupby("location"):
        note.append(f"| {area} | {f.disagreement.eq('DU_only').sum()} | {f.disagreement.eq('D_only').sum()} | {f.group_id.nunique()} |")
    note+=["",f"Of the 79 D-only EC 5.1.3 reactions, {int(zero_counts.sum())} have empty exact signed counts "
        f"and {int((target&zero[train_n+val_n:]).sum())} have an all-zero D sketch. The training split contains "
        f"{int(zero[:train_n].sum())} all-zero D sketches. The export contains identifiers and subclass predictions "
        "for the 782 disagreements."]
    (out/"note.md").write_text("\n".join(note)+"\n")
    receipt("C",("ec_main_by_scaffold.csv","zero_D_training_class_counts.csv","disagreement_predictions.csv",
                 "ec513_D_only.csv","note.md"),inputs_sha256=pins,enzyme_release=ENZYME_REV,case_audit=AUDIT_REV,
            packages={x:version(x) for x in ("numpy","pandas","scipy","rdkit","synkit")},
            scaffold_groups=len(largest),largest_group=largest.index[0],test_rows=len(ids),
            fits=0,runtime_seconds=monotonic()-start)


if __name__=="__main__":
    main()
