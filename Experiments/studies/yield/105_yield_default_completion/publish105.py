"""Verify and publish the scalar Request 105 results as each part closes."""

from argparse import ArgumentParser
import fcntl
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import time

import pandas as pd

from inputs105 import CHECKOUTS, HERE, REPO, REQUEST, blob_path, check, pinned, read, require, sha, write
from distance105 import aggregate
from ranking105 import report_ranking


BRANCH="exp/105-yield-default-completion"
METADATA=HERE/"publication_metadata"
RF_FILES=("rf_cells.csv","rf_replay.csv")
BC_FILES=("mlp_replay.csv","distance_bins.csv","condition_ranking.csv","classifier_ranking.csv",
          "classifier_metrics.csv","ranking_by_iteration.csv")


def copy_part(source,out,expected):
    receipt=read(source/"COMPLETE.json")
    require(receipt["status"]=="complete" and set(receipt["files"])==set(expected), "Incomplete lane")
    for name in expected:
        shutil.copyfile(check(source/name,receipt["files"][name]),out/name)
    proof = dict(receipt, completed_receipt_sha256=sha(source/"COMPLETE.json"))
    if (source/"INPUTS.json").is_file():
        require(sha(source/"INPUTS.json")==receipt["input_sha256"], "Changed model plan")
        proof["inputs"]=read(source/"INPUTS.json")
    return proof


def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args],text=True).strip()


def build_bc(runtime,out):
    plan,_,_,matrices,_,rows,prov,_,_=pinned()
    proof=copy_part(runtime/"models",out,("mlp_replay.csv",))
    metrics=pd.read_csv(out/"mlp_replay.csv")
    require(len(metrics)==45 and not metrics.duplicated(["dataset","split"]).any(), "Changed MLP replay set")
    distance=read(runtime/"distance/COMPLETE.json")
    require(distance["status"]=="complete" and distance["provenance"]==prov and len(distance["own_space"])==45,
            "Changed distance preparation")
    for name,h in distance["own_space"].items():
        check(runtime/"distance"/name,h)
    data,strata=aggregate(runtime,plan,matrices,rows)
    ranking_proof=runtime/"RANKING_COMPLETE.json"
    if ranking_proof.is_file():
        rank=read(ranking_proof)
        for file,h in rank["output_sha256"].items():
            check(out/file,h)
    else:
        output,rank=report_ranking(runtime,plan,rows)
        for file,frame in output.items():
            frame.to_csv(out/file,index=False)
        rank["output_sha256"]={file:sha(out/file) for file in output}
        write(ranking_proof,rank)
    data.to_csv(out/"distance_bins.csv",index=False)
    return dict(models=proof,distance_receipt_sha256=sha(runtime/"distance/COMPLETE.json"),
                common_bins_equal=strata["common_edges_and_counts_equal"],ranking=rank,
                own_distance_seconds=distance["runtime_seconds"])


def note(out,scopes):
    lines=["# Request 105 yield analyses","",
           "D+U uses WL radius two and parity, seed one, with separate 1,024-bit D and U blocks. "
           "All held-out selectors and packed feature bytes bind to Request 98.",
           ""]
    if "A" in scopes:
        rf=pd.read_csv(out/"rf_cells.csv")
        du=rf.loc[rf.representation.eq("DU")].set_index(["panel","split"])
        replay=pd.read_csv(out/"rf_replay.csv")
        extra=replay.trigger_refit.any()
        if extra:
            ref=rf.loc[rf.representation.eq("synrfp_default")&rf.result_origin.eq("request105")]
        else:
            ref=pd.read_csv(blob_path(93,"publication_metadata/yield_learner_v1/cells.csv"))
            ref=ref.loc[ref.representation.eq("synrfp_default")&ref.learner.eq("rf_regressor")]
        paired=du.r2-ref.set_index(["panel","split"]).r2.reindex(du.index)
        require(len(du)==69 and paired.notna().all() and len(replay)==5,"RF summary is incomplete")
        lines+=["## Random forest","",f"The largest first-split absolute replay difference was "
                f"{replay.delta_r2.abs().max():.6f} R² against the 0.003 tolerance. "
                + ("The release includes the seven-arm rerun and the original results." if extra else
                   "The matched comparisons use the Request 93 D scores."),"",
                "| Panel | D+U mean R² | D+U − D |","|---|---:|---:|"]
        for name,data in du.groupby(level=0,sort=True):
            lines.append(f"| {name} | {data.r2.mean():.4f} | {paired.loc[name].mean():+.4f} |")
        lines.append("")
    if "B" in scopes:
        tab=pd.read_csv(out/"distance_bins.csv")
        replay=pd.read_csv(out/"mlp_replay.csv")
        original=pd.read_csv(blob_path(92,"publication_metadata/ood_analysis_v1/distance_bins.csv"))
        old=original.loc[original.space.eq("common")&original.method.eq("synrfp_default")]
        aligned=tab.loc[tab.space.eq("common")].merge(old,on=["dataset","bin"],suffixes=("_du","_d"),validate="one_to_one")
        lines+=["## Distance strata","",
                f"All 45 D+U predictions were regenerated with the Request 98 learner, settings, and seed. "
                f"The CPU refits are compared to the published CUDA runs. The mean R² difference is "
                f"{replay.delta_r2.mean():+.4f}, with maximum absolute split difference {replay.delta_r2.abs().max():.4f}. "
                "The common-space quintile edges and test counts match Request 92 exactly.","",
                "| Dataset | Common bins with lower D+U MAE | With higher D+U MAE |","|---|---:|---:|"]
        for name,rows in aligned.groupby("dataset"):
            diff=rows.mae_du-rows.mae_d
            lines.append(f"| {name} | {(diff<0).sum()}/5 | {(diff>0).sum()}/5 |")
        lines.append("")
    if "C" in scopes:
        table=pd.read_csv(out/"condition_ranking.csv")
        ranks=pd.read_csv(out/"classifier_ranking.csv")
        selections={"regression":table,"MLP classifier":ranks.loc[ranks.learner.eq("mlp_classifier")],
                    "RF classifier":ranks.loc[ranks.learner.eq("rf_classifier")]}
        lines+=["## Condition ranking","",
                "The 609 held-out pair occurrences use the released recipe, replicate, and tie rules. "
                "Classifier fits use the released success labels. Recipe outcomes follow the published observed-yield rule.","",
                "| Learner | D+U first-condition success | D first-condition success | D+U − D |",
                "|---|---:|---:|---:|"]
        for learner,data in selections.items():
            values=data.loc[data.split.eq("all_40_holdouts")].set_index("method").top1_success_rate
            pooled=values["DU"]; baseline=values["synrfp_default"]
            lines.append(f"| {learner} | {pooled:.2%} | {baseline:.2%} | {(pooled-baseline)*100:+.2f} pp |")
        lines.append("")
    (out/"note.md").write_text("\n".join(lines).rstrip()+"\n")


def once(runtime,out,push):
    ready_a=(runtime/"rf/COMPLETE.json").is_file()
    ready_bc=(runtime/"models/COMPLETE.json").is_file() and (runtime/"distance/COMPLETE.json").is_file()
    scopes=(["A"] if ready_a else [])+(["B","C"] if ready_bc else [])
    if not scopes:
        return False
    previous=out/"STATUS.json"
    if previous.is_file() and read(previous)["completed"]==scopes:
        record=read(previous)
        for name,h in record["outputs_sha256"].items():
            check(out/name,h)
        if push:
            publish_commit(runtime,out,record)
        return len(scopes)==3
    out.mkdir(parents=True,exist_ok=True)
    receipts={}
    if ready_a:
        receipts["A"]=copy_part(runtime/"rf",out,RF_FILES)
    if ready_bc:
        receipts["B_C"]=build_bc(runtime,out)
    note(out,scopes)
    files=[*(RF_FILES if ready_a else ()),*(BC_FILES if ready_bc else ()),"note.md"]
    record=dict(status="complete" if len(scopes)==3 else "partial",request_commit=REQUEST,completed=scopes,
                pending=[x for x in ("A","B","C") if x not in scopes],
                source_commits={str(k):v[-1] for k,v in CHECKOUTS.items()},
                worker_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
                software={name:version(name) for name in ("numpy","pandas","scikit-learn","torch","scipy","rdkit")},
                receipts=receipts,outputs_sha256={name:sha(out/name) for name in files})
    write(previous,record)
    if record["status"]=="complete":
        write(out/"COMPLETE.json",record)
    if push:
        publish_commit(runtime,out,record)
    return len(scopes)==3


def publish_commit(runtime,out,record):
    names=[*record["outputs_sha256"],"STATUS.json"]
    if record["status"]=="complete":
        require(read(out/"COMPLETE.json")==record, "Changed complete publication receipt")
        names.append("COMPLETE.json")
    paths=[str((out/name).relative_to(REPO)) for name in names]
    staged=set(git("diff","--cached","--name-only").splitlines())
    require(staged<=set(paths), "Unexpected staged files")
    git("add","--",*paths)
    git("diff","--cached","--check")
    scopes=record["completed"]
    if git("diff","--cached","--name-only"):
        git("commit","-m",f"Publish Request 105 parts {', '.join(scopes)}")
    elif (runtime/"PUBLISHED.json").is_file():
        head=git("rev-parse","HEAD")
        if read(runtime/"PUBLISHED.json")==dict(commit=head,completed=scopes):
            return
    push_verified(runtime,scopes)


def push_verified(runtime,scopes):
    head=git("rev-parse","HEAD")
    name=f"refs/heads/{BRANCH}"
    subprocess.run(["git","-C",str(REPO),"push","origin",f"HEAD:{name}"],check=True)
    require(git("ls-remote","--exit-code","origin",name).split()[0]==head,"Remote publication verification failed")
    write(runtime/"PUBLISHED.json",dict(commit=head,completed=scopes))
    print(f"Pushed Request 105 parts {','.join(scopes)} at {head}",flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=METADATA)
    parser.add_argument("--push",action="store_true")
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    if args.push:
        require(args.output==METADATA and git("branch","--show-current")==BRANCH,"Use the Request 105 result worktree")
    with (args.runtime/"publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                finished=once(args.runtime,args.output,args.push)
            except subprocess.CalledProcessError:
                if not args.watch:
                    raise
                finished=False
            if finished or not args.watch:
                return
            time.sleep(30)


if __name__=="__main__":
    main()
