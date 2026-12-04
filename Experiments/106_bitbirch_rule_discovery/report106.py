"""Verify the complete score grid, apply the frozen gate, and export scalar tables."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from fit106 import (FINGERPRINTS, HERE, RELEASE91, REQUEST, SEEDS, SELECTED, STANDARD, THRESHOLDS,
                    WORK, check, read, require, sha, write)
from score106 import LEVELS, NULL_SEED, SHUFFLES


BASELINES = FINGERPRINTS[2:]
SECONDARY = ("syntemp_r1","syntemp_r2")
POINTS = ("fixed_0.35","closest_to_row_count_k_released","closest_to_row_count_k_extended")
KEYS = ["method","representation","population","endpoint","threshold","k","seed","n_rows","refused_records","m","t"]
MEASURES = ("coverage","coherent_clusters","clusters_at_least_m","clusters","recovery_all",
            "recovery_small","recovery_large","homogeneity","completeness","v_measure","ami")
OUTPUT = HERE/"publication_metadata"
BRANCH = "exp/106-bitbirch-rule-discovery"


def combine():
    files={"cells":[],"permutation":[],"replay":[],"examples":[]}
    proofs={}
    for method,expected,endpoint_count in (("bitbirch",300,6300),("kmeans",700,980)):
        run=read(WORK/f"{method}_SCORE_COMPLETE.json")
        require(run["partitions"]==endpoint_count and run["tickets"]==expected and
                run["runner_sha256"]==sha(HERE/"score106.py"),"Unsealed scoring scope")
        index=sorted((WORK/"scored"/method).glob("*/*/*/COMPLETE.json"))
        require(len(index)==expected,"Incomplete ticket ledger")
        for marker in index:
            receipt=read(marker)
            require(receipt["identity"]==[method,*marker.parts[-4:-2],int(marker.parent.name)]
                    and receipt["runner_sha256"]==run["runner_sha256"],"Unexpected scored key")
            for file,digest in receipt["outputs"].items():
                table=pd.read_csv(check(marker.parent/file,digest),float_precision="round_trip")
                files[Path(file).stem].append(table)
        proofs[method]=dict(run,receipt_sha256=sha(WORK/f"{method}_SCORE_COMPLETE.json"))
    out={name:pd.concat(tables,ignore_index=True) for name,tables in files.items()}
    c,n,r,e=(out[k] for k in ("cells","permutation","replay","examples"))
    for rows in (c,n):
        require(len(rows)==65520 and not rows.duplicated(KEYS).any(),"Incomplete or duplicate scored partition")
    require(c[KEYS].equals(n[KEYS]),"Mispaired null and observed partitions")
    require(len(r)==5520 and (r.n_rows>0).all() and c.endpoint.nunique()==14,"Incomplete replay grid")
    require(r.query("method=='bitbirch'").shape[0]==4680 and r.query("method=='kmeans'").shape[0]==840,
            "Unexpected replay scopes")
    require((c.coverage.between(0,1)).all() and (c.coherent_clusters<=c.clusters_at_least_m).all(),
            "Out-of-bounds coherence")
    combos=c.groupby(["method","representation","endpoint","m","t"],dropna=False).size()
    require(set(combos.loc["bitbirch"])=={75} and set(combos.loc["kmeans"])=={10},"Missing individual setting")
    require((n.permutations==SHUFFLES).all() and (n.permutation_seed==NULL_SEED).all(),"Changed permutation roster")
    require(set(e.endpoint)=={"schneider_ub","syntemp_r1"},"Missing example endpoint")
    require(not e.duplicated(["endpoint","kind","rank","source_position"]).any(),"Duplicated example reaction")
    for _,g in e.groupby(["endpoint","kind","rank"]):
        require(len(g)==10 and g.source_position.is_monotonic_increasing,"Example members not in source order")
    return out,proofs


def summarize(c,n):
    fields=["method","representation","population","endpoint","threshold","k","m","t","n_rows","refused_records"]
    both=c.merge(n,on=KEYS,validate="one_to_one")
    metrics={metric:(metric,"mean") for metric in MEASURES}
    metrics.update({metric+"_sd":(metric,"std") for metric in MEASURES})
    null=["coverage","recovery_all","recovery_small","recovery_large"]
    metrics.update({x+"_chance_mean":(x+"_mean","mean") for x in null})
    metrics.update({x+"_mean_within_partition_chance_sd":(x+"_sd","mean") for x in null})
    s=both.groupby(fields,dropna=False,sort=True).agg(**metrics,n_partitions=("seed","size")).reset_index()
    require(len(s)==(14*6*15+14*7)*len(LEVELS),"Incomplete summary")
    return s


def operating(summary):
    bb=summary.query("method=='bitbirch'")
    primary=bb.loc[bb.m.eq(10)&bb.t.eq(.9)]
    choices=[]
    for _,g in primary.groupby(["endpoint","representation"],sort=True):
        require(set(g.threshold)=={t/100 for t in THRESHOLDS} and len(g)==15
                and g.n_rows.nunique()==1 and set(g.n_partitions)=={len(SEEDS)}, "Incomplete threshold sweep")
        n=int(g.n_rows.iloc[0])
        k=min(512,max(2,round(np.sqrt(n/2))))
        released=g.loc[g.threshold.ge(.20)]
        closest=lambda f: min(f.itertuples(),key=lambda r:(abs(r.clusters-k),r.threshold))
        fixed=g.loc[g.threshold.eq(.35)].iloc[0]
        for point,row in zip(POINTS,(fixed,closest(released),closest(g)),strict=True):
            choices.append(dict(endpoint=row.endpoint,representation=row.representation,threshold=row.threshold,
                                operating_point=point,row_count_rule_k=k,mean_count_minus_k=row.clusters-k))
    choice=pd.DataFrame(choices)
    op=choice.merge(bb,on=["endpoint","representation","threshold"],validate="many_to_many")
    require(len(op)==14*6*3*9,"Incomplete operating point table")
    return op


def holm(pvalues):
    ordered=np.argsort(pvalues)
    adjusted=np.minimum(1,np.maximum.accumulate(np.asarray(pvalues)[ordered]*(len(ordered)-np.arange(len(ordered)))))
    return adjusted[np.argsort(ordered)]


def comparisons(op):
    primary=op.loc[op.m.eq(10)&op.t.eq(.9)&~op.endpoint.isin(SECONDARY)].copy()
    primary["block"]=primary.endpoint.where(~primary.endpoint.str.startswith("ecreact_"),"ecreact")
    metrics=["coverage","coverage_chance_mean","recovery_all"]
    blocks=primary.groupby(["operating_point","representation","block"])[metrics].mean().reset_index()
    out=[]
    for point,group in blocks.groupby("operating_point",sort=False):
        table=group.pivot(index="block",columns="representation",values=metrics)
        require(len(table)==10 and not table.isna().any().any(),"Changed primary decision blocks")
        cov=table["coverage"]
        recovery=table["recovery_all"]
        chance=table["coverage_chance_mean"]
        for fp in (STANDARD,SELECTED):
            temp=[]
            for ref in BASELINES:
                diff=(cov[fp]-cov[ref]).to_numpy()
                stats=wilcoxon(diff,alternative="two-sided") if np.any(diff) else None
                temp.append(dict(operating_point=point,representation=fp,comparison=ref,n_blocks=10,
                    is_primary=point==POINTS[0] and fp==STANDARD,coverage_mean=cov[fp].mean(),
                    comparator_coverage_mean=cov[ref].mean(),coverage_difference=diff.mean(),
                    positive_blocks=int((diff>0).sum()),negative_blocks=int((diff<0).sum()),
                    zero_blocks=int((diff==0).sum()),wilcoxon_statistic=stats.statistic if stats else 0.,
                    p_value=stats.pvalue if stats else 1.,coverage_chance_mean=chance[fp].mean(),
                    coverage_excess=(cov[fp]-chance[fp]).mean(),class_recovery_mean=recovery[fp].mean(),
                    comparator_class_recovery_mean=recovery[ref].mean(),
                    class_recovery_difference=(recovery[fp]-recovery[ref]).mean()))
            adj=holm([r["p_value"] for r in temp])
            for row,p in zip(temp,adj,strict=True):
                row.update(p_holm=p,pass_coverage=row["coverage_difference"]>0 and p<.05,
                           pass_chance=row["coverage_excess"]>=.10,
                           pass_recovery=row["class_recovery_difference"]>=0)
            passes=all(row["pass_coverage"] and row["pass_chance"] and row["pass_recovery"] for row in temp)
            for row in temp:
                row["meets_all_three"]=passes
            out.extend(temp)
    require(len(out)==24,"Incomplete decision contrasts")
    return pd.DataFrame(out),blocks


def write_note(proof, decision, replay, examples):
    bb=replay.query("method=='bitbirch'")
    km=replay.query("method=='kmeans'")
    primary=decision.loc[decision.is_primary]
    first=primary.iloc[0]
    exact=int(bb.partition_hash_exact.eq(True).sum())
    bb_max=bb.delta_ami.abs().max()
    km_max=km.delta_ami.abs().max()
    lines=["# Request 106 BitBIRCH coherence and class recovery",""]
    if bb_max>.005:
        lines.extend([f"**Replay discrepancy.** The largest BitBIRCH AMI difference is {bb_max:.8g}, above the frozen 0.005 reporting threshold.",""])
    lines.extend([
        f"BitBIRCH replay matched {exact:,} of {len(bb):,} released endpoint hashes. "
        f"The maximum absolute AMI difference was {bb_max:.4g}. The corresponding k-means difference "
        f"was {km_max:.4g} over {len(km):,} released endpoint scores. K-means uses the saved Study 61 "
        "assignments underlying the Study 65 row-count release with the original 10 initialization seeds.",
        "",
        "The 4,500 BitBIRCH partitions cover ten populations, six fingerprints, five orders and 15 thresholds. "
        "ECReact L1–L3 and SynTemp R0–R2 each have identical source rows in identical order within their family. "
        "The three labels in each family reuse its clustering. There are 6,300 BitBIRCH and 980 k-means "
        "endpoint partitions, each evaluated at nine size and purity combinations. cRXNFP uses its native "
        "embedding for k-means. Its BitBIRCH binarization remains excluded under Request 91.",
        "",
        "Clusters need at least m encoded records and a majority class share of at least t. The purity "
        "denominator includes every assigned record, including refusal placeholders. Coverage counts "
        "encoded records in coherent clusters over all source records. Eligible classes have at least m "
        "source records. The small-class split uses strictly below the median of all class sizes. "
        "Missing recovery shares indicate an empty eligible class group. Each null uses 20 fixed "
        "label shuffles across the full endpoint with cluster assignments and refusal masks held fixed. "
        "The reported null SD uses the sample standard deviation.",
        "",
        f"**The primary rule {'passes' if first.meets_all_three else 'fails'}.** Default SynRFP mean coverage "
        f"was {first.coverage_mean:.4%}, with {first.coverage_chance_mean:.4%} under permutation "
        f"and a {first.coverage_excess:.4%} excess. Default mean class recovery was "
        f"{first.class_recovery_mean:.4%}. The primary comparison uses ten equally weighted blocks "
        "after averaging the three ECReact levels. SynTemp R1 and R2 are secondary.",
        "",
        "| Comparator | Coverage difference | Holm p | Recovery difference |",
        "|---|---:|---:|---:|",
    ])
    for r in primary.itertuples():
        lines.append(f"| {r.comparison} | {r.coverage_difference:+.4%} | {r.p_holm:.5f} | {r.class_recovery_difference:+.4%} |")
    lines.extend(["",
        "The other decision rows are descriptive. Closest-to-k thresholds use mean cluster counts "
        "and break ties at the lower threshold, computed separately for 0.20–0.80 and 0.10–0.80.",
        "",
        f"Saved example selections contain {examples.groupby(['endpoint','kind','rank']).ngroups} clusters. "
        "Clusters are ordered by size with earliest source position breaking ties. Each export lists "
        "the first ten source rows and up to five top class shares.",
        "",
        f"BitBIRCH replay used {proof['fit']['wall_seconds']/60:.1f} wall minutes. BitBIRCH scoring used "
        f"{proof['scoring']['bitbirch']['seconds']/60:.1f} minutes, and archived k-means scoring used "
        f"{proof['scoring']['kmeans']['seconds']/60:.1f} minutes. "
        f"Runs used the CPU on {proof['hardware']['cpu']} with "
        f"{proof['hardware']['logical_cpus']} logical CPUs and a {proof['fit_plan']['cpu_workers']}-worker fit pool."
    ])
    (OUTPUT/"note.md").write_text("\n".join(lines)+"\n")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--push",action="store_true")
    args=cli.parse_args()
    out,scoring=combine()
    summary=summarize(out["cells"],out["permutation"])
    points=operating(summary)
    decision,blocks=comparisons(points)
    cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name"))
    fit=read(WORK/"FIT_COMPLETE.json")
    fit_plan=read(check(WORK/"FIT_PLAN.json",fit["fit_plan_sha256"]))
    for provenance in scoring.values():
        check(WORK/"SCORE_PROVENANCE.json",provenance["score_provenance_sha256"])
    proof=dict(status="complete",request_commit=REQUEST,request91_results_commit=RELEASE91,fit=fit,fit_plan=fit_plan,
               scoring=scoring,provenance=read(WORK/"SCORE_PROVENANCE.json"),
               software={p:version(p) for p in ("bblean","numpy","pandas","scipy","scikit-learn","numba")},
               hardware=dict(cpu=cpu,logical_cpus=int(subprocess.check_output(["nproc"],text=True)),
                             python=platform.python_version(),backend="CPU"),
               source_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})
    OUTPUT.mkdir(exist_ok=True)
    for name,frame in dict(out,summary=summary,operating_points=points,decision=decision,
                           decision_blocks=blocks,class_sizes=pd.read_csv(WORK/"class_sizes.csv")).items():
        frame.to_csv(OUTPUT/f"{name}.csv",index=False)
    write_note(proof,decision,out["replay"],out["examples"])
    proof["output_sha256"]={p.name:sha(p) for p in sorted(OUTPUT.iterdir()) if p.name!="COMPLETE.json"}
    write(OUTPUT/"COMPLETE.json",proof)
    if args.push:
        names=[str(OUTPUT/name) for name in (*proof["output_sha256"],"COMPLETE.json")]
        git=lambda *cmd: subprocess.check_output(["git","-C",str(HERE),*cmd],text=True).strip()
        require(git("branch","--show-current")==BRANCH and not git("diff","--cached","--name-only"),
                "Publish only from the dedicated clean index")
        git("add","--",*names)
        git("diff","--cached","--check")
        if git("diff","--cached","--name-only"):
            git("commit","-m","Publish Request 106 BitBIRCH coherence and rule-discovery tests")
        head=git("rev-parse","HEAD")
        ref="refs/heads/"+BRANCH
        git("push","origin",f"HEAD:{ref}")
        require(git("ls-remote","--exit-code","origin",ref).split()[0]==head,"Remote result verification failed")
        write(WORK/"PUBLISHED.json",dict(commit=head,release_sha256=sha(OUTPUT/"COMPLETE.json")))
        print(f"Pushed {BRANCH} at {head}",flush=True)


if __name__=="__main__":
    main()
