"""Replay the fixed expert cohort and bootstrap paired MCC differences."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic
import json
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ARCHIVED = HERE.parents[2] / "SynRFP-yield-learner/Experiments/93_yield_learner"
sys.path.insert(0, str(ARCHIVED))
import paired93 as prior

REQUEST = "7265e10a6b3e9f0839e4e0c9eeb4ceda4fac131b"
INITIAL_REPLAY = "6cd965582c83a045167f179d0c5f52ab621b4dc3"
RELEASE = "89f3fb0bfa99d6ccd2d7e5f8babd1ff472c34a36"
DRAWS = 100_000
SEED = 0
N = 751
CONFUSION = ("tn","fp","fn","tp")
FAMILY = 50
ALPHA = 0.05
OUTPUT = HERE/"publication_metadata/feasibility_mcc_v1"


def git_blob(checkout, revision, file, local=None):
    expected=subprocess.check_output(["git","-C",str(checkout),"show",f"{revision}:{file}"])
    path=checkout/file if local is None else local
    prior.check(path.read_bytes()==expected,f"Changed Git-pinned file {path}")
    return path


class Archive(prior.Archive):
    def __init__(self,pinned):
        self.frozen=pinned
        super().__init__()

    def pin(self,path,expected=None):
        frozen=self.frozen[str(Path(path))]
        prior.check(expected is None or expected==frozen,f"Previous release differs at {path}")
        return super().pin(path,frozen)


def mcc(counts):
    tn,fp,fn,tp=np.moveaxis(np.asarray(counts,dtype=np.float64),-1,0)
    denominator=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    valid=denominator>0
    result=np.divide(tp*tn-fp*fn,denominator,where=valid,out=np.zeros_like(denominator))
    return result,~valid


def cohort(archive):
    root=prior.RUNS/"feasibility_frea_v1"
    plan,plan_hash=archive.load_plan(root.name)
    pins=plan["population_files"]
    path=archive.pin(plan["rows"],pins[plan["rows"]])
    ref=prior.selectors(path,("train","validation","calibration","expert"))
    idtype={"row_id":str}
    outcomes=pd.read_csv(archive.pin(plan["expert_outcomes"],pins[plan["expert_outcomes"]]),
                         usecols=["row_id","y"],dtype=idtype,keep_default_na=False)
    inputs=pd.read_csv(archive.pin(plan["input_table"],pins[plan["input_table"]]),
                       usecols=["row_id"],dtype=idtype,keep_default_na=False)
    ids=inputs.iloc[ref["expert"]].row_id
    prior.check(len(ids)==N and ids.is_unique and np.array_equal(ids,outcomes.row_id)
                and set(outcomes.y)=={0,1},"Expert row or label mismatch")
    y=outcomes.y.to_numpy(dtype=bool)
    cells=archive.cells("feasibility","external_expert_fixed_test",range(5))
    cuts={}
    scores={}
    indicator=[]
    audit=[]
    indexes={}
    for key,cell in sorted(cells.items()):
        seed,fp=key
        prior.check(cell["split"]=="expert_fixed" and int(cell["n"])==N,"Unexpected expert split")
        model=archive.model(cell,root/"plan.json",plan_hash)
        result,_=model
        prior.verify_selection(archive,model,"selection.npz",ref)
        with np.load(archive.artifact(model,"probabilities.npz"),allow_pickle=False) as saved:
            probability=saved["expert"]
        prior.check(probability.shape==y.shape and probability.dtype==np.float32 and
                    np.all((probability>=0)&(probability<=1)),f"Invalid expert scores {key}")
        threshold=prior.read(archive.artifact(model,"calibration_decision.json"))
        cutoff=threshold["threshold"]
        metrics=result.get("expert_metrics",result.get("metrics"))
        prior.check(threshold["expert_outcomes_used"] is False and cutoff==metrics["threshold"],
                    f"Changed expert cutoff {key}")
        chosen=probability>=cutoff
        categories=2*y.astype(np.int8)+chosen
        code=np.arange(4)==categories[:,None]
        confusion=code.sum(axis=0)
        value,_=mcc(confusion)
        prior.check(tuple(confusion)==tuple(metrics[k] for k in CONFUSION)
                    and prior.close(value,metrics["mcc"])
                    and prior.close(value,matthews_corrcoef(y,chosen)),f"MCC or confusion replay failed {key}")
        indexes[key]=(len(indicator),chosen)
        indicator.append(code)
        scores[key]=float(value)
        cuts[key]=float(cutoff)
        published_counts={f"released_{k}":int(cell[k]) for k in CONFUSION}
        measured_counts={f"replayed_{k}":int(v) for k,v in zip(CONFUSION,confusion,strict=True)}
        default=cells[seed,"synrfp_default"]
        audit.append(dict(seed=seed,fingerprint=fp,**published_counts,**measured_counts,
            released_mcc=float(cell["mcc"]),replayed_mcc=float(value),
            absolute_mcc_error=abs(float(cell["mcc"])-float(value)),
            released_cutoff=float(cell["threshold"]),replayed_cutoff=cutoff,
            confusion_match=tuple(confusion)==tuple(published_counts.values()),
            mcc_match=prior.close(value,cell["mcc"]),cutoff_match=cutoff==float(cell["threshold"]),
            released_confusion_matches_default=all(cell[k]==default[k] for k in CONFUSION),
            released_cutoff_matches_default=cell["threshold"]==default["threshold"]))
    prior.check(len(indicator)==35,"Incomplete feasibility replay")
    return y,np.column_stack(indicator),scores,cuts,indexes,pd.DataFrame(audit)


def verify_replay(replay):
    root=HERE.parents[1]
    original=f"{HERE.relative_to(root)}/publication_metadata/feasibility_mcc_v1"
    pinned={}
    for name in ("replay_audit.csv","note.md","REPLAY_BLOCKED.json"):
        pinned[name]=git_blob(root,INITIAL_REPLAY,f"{original}/{name}",HERE/"initial_replay"/name)
    receipt=prior.read(pinned["REPLAY_BLOCKED.json"])
    prior.check(receipt["status"]=="replay_blocked" and receipt["tests"]==receipt["bootstrap_draws"]==0,
                "The pre-amendment receipt must precede the bootstrap")
    for name,digest in receipt["outputs_sha256"].items():
        prior.check(prior.sha(pinned[name])==digest,f"Changed initial replay {name}")
    archived=pd.read_csv(pinned["replay_audit.csv"],float_precision="round_trip")
    unaffected=replay.loc[replay.fingerprint.ne("synrfp_optimal")]
    erratum=replay.loc[replay.fingerprint.eq("synrfp_optimal")].copy()
    prior.check(len(replay)==35 and replay.mcc_match.all()
                and len(unaffected)==30 and (unaffected.confusion_match & unaffected.cutoff_match).all(),
                "Replay blocked: released MCC or an unaffected row changed")
    prior.check(len(erratum)==5 and set(erratum.seed)==set(range(5))
                and erratum.released_confusion_matches_default.all() and erratum.released_cutoff_matches_default.all()
                and (~erratum.confusion_match & ~erratum.cutoff_match).all(),
                "Replay blocked: selected rows no longer show exactly the documented error")
    pd.testing.assert_frame_equal(replay,archived,check_exact=True)
    return erratum,pinned


def bootstrap(indicator):
    draws=np.empty((DRAWS,35),np.float64)
    zero_by_model=np.zeros(35,np.int64)
    any_zero=0
    rng=np.random.default_rng(SEED)
    weights_sha=sha256()
    uniform=np.full(N,1/N)
    with threadpool_limits(limits=2):
        for start in range(0,DRAWS,1024):
            stop=min(start+1024,DRAWS)
            weights=rng.multinomial(N,uniform,size=stop-start)
            weights_sha.update(weights.astype("<i8",copy=False).tobytes())
            counts=(weights.astype(np.float64)@indicator).reshape(stop-start,35,4)
            scores,zeros=mcc(counts)
            draws[start:stop]=scores
            zero_by_model+=zeros.sum(axis=0)
            any_zero+=int(zeros.any(axis=1).sum())
    return draws,zero_by_model,any_zero,weights_sha.hexdigest()


def verdict(delta,p):
    if p>=ALPHA or delta==0:
        return "no significant difference"
    return "SynRFP higher" if delta>0 else "SynRFP lower"


def tests(y,draws,scores,cuts,indexes,old):
    result=[]
    for seed in range(5):
        for fp,base in prior.COMPARISONS:
            a,b=(seed,fp),(seed,base)
            i,yp=indexes[a]
            j,yb=indexes[b]
            diff=draws[:,i]-draws[:,j]
            obs=scores[a]-scores[b]
            low,high=np.quantile(diff,[.025,.975],method="linear")
            numerator=1+int(np.count_nonzero(np.abs(diff-obs)>=abs(obs)))
            previous=old.loc[seed,fp,base]
            only_fp,only_base,p_mc=prior.mcnemar(yp==y,yb==y)
            prior.check(previous.n_test==N and (only_fp,only_base)==
                        (previous.only_fingerprint_correct,previous.only_baseline_correct)
                        and prior.close(p_mc,previous.p_value) and
                        previous.threshold_fingerprint==cuts[a] and previous.threshold_baseline==cuts[b],
                        f"McNemar replay failed for {(seed,fp,base)}")
            result.append(dict(task="feasibility",split="expert_fixed",seed=seed,n_test=N,
                fingerprint=fp,baseline=base,test="bootstrap_mcc",score_fingerprint=scores[a],
                score_baseline=scores[b],observed_delta=obs,bootstrap_mean_delta=float(diff.mean()),
                ci_lower=low,ci_upper=high,p_value=numerator/(DRAWS+1),holm_family_size=FAMILY,
                bootstrap_draws=DRAWS,threshold_fingerprint=cuts[a],threshold_baseline=cuts[b],
                mcnemar_p_value=previous.p_value,mcnemar_p_holm_released=previous.p_holm,
                mcnemar_holm_family_size=int(previous.holm_family_size),
                mcnemar_accuracy_delta=previous.observed_delta,
                mcnemar_verdict=verdict(previous.observed_delta,previous.p_holm),
                mcnemar_verdict_unadjusted=verdict(previous.observed_delta,previous.p_value)))
    report=pd.DataFrame(result)
    prior.check(len(report)==FAMILY and not report.duplicated(["seed","fingerprint","baseline"]).any(),
                "Incorrect family size")
    report.insert(report.columns.get_loc("p_value")+1,"p_holm",prior.holm(report.p_value))
    report["mcc_verdict"]=[verdict(r.observed_delta,r.p_holm) for r in report.itertuples()]
    report["verdict_changed"]=report.mcc_verdict.ne(report.mcnemar_verdict)
    return report


def note(report,erratum,max_error,zero_count):
    lines=["# Request 107 expert feasibility paired MCC tests","",
           f"All 35 model confusion matrices and cutoffs match their sealed results. The maximum "
           f"absolute difference from the 35 published MCC values was {max_error:.4g}. All 30 unaffected "
           "rows match the original export, and the five task-selected rows reproduce the exact "
           "discrepancy logged before Amendment 1. The 751 expert reactions were resampled together "
           "across all 35 models with their original calibration cutoffs.",
           "",f"Every comparison uses {DRAWS:,} paired reaction-count bootstrap draws. "
           f"There were {zero_count:,} zero-denominator model-draw instances. "
           "The MCC verdict uses Holm correction over 50 comparisons. The McNemar verdict in the "
           "comparison uses its released Holm value from Request 93’s 100-test feasibility family. "
           "The table includes both the original exact and released adjusted McNemar p-values.",
           "",
           "| SynRFP arm | Baseline | Higher | No significant difference | Lower |",
           "|---|---|---:|---:|---:|"]
    for (fp,base),r in report.groupby(["fingerprint","baseline"],sort=False):
        counts=r.mcc_verdict.value_counts()
        values=[int(counts.get(x,0)) for x in ("SynRFP higher","no significant difference","SynRFP lower")]
        lines.append(f"| {fp} | {base} | {' | '.join(map(str,values))} |")
    lines.extend(["","## Seed-level changes from the released McNemar verdict",""])
    changed=report.loc[report.verdict_changed]
    if changed.empty:
        lines.append("The verdicts agree on all 50 comparisons.")
    for r in changed.itertuples():
        lines.append(f"- Seed {r.seed}, {r.fingerprint} vs {r.baseline}. "
                     f"McNemar {r.mcnemar_verdict} (adjusted p={r.mcnemar_p_holm_released:.5g}). "
                     f"MCC {r.mcc_verdict} (adjusted p={r.p_holm:.5g}, ΔMCC={r.observed_delta:+.5f}).")
    lines.extend(["","## Study 65 erratum","",
        "The published task-selected feasibility cells retain default-model confusion counts and cutoffs. "
        "Study 65’s auxiliary export starts from each default row and overwrites a metric allowlist that "
        "includes MCC and AUROC. The five counts-and-cutoff corrections are in `study65_feasibility_erratum.csv`. "
        "The frozen Study 65 file and its receipt remain at their original hashes.","",
        "| Seed | Released TN, FP, FN, TP | Sealed TN, FP, FN, TP | Released cutoff | Sealed cutoff |",
        "|---:|---|---|---:|---:|"])
    for r in erratum.itertuples():
        released=", ".join(str(getattr(r,"released_"+k)) for k in CONFUSION)
        measured=", ".join(str(getattr(r,"replayed_"+k)) for k in CONFUSION)
        lines.append(f"| {r.seed} | {released} | {measured} | {r.released_cutoff:.9f} | {r.replayed_cutoff:.9f} |")
    lines.extend(["","## Downstream read audit","",
        "- `Experiments/93_yield_learner/paired93.py` reads the affected Study 65 rows for their identities, "
        "source receipts and AUROC. Its counts and cutoffs come from the sealed models. "
        "All 50 released McNemar p-values replayed.",
        "- `Experiments/65_default_optimal/report.py` aggregates evaluation scores. "
        "`Experiments/synrfp_exp/releases.py` checks the original CSV digest. "
        "`Experiments/89_benchmark_examples/feasibility89.py` reads model artifacts directly.",
        "- The initial Request 107 runner read the five affected fields in its replay gate. "
        "That historical run stopped before any tests.",
        "- In the accessible paper source, `code/paired_single_test_figure.py` and "
        "`code/significance_table.py` read the Request 93 test table. The released paper branch "
        "contains the rendered feasibility figures and the associated description.",
        "",
        "The reviewed SynRFP release scripts contain no further analysis that uses those exported "
        "confusion counts or cutoffs. The scope of this audit is the accessible release files and scripts."])
    return "\n".join(lines)+"\n"


def main():
    start=monotonic()
    name="Experiments/93_yield_learner"
    published=ARCHIVED.parents[1]
    request=git_blob(HERE.parents[1],REQUEST,
                     "Experiments/107_feasibility_mcc_tests/REQUEST.md")
    helpers=git_blob(published,RELEASE,f"{name}/paired93.py")
    receipt=git_blob(published,RELEASE,f"{name}/publication_metadata/yield_learner_v1/PAIRED_TESTS_COMPLETE.json")
    old_file=git_blob(published,RELEASE,f"{name}/publication_metadata/yield_learner_v1/paired_tests_single_test.csv")
    frozen=prior.read(receipt)
    prior.check(prior.sha(helpers)==frozen["runner_sha256"] and prior.sha(old_file)==frozen["table_sha256"],
                "Changed Request 93 result closure")
    old=pd.read_csv(old_file,float_precision="round_trip")
    old=old.query("task=='feasibility' and test=='mcnemar_exact_accuracy' and scope=='seed'").set_index(
                    ["seed","fingerprint","baseline"])
    prior.check(len(old)==FAMILY and old.index.is_unique,"Unexpected McNemar result roster")
    archive=Archive(frozen["input_files_sha256"])
    y,indicator,scores,cuts,indexes,replay=cohort(archive)
    max_error=float(replay.absolute_mcc_error.max())
    erratum,pinned=verify_replay(replay)
    print("Amended replay passed for 35/35 sealed models, with the five known export errors.",flush=True)
    sampled,zeros,any_zero,weights_sha=bootstrap(indicator.astype(np.float64))
    report=tests(y,sampled,scores,cuts,indexes,old)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    report.to_csv(OUTPUT/"paired_mcc_tests.csv",index=False)
    erratum.to_csv(OUTPUT/"study65_feasibility_erratum.csv",index=False)
    (OUTPUT/"note.md").write_text(note(report,erratum,max_error,int(zeros.sum())))
    distributions={f"{fp}/seed_{seed}":int(zeros[i]) for (seed,fp),(i,_) in indexes.items()}
    proof=dict(status="complete",request_commit=REQUEST,request_sha256=prior.sha(request),
        request93_result_commit=RELEASE,runner_sha256=prior.sha(__file__),
        initial_replay_commit=INITIAL_REPLAY,
        input_sha256=archive.hashes|{str(p):prior.sha(p) for p in (helpers,receipt,old_file,*pinned.values())},
        tests=len(report),replay=dict(models=35,sealed_confusion_and_cutoff_exact=35,expert_test_rows=N,
                                     released_mcc_matches=35,unaffected_export_rows_exact=30,
                                     documented_export_errors=5,unexpected_differences=0,
                                     max_absolute_mcc_difference=max_error,tolerance=1e-12),
        bootstrap=dict(draws=DRAWS,seed=SEED,weights="default_rng multinomial, shared over reactions",
                       weights_sha256_little_endian_i64=weights_sha,zero_denominators=int(zeros.sum()),
                       draws_with_any_zero_denominator=any_zero,zero_by_model=distributions,
                       interval="95% linear percentile",test="two-sided centered bootstrap plus one",
                       correction="Holm",family_size=FAMILY,alpha=ALPHA),
        runtime_seconds=monotonic()-start,python=platform.python_version(),
        packages={p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","threadpoolctl")},
        outputs_sha256={file:prior.sha(OUTPUT/file) for file in ("paired_mcc_tests.csv","study65_feasibility_erratum.csv","note.md")})
    (OUTPUT/"COMPLETE.json").write_text(json.dumps(proof,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(report.mcc_verdict.value_counts().to_dict(),int(report.verdict_changed.sum()),"verdict changes",flush=True)


if __name__=="__main__":
    main()
