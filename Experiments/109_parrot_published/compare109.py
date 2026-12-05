"""Gate and score the author Parrot-LM-E replay on the common condition rows."""
from functools import lru_cache
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.special import logsumexp
from scipy.stats import binom

from replay109 import ASSET, COLUMNS, N, RAW, REPO, RUNS, WORK, dump, require, sha

E93=REPO.parent/"SynRFP-yield-learner/Experiments/93_yield_learner"
P93=E93/"publication_metadata/yield_learner_v1"
sys.path.insert(0,str(E93))
import paired93 as prior

REPLAY=WORK/"author_replay.json"
EXPECTED=.2691
TOLERANCE=.01
SHARED=65946
ARMS=("synrfp_default","synrfp_optimal")
ROLES=("catalyst","solvent","solvent","reagent","reagent")


class Archive(prior.Archive):
    def __init__(self,hashes):
        self.expected=hashes
        super().__init__()

    def pin(self,path,expected=None):
        anchored=self.expected[str(Path(path))]
        require(expected is None or anchored==expected,"Changed source pin")
        return super().pin(path,anchored)


def load_source():
    binding=sha(WORK/"input_receipt.json")
    author=json.loads((WORK/"input_receipt.json").read_text())
    official=WORK/"official_test.npz"
    require(sha(official)==author["test_artifact_sha256"],"Changed test rows")
    chunks=[]
    receipts=[]
    at=0
    for gpu in (0,1):
        p=WORK/f"gpu{gpu}_predictions.npz"
        r=json.loads(p.with_suffix(".json").read_text())
        require(r["start"]==at and r["input_sha256"]==binding and
            r["checkpoint"]==author["checkpoint_sha256"] and sha(p)==r["local_prediction_sha256"],
            "Changed replay shard")
        with np.load(p,allow_pickle=False) as z:
            require(z["start"].item()==r["start"] and z["stop"].item()==r["stop"],"Changed replay bounds")
            values=z["predictions"]
        require(values.shape==(r["rows"],15,5) and np.all((values>=0)&(values<313)),"Malformed replay output")
        chunks.append(values)
        receipts.append(r)
        at=r["stop"]
    require(at==N,"Incomplete official test")
    with np.load(official,allow_pickle=False) as z:
        expected=z["labels"]
        raw_rows=z["original_source_position"]
        rxn=z["text"]
    prediction=np.concatenate(chunks)
    ordered=prediction==expected[:,None,:]
    exact=ordered.all(axis=2)
    point=float(exact[:,0].mean())
    hits={str(k):int(exact[:,:k].any(axis=1).sum()) for k in (1,3,5,10,15)}
    require(hits["1"]==sum(r["n_exact"] for r in receipts),"Author shard scores do not replay")
    result=dict(rows=N,published_top1=EXPECTED,replayed_top1=point,absolute_difference=abs(point-EXPECTED),
                  tolerance=TOLERANCE,passed=abs(point-EXPECTED)<=TOLERANCE,ordered_hits=hits,
                  slot_top1_accuracy=ordered[:,0,:].mean(axis=0).tolist(),input_receipt_sha256=binding,
                  shard_receipts=receipts)
    dump(REPLAY,result)
    print(f"Original test replay {point:.4%} vs {EXPECTED:.2%}. Passed {result['passed']}.",flush=True)
    return result,prediction[:,0,:],expected,raw_rows,rxn


def normalizer(parent,pins):
    spec=importlib.util.spec_from_file_location("benchmark_condition_normalizer",
            REPO/"Experiments/35_specialist_references/parrot/normalize.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    plain=lru_cache(maxsize=1024)(mod.parser())
    parser=REPO/"Experiments/23_reagent_prediction/study.py"
    require(sha(parser)==parent["pinned_files"][str(parser)],"Changed original condition parser")
    pins[str(parser)]=sha(parser)
    pins[spec.origin]=sha(spec.origin)

    @lru_cache(maxsize=4096)
    def decode(slots):
        predicted=set()
        try:
            for role,slot in zip(ROLES,slots,strict=True):
                if slot:
                    for component in slot.split("."):
                        predicted.add(json.dumps(["condition-role-component-v1",role,plain(component)],
                                                 ensure_ascii=False,separators=(",",":")))
        except ValueError:
            return {"INVALID-GENERATION"}
        return predicted
    return decode


def score_sets(p,t):
    shared=np.asarray([len(a&b) for a,b in zip(p,t,strict=True)],np.int32)
    total=np.asarray([len(a)+len(b) for a,b in zip(p,t,strict=True)],np.int32)
    union=total-shared
    exact=(2*shared)==total
    jaccard=np.divide(shared,union,where=union>0,out=np.zeros(len(shared))).mean()
    return dict(exact_set_accuracy=exact.mean(),micro_f1=2*shared.sum()/max(1,total.sum()),
                sample_jaccard=jaccard),exact


def mcnemar_log(a,b):
    return float(min(0,np.log(2)+logsumexp(binom.logpmf(np.arange(min(a,b)+1),a+b,.5)))) if a+b else 0.


def run():
    RDLogger.DisableLog("rdApp.*")
    replay,prediction,expected,source,rxn=load_source()
    if not replay["passed"]:
        raise SystemExit("The 26.91%-within-one-point replay gate failed. Matched scoring was skipped.")
    proof=prior.read(P93/"PAIRED_TESTS_COMPLETE.json")
    require(prior.sha(E93/"paired93.py")==proof["runner_sha256"],"Changed Request 93 audit code")
    archive=Archive(proof["input_files_sha256"])
    root=RUNS/"condition_prediction_v1"
    plan,plan_hash=archive.load_plan(root.name)
    pin=plan["pinned_files"]
    target_file=archive.pin(plan["source"]["targets"],pin[plan["source"]["targets"]])
    full_truth=prior.read(target_file)
    table_path=archive.pin(plan["source"]["table"],pin[plan["source"]["table"]])
    table=pd.read_csv(table_path,usecols=["row_id","source_position","native_split","eligible","raw_source"],
                      dtype={"row_id":str,"raw_source":str},keep_default_na=False)
    require(len(table)==len(full_truth)==plan["rows"],"Changed benchmark population")
    decode=normalizer(plan,archive.hashes)
    mapping=prior.read(ASSET/"config.json")["condition_label_mapping"][0]
    decode_index=lambda row: decode(tuple(mapping[str(i)] for i in row))
    cells=archive.cells("condition","native",range(42,47))
    native={row["seed"]:row for row in plan["splits"] if row["protocol"]=="native"}
    require(set(native)==set(range(42,47)),"Wrong condition seeds")
    compare=[]
    models=[]
    pmetrics=p_exact=None
    anchor=None
    for seed,entry in sorted(native.items()):
        sel=archive.pin(entry["path"],pin[entry["path"]])
        ref=prior.selectors(sel,("train","validation","test"))
        ix=ref["test"]
        require(len(ix)==SHARED and len(np.unique(ix))==SHARED,"Changed shared test")
        cohort=table.iloc[ix]
        require(cohort.eligible.all() and cohort.native_split.eq("test").all(),"Unexpected test rows")
        if anchor is None:
            anchor=ix
            pos=cohort.source_position.to_numpy(int)
            lookup=pd.Index(source).get_indexer(pos)
            require((lookup>=0).all() and len(np.unique(lookup))==SHARED,"Unmatched author indices")
            raw=pd.read_csv(RAW/"USPTO_condition.csv",usecols=COLUMNS,dtype=str,keep_default_na=False)
            np.testing.assert_array_equal(raw.canonical_rxn.iloc[pos],rxn[lookup])
            np.testing.assert_array_equal(raw.source.iloc[pos],cohort.raw_source)
            np.testing.assert_array_equal(cohort.row_id,[f"uspto-condition-{i}" for i in pos])
            truth=[set(full_truth[i]) for i in ix]
            require([decode_index(row) for row in expected[lookup]]==truth,"Author test labels differ from benchmark")
            p=[decode_index(row) for row in prediction[lookup]]
            pmetrics,p_exact=score_sets(p,truth)
            models.append(dict(model="parrot_lm_e",seed=None,n_test=SHARED,**pmetrics,
                         invalid_generations=sum(s=={"INVALID-GENERATION"} for s in p)))
        else:
            np.testing.assert_array_equal(anchor,ix)
        n_truth=np.asarray([len(a) for a in truth])
        for arm in ARMS:
            cell=cells[seed,arm]
            require(cell["split"]==entry["name"],"Wrong saved model split")
            model=archive.model(cell,root/"plan.json",plan_hash)
            result,_=model
            prior.verify_selection(archive,model,"rows.npz" if "artifacts" in result else "selection.npz",ref)
            vocab=prior.read(archive.artifact(model,"vocabulary.json"))
            labels=prior.load_multilabel(archive,model,SHARED,len(vocab))
            stats=prior.row_counts(labels,SHARED,vocab,truth,n_truth)
            exact=2*stats[:,0]==stats[:,1]
            union=stats[:,1]-stats[:,0]
            scores=dict(exact_set_accuracy=float(exact.mean()),micro_f1=float(2*stats.sum(axis=0)[0]/max(1,stats[:,1].sum())),
                        sample_jaccard=float(np.divide(stats[:,0],union,out=np.zeros(len(union)),
                                                       where=union>0).mean()))
            for name,value in scores.items():
                require(prior.close(value,cell[name]),f"Saved {arm} {seed} {name} failed release replay")
            models.append(dict(model=arm,seed=seed,n_test=SHARED,**scores,invalid_generations=0))
            a,b,pvalue=prior.mcnemar(p_exact,exact)
            both=int((p_exact&exact).sum())
            neither=int((~p_exact&~exact).sum())
            require(a+b+both+neither==SHARED,"Unclosed paired counts")
            compare.append(dict(seed=seed,baseline=arm,n_test=SHARED,parrot_top1=pmetrics["exact_set_accuracy"],
                baseline_top1=scores["exact_set_accuracy"],accuracy_delta=(a-b)/SHARED,
                only_parrot_correct=a,only_baseline_correct=b,both_correct=both,both_wrong=neither,p_value=pvalue,
                log10_p=mcnemar_log(a,b)/np.log(10)))
    report=pd.DataFrame(compare)
    require(len(report)==10 and len(models)==11,"Incomplete condition comparator grid")
    order=np.argsort(report.log10_p.to_numpy())
    correction=np.minimum(0,np.maximum.accumulate(report.log10_p.to_numpy()[order]+np.log10(np.arange(10,0,-1))))
    report["log10_p_holm_10"]=correction[np.argsort(order)]
    report["p_holm_10"]=np.power(10.,report.log10_p_holm_10)
    out=WORK/"report"
    out.mkdir(exist_ok=True)
    pd.DataFrame(models).to_csv(out/"matched_scores.csv",index=False)
    report.to_csv(out/"mcnemar_exact_set.csv",index=False)
    lines=["# Request 109 published Parrot replay","",
        f"Author Parrot-LM-E reproduced {replay['replayed_top1']:.4%} ordered top-1 accuracy on "
        f"{N:,} original test rows. The published reference is {EXPECTED:.2%}. The reproduction passed the "
        "one-percentage-point gate. Both GPU shards retained the authors’ batch size and beam.",
        "",
        f"On the {SHARED:,} common test rows, Parrot exact-set accuracy was {pmetrics['exact_set_accuracy']:.4%}. "
        "All saved SynRFP default and selected scores replayed for seeds 42–46. The exact McNemar tests use "
        "the same canonical role-component sets and the same original reaction identities.",
        "",
        "| Model | Exact-set top-1 range |",
        "|---|---:|",
        f"| Parrot-LM-E | {pmetrics['exact_set_accuracy']:.4%} |"]
    rows=pd.DataFrame(models)
    for arm,group in rows.loc[rows.model.ne("parrot_lm_e")].groupby("model"):
        lines.append(f"| {arm} | {group.exact_set_accuracy.min():.4%}–{group.exact_set_accuracy.max():.4%} |")
    lines.extend(["",f"All {len(report)} paired tests are available with raw and Holm-adjusted p-values. "
                  "The log10 columns retain the scale of p-values below the floating-point range.",
                  "The GPU run used the released checkpoint with the legacy positional calculation. "
                  "The compatibility adapter used eager BERT and two Torch API adaptations. No fitting ran."])
    (out/"note.md").write_text("\n".join(lines)+"\n")
    dump(out/"COMPLETE.json",dict(status="complete",published_replay=replay,matched_rows=SHARED,tests=10,
          fits=0,author_receipt_sha256=sha(REPLAY),input_sha256=archive.hashes,
          software={x:version(x) for x in ("numpy","pandas","scipy","rdkit")},
          runner_sha256=sha(__file__),
          outputs_sha256={name:sha(out/name) for name in ("matched_scores.csv","mcnemar_exact_set.csv","note.md")}))
    print((out/"note.md").read_text(),flush=True)


if __name__=="__main__":
    run()
