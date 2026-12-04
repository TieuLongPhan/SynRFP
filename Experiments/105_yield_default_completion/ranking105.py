"""Replay the exact held-out recipe rankings and add the fitted D+U arms."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from inputs105 import ROOT93, PARTS, blob_path, check, read, require, sha


REGRESSION = "mlp_regressor"
BASELINES = ("training_recipe_mean","training_global_mean","training_recipe_success")
CLASSIFIERS = ("mlp_classifier","rf_classifier")
PUBLIC92 = "publication_metadata/ood_analysis_v1"
PUBLIC93 = "publication_metadata/yield_learner_v1"


def score_summary(rows):
    rho=rows.spearman.dropna()
    return dict(n_pairs=len(rows),n_spearman_defined=len(rho),spearman_mean=rho.mean(),
                spearman_sample_sd=rho.std(ddof=1),top1_success_rate=rows.top1_success.mean(),
                top4_success_rate=rows.top4_success.mean(),
                n_pairs_without_observed_success=int((~rows.any_success).sum()))


def saved_predictions(folder, binding, selector, n, archived=False):
    file=folder/"result.json"
    row=read(file)
    require(row["plan_sha256"]==binding and row["n_test"]==n,"Changed ranking model receipt")
    if not archived:
        require(row["selector_sha256"]==selector,"Ranking split ordering differs")
    artifacts=row["artifacts" if archived else "artifacts_sha256"]
    values=np.load(check(folder/"predictions.npy",artifacts["predictions.npy"]),allow_pickle=False)
    require(values.shape==(n,) and np.isfinite(values).all(),"Invalid ranking input")
    return values,row,sha(file)


def rank_with(rank92, methods, split, raw, y, selectors, predictions):
    previous = rank92.METHODS
    try:
        rank92.METHODS = methods
        ranks,_=rank92.rank_conditions(split,raw,y,selectors,predictions)
    finally:
        rank92.METHODS = previous
    return ranks


def verify_released(frame, number, file, keys, folder):
    baseline=pd.read_csv(blob_path(number,f"{folder}/{file}"),float_precision="round_trip")
    goal=baseline.set_index(list(keys))
    actual=frame.set_index(list(keys))
    require(actual.index.is_unique and goal.index.is_unique and goal.index.isin(actual.index).all(),
            f"Archived comparison rows differ: {file}")
    for name in goal:
        np.testing.assert_allclose(actual.loc[goal.index,name].astype(float),goal[name].astype(float),
                                   atol=5e-12,rtol=0,equal_nan=True,err_msg=f"{file}/{name}")
    return len(goal)


def summarize_rank(frame, classifier):
    report=[]
    for split,group in [("all_40_holdouts",frame),*list(frame.groupby("split",sort=True))]:
        keys=["learner","method"] if classifier else ["method"]
        for _,rows in group.groupby(keys,sort=True):
            result=score_summary(rows)
            if classifier:
                report.append(dict(learner=rows.learner.iloc[0],method=rows.method.iloc[0],split=split,**result))
            else:
                report.append(dict(endpoint="ncs_bh",split=split,method=rows.method.iloc[0],**result,
                              n_test_recipes=int(rows.n_conditions.sum()),
                              n_unseen_training_recipes=int(rows.n_train_unseen_recipes.sum())))
    return pd.DataFrame(report)


def classifier_rows(learner,method,split,truth,values,cut):
    hit=values>=cut if cut==.5 else values>cut
    return dict(method=method,learner=learner,split=split,scope="holdout",n_test=len(truth),
                roc_auc=float(roc_auc_score(truth,values)),
                balanced_accuracy=float(balanced_accuracy_score(truth,hit)),positive_threshold=cut)


def summarize_metrics(folds, pooled):
    for (learner,method,cut),values in pooled.items():
        require(len(values)==40,"Incomplete classifier holdouts")
        truth=np.concatenate([x for x,_ in values])
        probs=np.concatenate([x for _,x in values])
        require(len(truth)==274970,"Changed full classification population")
        summary=classifier_rows(learner,method,"all_40_holdouts",truth,probs,cut)
        summary["scope"]="pooled_test_occurrences"
        for metric in ("roc_auc","balanced_accuracy"):
            data=[r[metric] for r in folds if r["learner"]==learner and r["method"]==method and r["scope"]=="holdout"]
            summary[f"{metric}_split_mean"]=np.mean(data)
            summary[f"{metric}_split_sample_sd"]=np.std(data,ddof=1)
        folds.append(summary)
    return pd.DataFrame(folds)


def report_ranking(runtime, plan, rows):
    import rank92
    from fit93 import released_labels
    from report93 import baseline_predictions

    model_root=runtime/"models"
    binding=sha(model_root/"INPUTS.json")
    old_plan=sha(ROOT93/"PLAN.json")
    archived=tuple(rank92.METHODS)
    methods=archived+("DU",)
    pairs=blob_path(92,"publication_metadata/preflight_v1/condition_coverage.csv")
    eligible=pd.read_csv(pairs).set_index("split").pairs_absent_from_train_and_validation
    require(len(eligible)==40 and eligible.sum()==609, "Changed held-out pair roster")
    references={(p["dataset"],p["split"]):p for p in plan["splits"]}
    raw=observed=labels=None
    regression,classification,folds=[],[],[]
    pooled=defaultdict(list)
    hashes={}
    for dataset,split,cohort,selected,preds in rank92.data():
        if dataset!="ncs_bh":
            break
        part=references[dataset,split]
        panel=part["panel"]
        selectors=rows[panel,split]
        for name in PARTS:
            np.testing.assert_array_equal(selected[name],selectors[name])
        if raw is None:
            raw=rank92.author_source(cohort)
            observed=raw.Yield.to_numpy()
            np.testing.assert_array_equal(observed,cohort.yield_pct.to_numpy())
            labels=released_labels()
            require(len(labels)==len(raw), "Released success label population differs")
        test=selected["test"]
        truth=labels[test]
        fitted=model_root/"fits"/panel/split/"DU"

        def load(where,method,learner,prior=False):
            values,rec,h=saved_predictions(where,old_plan if prior else binding,part["selector_sha256"],len(test),prior)
            require(rec["split"]==split and rec["learner"]==learner and rec["representation"]==method,
                    "Ranking artifact does not match its keyed cell")
            hashes[f"{split}/{learner}/{method}"]=h
            return values,rec

        du,_=load(fitted/"mlp","DU","mlp")
        scores=rank_with(rank92,methods,split,raw,observed,selected,preds|{"DU":du})
        require(len(scores)==int(eligible[split])*(len(methods)+2),f"Regression eligibility changes {split}")
        regression.extend(row|dict(learner=REGRESSION) for row in scores)

        def record(learner,method,values,cut):
            output=classifier_rows(learner,method,split,truth,values,cut)
            folds.append(output)
            pooled[learner,method,cut].append((truth,values))
            return output

        for learner in CLASSIFIERS:
            probs={}
            for method in methods:
                folder=fitted/learner if method=="DU" else ROOT93/"models"/dataset/split/method/learner
                values,row=load(folder,method,learner,prior=method!="DU")
                probs[method]=values
                new=record(learner,method,values,.5)
                for metric in ("roc_auc","balanced_accuracy"):
                    np.testing.assert_allclose(new[metric],row[metric],atol=1e-14,rtol=0)
            scores=rank_with(rank92,methods,split,raw,observed,selected,probs)
            chosen=[row|dict(learner=learner) for row in scores if row["method"] in methods]
            require(len(chosen)==int(eligible[split])*len(methods),f"Classifier eligibility changes {split}")
            classification.extend(chosen)

        bases=baseline_predictions(raw,labels,selected,rank92.RECIPE)
        scores=rank_with(rank92,archived,split,raw,observed,selected,
                         {m:bases["training_recipe_success"] for m in archived})
        for row in scores:
            key=row["method"]
            if key=="synrfp_default":
                classification.append(row|dict(learner="train_baseline",method="training_recipe_success"))
            elif key in BASELINES[:2]:
                classification.append(row|dict(learner="train_baseline"))
        for method,values in bases.items():
            record("train_baseline",method,values,.5 if method=="training_recipe_success" else 10.)

    reg,classes=pd.DataFrame(regression),pd.DataFrame(classification)
    require((reg.groupby("method").size()==609).all() and len(reg)==609*7, "Incomplete regression score set")
    require((classes.groupby(["learner","method"]).size()==609).all() and len(classes)==609*13,
            "Incomplete classifier score set")
    reg_rank=summarize_rank(reg,False)
    class_rank=summarize_rank(classes,True)
    metrics=summarize_metrics(folds,pooled)
    r92=verify_released(reg_rank,92,"condition_ranking.csv",("endpoint","split","method"),PUBLIC92)
    r93=verify_released(class_rank,93,"classifier_ranking.csv",("learner","method","split"),PUBLIC93)
    m93=verify_released(metrics,93,"classifier_metrics.csv",("learner","method","split","scope"),PUBLIC93)
    all_scores=pd.concat([reg,classes],ignore_index=True)
    all_scores["iteration"]=all_scores.split.str.extract(r"^i([0-9]+)_f[0-3]$")[0].astype(int)
    summary=[]
    for (learner,method,iteration),data in all_scores.groupby(["learner","method","iteration"],sort=True):
        summary.append(dict(learner=learner,method=method,iteration=iteration,**score_summary(data)))
    by_iteration=pd.DataFrame(summary)
    require(len(by_iteration)==200 and (by_iteration.groupby(["learner","method"]).n_pairs.sum()==609).all(),
            "Incomplete pair-weighted iteration summary")
    return {
        "condition_ranking.csv":reg_rank,"classifier_ranking.csv":class_rank,
        "classifier_metrics.csv":metrics,"ranking_by_iteration.csv":by_iteration,
    },dict(released_score_rows_replayed={"regression":r92,"classifier_rank":r93,"classifier_metrics":m93},
           eligible_pairs=609,model_receipt_sha256=hashes)
