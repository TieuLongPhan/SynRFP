"""Verify saved Parrot inference and export scalar Request 109 results."""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256, file_digest
from pathlib import Path
import argparse
import json
import math
import re
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = Path.home() / ".local/share/synrfp-runs"
DEFAULT_RUNTIME = RUNS / "request109_parrot_published_v1"
REQUEST = "c7226063f94267a3de3f79f577da68122305de1e"
REQUEST85 = "5bcedecdfad80a1c9ce552422f4846b7783e1c84"
REQUEST93 = "89f3fb0bfa99d6ccd2d7e5f8babd1ff472c34a36"
OUT = HERE / "publication_metadata/parrot_published_v1"
EXPECTED = 0.2691
TOLERANCE = 0.01
AUTHOR_N, MATCHED_N = 68075, 65946
ARMS = ("synrfp_default", "synrfp_optimal")
METRICS = ("exact_set_accuracy", "micro_f1", "sample_jaccard")
OUTCOMES = ("only_parrot_correct", "only_baseline_correct", "both_correct", "both_wrong")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check(path, expected):
    require(digest(path) == expected, f"Changed input {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def git_blob(repo, rev, relative):
    path = repo / relative
    blob = subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{relative}"])
    require(path.read_bytes() == blob, f"Changed pinned Git file {path}")
    return path


def sorted_id_hash(values):
    encoded = (json.dumps(s, ensure_ascii=False, separators=(",", ":")) for s in sorted(values))
    return sha256("".join(s + "\n" for s in encoded).encode()).hexdigest()


def replay(runtime):
    native = read(runtime / "input_receipt.json")
    previous = read(runtime / "report/COMPLETE.json")
    report = read(check(runtime / "author_replay.json", previous["author_receipt_sha256"]))
    require(previous["fits"] == 0 and report["rows"] == native["rows"] == AUTHOR_N, "Wrong inference scope")
    require(report["input_receipt_sha256"] == digest(runtime / "input_receipt.json"), "Changed replay binding")
    checkpoint = runtime / "Parrot_train_in_USPTO_Condition_enhance"
    files = {
        "checkpoint_archive_sha256": checkpoint.with_suffix(".zip"),
        "checkpoint_sha256": checkpoint / "pytorch_model.bin",
        "checkpoint_config_sha256": checkpoint / "config.json",
        "tokenizer_sha256": checkpoint / "vocab.txt",
        "augmented_csv_sha256": runtime / "USPTO_condition_aug_n5.csv",
        "original_csv_sha256": RUNS / "condition_prediction_v1/raw/USPTO_condition.csv",
        "test_artifact_sha256": runtime / "official_test.npz",
        "author_data_archive_sha256": RUNS / "condition_prediction_v1/raw/official/USPTO_condition_final.zip",
    }
    for name, path in files.items():
        check(path, native[name])
    with np.load(files["test_artifact_sha256"], allow_pickle=False) as data:
        truth, positions, texts = (data[k] for k in ("labels", "original_source_position", "text"))
    require(truth.shape == (AUTHOR_N, 5) and positions.shape == texts.shape == (AUTHOR_N,)
            and len(np.unique(positions)) == AUTHOR_N, "Incomplete author rows")
    shards = []
    at = 0
    for gpu in (0, 1):
        folder = runtime / f"gpu{gpu}_predictions.npz"
        data = read(folder.with_suffix(".json"))
        require(data == report["shard_receipts"][gpu] and data["start"] == at and at % 8 == 0,
                "Changed batch boundaries or replay receipt")
        require(data["code_sha256"] == digest(runtime / "replay109.py")
                and data["checkpoint"] == native["checkpoint_sha256"]
                and data["input_sha256"] == report["input_receipt_sha256"],
                "Unbound inference shard")
        require(data["batch_size"] == 8 and list(data["beam"].values()) == [1, 3, 1, 5, 1],
                "Changed author inference settings")
        with np.load(check(folder, data["local_prediction_sha256"]), allow_pickle=False) as z:
            prediction = z["predictions"]
            require((z["start"].item(), z["stop"].item()) == (at, data["stop"]), "Wrong shard rows")
        require(prediction.shape == (data["stop"] - at, 15, 5), "Wrong decoded candidates")
        exact = (prediction == truth[at:data["stop"], None, :]).all(axis=2)
        require(int(exact[:, 0].sum()) == data["n_exact"], "Changed shard replay score")
        shards.append(exact)
        at = data["stop"]
    hits = np.concatenate(shards)
    require(at == len(hits) == AUTHOR_N, "Incomplete author inference")
    full = {f"top{k}": float(hits[:, :k].any(axis=1).mean()) for k in (1, 3, 5, 10, 15)}
    require(full["top1"] == report["replayed_top1"], "Wrong author replay score")
    require(abs(full["top1"] - EXPECTED) <= TOLERANCE, "Author replay outside one point; stop before matched scoring")
    return native, previous, hits, positions, texts, full, files


def row_audit(runtime, provenance, positions, texts, hashes):
    o = REPO.parent / "SynRFP-neural-reagent-condition"
    folder = Path("Experiments/85_neural_reagent_condition/publication_metadata/native_audit_v1")
    seal = git_blob(o, REQUEST85, folder / "COMPLETE.json")
    prior = read(seal)
    overlap = check(git_blob(o, REQUEST85, folder / "test_row_overlap.csv"),
                    prior["output_sha256"]["test_row_overlap.csv"])
    expected = pd.read_csv(overlap).query("comparison == 'parrot_vs_published_author_test'")
    require(len(expected) == 2 and expected.scored_sorted_id_sha256.nunique() == 1
            and expected.reference_sorted_id_sha256.nunique() == 1, "Ambiguous Request 85 cohort")
    root = RUNS / "condition_prediction_v1"
    path = root / "plan.json"
    plan = read(check(path, provenance["input_sha256"][str(path)]))
    table_path = Path(plan["source"]["table"])
    check(table_path, plan["pinned_files"][str(table_path)])
    require(digest(table_path) == prior["input_sha256"][str(table_path)], "Different Request 85 rows")
    table = pd.read_csv(table_path, usecols=["row_id", "source_position", "rxn", "reaction_group",
                        "native_split", "eligible"], keep_default_na=False, dtype={"row_id": str})
    raw_test_hash = sorted_id_hash([f"uspto-condition-{i}" for i in positions])
    shared_hash = expected.scored_sorted_id_sha256.iloc[0]
    require(raw_test_hash == expected.reference_sorted_id_sha256.iloc[0], "Author test hash mismatch")
    matched = None
    exposure = []
    for entry in sorted((s for s in plan["splits"] if s["protocol"] == "native"), key=lambda x: x["seed"]):
        path = Path(entry["path"])
        with np.load(check(path, plan["pinned_files"][str(path)]), allow_pickle=False) as z:
            refs = {k: z[k] for k in ("train", "validation", "test")}
        if matched is None:
            matched = table.iloc[refs["test"]]
        else:
            np.testing.assert_array_equal(matched.index, refs["test"])
        key = matched.reaction_group
        exposure.append({"seed": entry["seed"], **{
            k: int(key.isin(table.reaction_group.iloc[refs[k]]).sum()) for k in ("train", "validation")
        }})
        hashes[str(path)] = digest(path)
    require([row["seed"] for row in exposure] == list(range(42,47)), "Wrong fingerprint seed roster")
    require(len(matched) == MATCHED_N and matched.eligible.all() and matched.native_split.eq("test").all()
            and sorted_id_hash(matched.row_id.tolist()) == shared_hash, "Wrong shared cohort")
    lookup = pd.Index(positions).get_indexer(matched.source_position)
    require((lookup >= 0).all() and len(np.unique(lookup)) == MATCHED_N, "Unmatched author row")
    author_same = {k: set() for k in ("train", "val")}
    author_splits = Counter()
    query = set(texts.tolist())
    aug = runtime / "USPTO_condition_aug_n5.csv"
    for block in pd.read_csv(aug, usecols=["canonical_rxn", "dataset"], dtype=str, keep_default_na=False,
                             chunksize=100_000):
        author_splits.update(block.dataset)
        close = block.loc[block.canonical_rxn.isin(query)]
        for split in author_same:
            author_same[split].update(close.loc[close.dataset.eq(split), "canonical_rxn"])
    require(author_splits["test"] == AUTHOR_N and set(author_splits) == {"train","val","test"},
            "Wrong author corpus")
    both = texts[lookup]
    middle = sum(bool(str(text).split(">")[1]) for text in both)
    mapped = sum(bool(re.search(r":\d+\]", str(text))) for text in both)
    hashes.update({str(p): digest(p) for p in (seal, overlap, table_path)})
    audit = dict(author_test_sorted_id_sha256=raw_test_hash, shared_test_sorted_id_sha256=shared_hash,
                shared_rows=MATCHED_N, author_split_rows=dict(author_splits),
                shared_input_has_middle_field=int(middle), shared_input_has_atom_maps=int(mapped),
                shared_author_input_differs_from_fingerprint_normalized_text=int((both != matched.rxn.to_numpy()).sum()),
                author_exact_input_overlap={key: {"full_test_rows": int(np.isin(texts, list(value)).sum()),
                                              "matched_test_rows": int(np.isin(both, list(value)).sum())}
                                            for key,value in author_same.items()},
                fingerprint_normalized_reaction_group_overlap=exposure,
                exclusions=dict(rows=AUTHOR_N - MATCHED_N, condition_component_already_in_input=2127, parse_refusal=2))
    return lookup, audit


def exact_mcnemar(a, b):
    n, k = a + b, min(a, b)
    term = total = 1
    for i in range(1,k+1):
        term = term*(n-i+1)//i
        total += term
    return min(Fraction(1),Fraction(2*total, 1 << n))


def decimal_p(value):
    with localcontext() as context:
        context.prec = 24
        return f"{Decimal(value.numerator)/Decimal(value.denominator):.16E}"


def scalar_outputs(runtime, previous, full, hits, lookup):
    old = runtime / "report"
    scores = pd.read_csv(check(old / "matched_scores.csv", previous["outputs_sha256"]["matched_scores.csv"]),
                         float_precision="round_trip")
    pairs = pd.read_csv(check(old / "mcnemar_exact_set.csv", previous["outputs_sha256"]["mcnemar_exact_set.csv"]),
                        float_precision="round_trip")
    require(len(scores) == 11 and set(scores.model) == {"parrot_lm_e",*ARMS}
            and (scores.n_test == MATCHED_N).all(), "Wrong score population")
    output = []
    for row in scores.itertuples():
        result = dict(model=row.model,seed="" if row.model=="parrot_lm_e" else int(row.seed),rows=MATCHED_N,
                      summary="checkpoint" if row.model=="parrot_lm_e" else "seed",
                      **{metric:getattr(row,metric) for metric in METRICS})
        if row.model == "parrot_lm_e":
            result.update(ordered_full_rows=AUTHOR_N,ordered_top1_full=full["top1"],ordered_top3_full=full["top3"],
                          ordered_top1_matched=float(hits[lookup,0].mean()),
                          ordered_top3_matched=float(hits[lookup,:3].any(axis=1).mean()))
        output.append(result)
    for arm in ARMS:
        selected = scores.loc[scores.model.eq(arm)]
        require(set(selected.seed) == set(range(42,47)) and len(selected)==5,"Wrong comparison seeds")
        for name, stats in (("mean",selected[list(METRICS)].mean()),("sample_sd",selected[list(METRICS)].std(ddof=1))):
            output.append(dict(model=arm,seed="",rows=MATCHED_N,summary=name,**stats.to_dict()))
    comparisons = []
    raw = {}
    for r in pairs.itertuples():
        a,b,c,d=(int(getattr(r,key)) for key in OUTCOMES)
        require(a+b+c+d==MATCHED_N and (a+c)/MATCHED_N==r.parrot_top1 and (b+c)/MATCHED_N==r.baseline_top1,
                "Paired scores do not replay")
        p = exact_mcnemar(a,b)
        lg = math.log10(p.numerator) - math.log10(p.denominator)
        require(math.isclose(lg,r.log10_p,abs_tol=1e-8,rel_tol=0),"Independent exact McNemar mismatch")
        raw[r.seed,r.baseline] = p
        comparisons.append(dict(model=r.baseline,seed=r.seed,rows=MATCHED_N,primary=r.seed==42,
                         both_correct=c,only_fingerprint_correct=b,only_parrot_correct=a,neither_correct=d,
                         fingerprint_exact_set_accuracy=r.baseline_top1,parrot_exact_set_accuracy=r.parrot_top1,
                         parrot_minus_fingerprint=(a-b)/MATCHED_N,p_value=decimal_p(p),log10_p=lg))
    require(set(raw) == {(s,a) for s in range(42,47) for a in ARMS}, "Wrong paired test grid")
    order = sorted(ARMS,key=lambda a: raw[42,a])
    adjusted = {}
    best = Fraction(0)
    for factor,arm in zip((2,1),order,strict=True):
        best = max(best,min(Fraction(1),factor*raw[42,arm]))
        adjusted[arm] = best
    for row in comparisons:
        p = adjusted[row["model"]] if row["primary"] else None
        row["p_holm_seed42"] = decimal_p(p) if p is not None else ""
        row["log10_p_holm_seed42"] = math.log10(p.numerator)-math.log10(p.denominator) if p is not None else None
    return pd.DataFrame(output), pd.DataFrame(comparisons)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime",type=Path,default=DEFAULT_RUNTIME)
    opt=cli.parse_args()
    runtime=opt.runtime
    request = git_blob(REPO, REQUEST, HERE.relative_to(REPO) / "REQUEST.md")
    native, previous, hits, positions, texts, full, files = replay(runtime)
    hashes = {str(request):digest(request),**previous["input_sha256"]}
    lookup, audit = row_audit(runtime, previous, positions, texts, hashes)
    scores, comparisons = scalar_outputs(runtime, previous, full, hits, lookup)
    OUT.mkdir(parents=True,exist_ok=True)
    scores.to_csv(OUT/"condition_scores.csv",index=False)
    comparisons.to_csv(OUT/"paired_exact_set.csv",index=False)
    p = scores.loc[scores.model.eq("parrot_lm_e")].iloc[0]
    note = (
        "# Published Parrot-LM-E on the matched USPTO-Condition test\n\n"
        f"The authors’ enhanced USPTO-Condition Parrot-LM-E checkpoint reproduced {full['top1']:.4%} ordered "
        f"top-1 on {AUTHOR_N:,} reactions, within 0.018 percentage points of the published 26.91% and inside "
        f"the one-point gate. On the {MATCHED_N:,} shared rows, its exact-set accuracy was {p.exact_set_accuracy:.4%}. "
        "The replay used the original batch size, positional behaviour and beam-search functions through a "
        "Torch compatibility adapter with eager BERT. The upstream legacy CLI and credential isolation remain "
        "unverified. Parrot used the author test input strings as released. "
        f"Relative to those strings, SynRFP canonicalized and sorted molecular components, changing the input "
        f"text on {audit['shared_author_input_differs_from_fingerprint_normalized_text']:,} shared rows. "
        f"The author input contained a nonempty middle field on {audit['shared_input_has_middle_field']:,} "
        f"shared rows and atom maps on {audit['shared_input_has_atom_maps']:,}. "
        f"Of the shared test rows, {audit['author_exact_input_overlap']['train']['matched_test_rows']:,} "
        f"raw input strings also occur in the augmentation training CSV and "
        f"{audit['author_exact_input_overlap']['val']['matched_test_rows']:,} in its validation partition. "
        f"SynRFP’s normalized reaction-group overlap was {audit['fingerprint_normalized_reaction_group_overlap'][0]['train']:,} "
        f"with fit rows and {audit['fingerprint_normalized_reaction_group_overlap'][0]['validation']:,} "
        "with validation rows in the first seed. The provenance gives all five seeds and records the unchecked "
        "pretraining overlap. Seed 42 supplies the two reported Holm-corrected McNemar tests.\n"
    )
    (OUT/"parrot_published_note.md").write_text(note)
    author_repo = RUNS / "specialist_references_v1/vendor/Parrot"
    native_script = git_blob(author_repo, native["author_revision"], Path("test_parrot_model.py"))
    native_cfg = git_blob(author_repo, native["author_revision"], Path("configs/config_uspto_condition_aug_n5_lr_low.yaml"))
    hashes.update({str(path):digest(path) for path in (native_script,native_cfg,runtime/"input_receipt.json",
        runtime/"author_replay.json",runtime/"report/COMPLETE.json",runtime/"compare109.py",runtime/"replay109.py")})
    provenance = dict(
        request_commit=REQUEST, previous_releases={"request85":REQUEST85,"request93":REQUEST93},
        author_repository="https://github.com/wangxr0526/Parrot",
        paper="https://pmc.ncbi.nlm.nih.gov/articles/PMC10578430/#tbl1",
        checkpoint_download="https://drive.google.com/file/d/1gFV2KdVKaLCTeb3nrzopyYHXbM0G_cr_/view",
        chosen_checkpoint="Parrot_train_in_USPTO_Condition_enhance (Parrot-LM-E)",
        author_config=native_cfg.name, source_files_sha256={name:digest(path) for name,path in files.items()},
        loaded_files=native, input_sha256=hashes, input_comparison=audit,
        published_top1=EXPECTED, replay_tolerance=TOLERANCE, author_ordered_accuracy=full, replay_passed=True,
        inference_runs=1, production_gpu_shards=2, replay_shard_receipts=previous["published_replay"]["shard_receipts"],
        fitting_runs=0, refitting_runs=0, rescored_models=10, scoring_software=previous["software"],
        author_script_execution="The authors' beam search and causal mask methods ran unchanged within a local "
            "inference harness with a modern library stack. The legacy upstream CLI remains unverified. "
            "The model retained its original positional behaviour and inference settings.",
        loading_security="Fresh local checkpoint extraction and hash validation before loading. "
            "PyTorch weights_only=True and a primitive-only dataset label unpickler. "
            "An isolated dependency directory and offline Hugging Face mode were used. "
            "Credential isolation was not independently verified during the saved run.",
        pretraining_overlap="Exact test input duplication was audited in the available author supervised corpus. "
            "The historical pretraining exposure was not verified.",
        holm_family="Two exact McNemar comparisons at native seed 42. Seeds 43–46 are supporting raw tests.",
    )
    write(OUT/"provenance.json",provenance)
    names=("condition_scores.csv","paired_exact_set.csv","provenance.json","parrot_published_note.md")
    write(OUT/"COMPLETE.json",dict(status="complete",request_commit=REQUEST,inference_runs=1,new_inference_runs=0,
         fitted_models=0,replayed_fingerprint_models=10,parrot_original_rows=AUTHOR_N,matched_rows=MATCHED_N,
         published_top1=EXPECTED,replayed_top1=full["top1"],replay_passed=True,seed42_holm_tests=2,
         runner_sha256=digest(__file__),outputs_sha256={name:digest(OUT/name) for name in names}))
    print(note)


if __name__ == "__main__":
    main()
