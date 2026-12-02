"""Fill distant pending MLP cells with identical native fits after kNN releases CPU."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import os
from pathlib import Path
from random import Random
from time import monotonic

from encode96 import ARMS, CONFIG, MODES, REQUEST, check, checked, read, sha, write_json
from fit96 import MLP, PARENT, STATE, prepare, result_path, run_job

# A 20-worker queue can have at most 20 executing and 21 enqueued cells
# past its completed count. A further 39 cells reserve time for publication.
QUEUE_MARGIN = 80


def native_weight(folder, job):
    dataset, arm, mode, repeat, fold = job
    return folder / "request94_mlp/fits" / f"{dataset}__{arm}" / CONFIG / mode / f"r{repeat}_f{fold}/best.pt"


def safe(main, index):
    count = sum(1 for _ in (main / "results").glob("*/*/*/*/result.json"))
    return index >= count + QUEUE_MARGIN


def publish(main, stage, job, index, binding):
    source = result_path(stage, job)
    target = result_path(main, job)
    destination_weight = native_weight(main, job)
    if target.parent.exists() or destination_weight.parent.exists() or not safe(main, index):
        return False
    result = read(source)
    check(result["job"] == list(job) and result["plan_sha256"] == binding and result["learner"] == "mlp",
          "Incorrect assist cell")
    source_weight = checked(native_weight(stage, job), result["weights_sha256"])
    checked(source.with_name("predictions.npz"), result["predictions_sha256"])
    destination_weight.parent.parent.mkdir(parents=True, exist_ok=True)
    target.parent.parent.mkdir(parents=True, exist_ok=True)
    os.rename(source_weight.parent, destination_weight.parent)
    os.rename(source.parent, target.parent)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--jobs", required=True, type=int)
    args = p.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Assist lane requires hidden CUDA")
    start = monotonic()
    root = args.root
    primary = root / "mlp"
    stage = root / "mlp_assist"
    plan_path = primary / "FIT_PLAN.json"
    binding, plan = sha(plan_path), read(plan_path)
    args.learner = "mlp"
    endpoints, features = prepare(args)
    check(plan["request_commit"] == REQUEST and plan["encoding_sha256"] == features and
          plan["threads"] == 1 and plan["driver_sha256"] == sha(Path(__file__).with_name("fit96.py")) and
          plan["request94_fit_sha256"] == sha(PARENT) and plan["mlp_params"] == MLP.PARAMS,
          "Assist lane must use the same immutable MLP plan")
    STATE.update(root=stage, plan_hash=binding, endpoints=endpoints, learner="mlp", threads=1)
    MLP.STATE.update(root=stage / "request94_mlp", plan_hash=binding, endpoints=endpoints)
    jobs = [(d, arm, mode, rep, fold) for d, arms in ARMS.items() for arm, mode, rep, fold
            in product(arms, MODES, range(5), range(5))]
    Random(96).shuffle(jobs)
    candidates = iter(reversed(list(enumerate(jobs))[-30:]))
    imported, kept = [], []
    active = {}

    def submit(executor):
        for index, job in candidates:
            if not safe(primary, index):
                break
            if not result_path(primary, job).exists():
                active[executor.submit(run_job, job)] = (index, job)
                return

    with ProcessPoolExecutor(max_workers=args.jobs, initializer=MLP.init_worker) as pool:
        for _ in range(args.jobs):
            submit(pool)
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                index, job = active.pop(future)
                future.result()
                copied = publish(primary, stage, job, index, binding)
                (imported if copied else kept).append(list(job))
                print("Assist cell", job, "published" if copied else "retained in private staging", flush=True)
                write_json(root / "MLP_ASSIST_PROGRESS.json", dict(imported=imported, retained_in_stage=kept,
                           primary_plan_sha256=binding, elapsed=monotonic()-start))
                submit(pool)
    write_json(root / "MLP_ASSIST_COMPLETE.json", dict(imported=imported, retained_in_stage=kept,
               primary_plan_sha256=binding, elapsed=monotonic()-start))


if __name__ == "__main__":
    main()
