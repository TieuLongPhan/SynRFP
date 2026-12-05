"""Wait for both prerequisite publications, then run and publish Request 103."""

import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Thread
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPERIMENT = HERE.relative_to(REPO)
RESULTS = EXPERIMENT / "publication_metadata"
BRANCH = "exp/103-side-sketches"
REQUEST = "53fe99af70860227f377e5c37ad27a6789cadd0b"
R101 = Path.home() / ".local/share/synrfp-runs/request101_review_controls_v1"
R102 = Path("/var/tmp/synrfp-labhhc4-storage/runs/request102b_external_amended_v2")
GIB = 1024**3
RESERVE = 40 * GIB


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run(*command, capture=False, env=None):
    value = subprocess.run(command, cwd=REPO, check=True, text=True, capture_output=capture, env=env)
    return value.stdout.strip() if capture else None


def git(*command):
    return run("git", *command, capture=True)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def remote_commit(ref):
    return git("ls-remote", "--exit-code", "origin", ref).split()[0]


def verify_prior(classification_only=False):
    p101, p102 = R101 / "comparator_publication_heads.txt", R102 / "A_PUBLISHED.json"
    if not p101.exists() or (not classification_only and not p102.exists()):
        return None
    head101 = dict(line.split() for line in p101.read_text().splitlines())["exp/101-review-controls"]
    prior = {
        "101G": ("refs/heads/exp/101-review-controls", head101, p101,
                 "Experiments/101_review_controls/publication_metadata/review_controls_v1/COMPLETE.json"),
    }
    if not classification_only:
        prior["102A"] = ("refs/heads/exp/102b-frozen-results", read(p102)["result_commit"], p102,
                         "Experiments/102_frozen_selection/publication_metadata/frozen_results_v1/A/COMPLETE.json")
    verified = {}
    for scope, (ref, head, receipt, marker) in prior.items():
        remote = remote_commit(ref)
        if remote != head:
            git("fetch", "origin", ref)
            git("merge-base", "--is-ancestor", head, remote)
        proof = json.loads(git("show", f"{head}:{marker}"))
        if scope == "101G":
            complete = proof.get("status") == "complete" and "G" in proof.get("parts", [])
        else:
            complete = (proof.get("primary_fits") == 2400 and proof.get("sensitivity_fits") == 1500 and
                        proof.get("source_commit") == "a8c9cb543a990ce1964f1074b087db9306af87dc")
        require(complete, f"{scope} paper-facing receipt is incomplete")
        verified[scope] = dict(ref=ref, commit=head, receipt_sha256=sha(receipt))
    return verified


def wait_prior(runtime, worker, classification_only=False):
    marker = runtime / ("CLASSIFICATION_ADMITTED.json" if classification_only else "ADMITTED.json")
    if marker.is_file():
        stored = read(marker)
        require(stored["worker_commit"] == worker and stored["request_commit"] == REQUEST,
                "Runtime already binds a different execution commit")
        return
    while True:
        try:
            prior = verify_prior(classification_only)
        except subprocess.CalledProcessError as e:
            print(f"Prerequisite verification will retry after Git returned {e.returncode}", flush=True)
            prior = None
        if prior:
            record = dict(request_commit=REQUEST, worker_commit=worker, prerequisites=prior)
            if classification_only:
                record.update(dispatch="user_authorized_classification_overlap", cpu_during_overlap=3,
                              scope="classification")
            write(marker, record)
            print("Verified Request 101G for concurrent classification" if classification_only
                  else "Verified both prerequisite remote publications", flush=True)
            return
        print("Waiting for Request 101G publication" if classification_only
              else "Waiting for Request 101G and Request 102A publication receipts", flush=True)
        time.sleep(120)


def storage_wait(path, allowance, window=120):
    while True:
        free = shutil.disk_usage(path).free
        if free >= RESERVE + allowance:
            return
        print(f"Waiting for storage on {path}. Free {free/GIB:.2f} GiB; this stage needs "
              f"{(RESERVE+allowance)/GIB:.2f} GiB including the 40 GiB reserve.", flush=True)
        time.sleep(window)


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("Workstation memory status unavailable")


def execute_stage(args, runner, initial_allowance, env, overlap=False, runner_arguments=()):
    allowance = initial_allowance
    while True:
        storage_wait(args.runtime, allowance)
        while available_memory() < 65 * GIB:
            print("Waiting for at least 65 GiB available host memory", flush=True)
            time.sleep(120)
        if args.unit:
            quota = 3 if overlap and not (args.runtime / "ADMITTED.json").is_file() else args.jobs
            run("systemctl", "--user", "set-property", "--runtime", args.unit, f"CPUQuota={quota * 100}%")
        command = [sys.executable, "-u", str(HERE / runner), "--out", str(args.runtime), "--jobs", str(args.jobs),
                   *runner_arguments]
        problem = None
        with subprocess.Popen(command, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                print(line.rstrip(), flush=True)
                required = re.search(r"Working filesystem requires 40 GiB reserve plus ([0-9.]+) GiB", line)
                if required:
                    problem = int((float(required[1]) + .125) * GIB)
                elif "Insufficient space above 40 GiB reserve" in line or "Insufficient storage above 40 GiB" in line:
                    problem = max(GIB // 2, shutil.disk_usage(args.runtime).free - RESERVE + GIB // 4)
            result = process.wait()
        if args.unit:
            run("systemctl", "--user", "set-property", "--runtime", args.unit, "CPUQuota=100%")
        if result == 0:
            return
        if problem is None:
            raise subprocess.CalledProcessError(result, command)
        allowance = problem
        print(f"{runner} preserved its finished artifacts and will resume when storage is available.", flush=True)


def publish(runtime):
    run(sys.executable, str(HERE / "publish.py"), "--runtime", str(runtime), "--out", str(REPO / RESULTS))
    paths = [str(RESULTS / name) for name in ("cells.csv", "replay.csv", "datasets.csv", "families.csv", "note.md",
                                             "STATUS.json", "COMPLETE.json") if (REPO / RESULTS / name).is_file()]
    require(not git("diff", "--cached", "--name-only"), "Unrelated staged paths in result checkout")
    git("add", "--", *paths)
    git("diff", "--cached", "--check")
    if git("diff", "--cached", "--name-only"):
        stage = read(REPO / RESULTS / "STATUS.json")
        description = "complete results" if stage["status"] == "complete" else ", ".join(stage["completed"])
        git("commit", "-m", f"Publish Request 103 {description}")
    head = git("rev-parse", "HEAD")
    ref = f"refs/heads/{BRANCH}"
    for retry in range(5):
        try:
            git("push", "origin", f"HEAD:{ref}")
            require(remote_commit(ref) == head, "Remote Request 103 publication does not match")
            write(runtime / "PUBLISHED.json", dict(commit=head, completed=read(REPO / RESULTS / "STATUS.json")["completed"]))
            print(f"Pushed Request 103 results at {head}", flush=True)
            return
        except subprocess.CalledProcessError:
            if retry == 4:
                raise
            time.sleep(30)


def stage(args, runner, family, allowance, overlap=False):
    runtime = args.runtime
    if not (runtime / family / "COMPLETE.json").is_file():
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO),
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        paths = [runtime / family]
        runner_arguments = ()
        if runner == "run_barriers.py":
            paths.append(runtime / "barrier_local/models" / family)
            runner_arguments = ("--family", family)
        retained = sum(path.stat().st_size for folder in paths for path in folder.rglob("*")
                       if path.is_file() and path.suffix in {".pt", ".npy", ".npz"})
        execute_stage(args, runner, max(GIB // 4, allowance - retained), env, overlap, runner_arguments)
    publish(runtime)


def promote_after_prior(args, worker):
    wait_prior(args.runtime, worker)
    run("systemctl", "--user", "set-property", "--runtime", args.unit, f"CPUQuota={args.jobs * 100}%")
    print(f"External evaluation published. Raised Request 103 to {args.jobs} CPU equivalents.", flush=True)


def queued_stages(args, worker):
    runtime = args.runtime
    classification = ("run_classification.py", "classification", 1900 * 1024**2)
    if args.overlap_classification:
        wait_prior(runtime, worker, classification_only=True)
        # A daemon thread can wait through Request 102 without serializing the classifier.
        waiter = Thread(target=promote_after_prior, args=(args, worker), daemon=True)
        waiter.start()
        stage(args, *classification, overlap=True)
        waiter.join()
        wait_prior(runtime, worker)
    else:
        wait_prior(runtime, worker)
        stage(args, *classification)
    stage(args, "run_yield.py", "yield", 1100 * 1024**2)
    stage(args, "run_barriers.py", "barriers_grouped", 803 * 1024**2)
    stage(args, "run_barriers.py", "barriers_random", 1575 * 1024**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--unit")
    parser.add_argument("--overlap-classification", action="store_true")
    parser.add_argument("--resume-from-worker", help="Retain a prior fit admission when updating publication code")
    args = parser.parse_args()
    require(1 <= args.jobs <= 26, "Use at most 26 CPU workers within the combined workstation cap")
    require(not args.overlap_classification or args.unit, "Concurrent classification requires a capped service")
    require(git("branch", "--show-current") == BRANCH, "Request 103 needs its isolated result branch")
    args.runtime.mkdir(parents=True, exist_ok=True)
    with (args.runtime / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        revision = git("log", "-1", "--format=%H", "--", str(EXPERIMENT / "coordinate.py"))
        worker = revision
        if args.resume_from_worker:
            worker = git("rev-parse", f"{args.resume_from_worker}^{{commit}}")
            git("merge-base", "--is-ancestor", worker, revision)
            for path in ("ADMITTED.json", "CLASSIFICATION_ADMITTED.json"):
                marker = args.runtime / path
                if path == "ADMITTED.json" or marker.is_file():
                    require(read(marker)["worker_commit"] == worker, f"Different scientific admission: {path}")
        git("merge-base", "--is-ancestor", REQUEST, worker)
        for path in ("coordinate.py", "publish.py"):
            require(git("show", f"{revision}:{EXPERIMENT / path}") == (HERE / path).read_text().strip(),
                    f"Uncommitted publication bytes for {path}")
        for path in ("run_classification.py", "run_yield.py", "run_barriers.py"):
            require(git("show", f"{worker}:{EXPERIMENT / path}") == (HERE / path).read_text().strip(),
                    f"Changed scientific worker bytes for {path}")
        queued_stages(args, worker)


if __name__ == "__main__":
    main()
