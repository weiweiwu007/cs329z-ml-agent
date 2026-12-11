"""Run the frozen three-task protocol with at most one independent search per L4."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    out = root / "supervision"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "scheduler.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads(args.protocol.read_text())
    tasks = ["sst2", "cifar100", "covertype"]
    assert set(protocol["tasks"]) == set(tasks)
    seeds = protocol["seeds"]
    # Begin the longest task alongside short jobs. Vary arm order between seeds.
    orders = ["BDAC", "CADB", "DBCA"]
    jobs = [(t,s,a) for i,s in enumerate(seeds) for a in orders[i % 3] for t in tasks]
    key = lambda j: f"{j[0]}-seed{j[1]}-{j[2]}"
    # On scheduler recovery, consume all terminal receipts, and preserve unresolved claims.
    todo = []
    for j in jobs:
        p = out / (key(j) + ".json")
        if not p.exists():
            todo.append(j)
    active = {}
    while todo or active:
        for gpu, (p, fh, job, receipt) in list(active.items()):
            ret = p.poll()
            if ret is None:
                continue
            fh.close()
            summary = root / "runs" / job[0] / f"seed-{job[1]}" / job[2] / "summary.json"
            completed = ret == 0 and summary.is_file() and json.loads(summary.read_text())["completed"]
            receipt.update(status="completed" if completed else "needs_review",
                           exit_code=ret, finished=utc())
            save(out / (key(job) + ".json"), receipt)
            del active[gpu]
        free = shutil.disk_usage(root).free / 2**30
        hold = (root / "HOLD_NEW_JOBS").exists() or free < 20
        for gpu in (0,1):
            if hold or not todo or gpu in active:
                continue
            j = todo.pop(0)
            t,s,a = j
            fh = (out / (key(j) + ".log")).open("x")
            args2 = [sys.executable, "-u", "-m", "rsi_ml.v3_controller",
                     "--protocol", str(args.protocol), "--out", str(root), "--task", t,
                     "--seed", str(s), "--arm", a, "--gpu", str(gpu),
                     "--env-file", str(args.env_file), "--execute"]
            receipt = {"status":"launching","started":utc(),"gpu":gpu,"task":t,"seed":s,"arm":a}
            save(out / (key(j) + ".json"), receipt)
            p = subprocess.Popen(args2, stdout=fh, stderr=subprocess.STDOUT,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES":str(gpu)})
            receipt.update(status="running", pid=p.pid)
            save(out / (key(j) + ".json"), receipt)
            active[gpu]=(p,fh,j,receipt)
        save(out / "monitor.json", {"updated":utc(), "pending":len(todo),
             "running":{str(g):key(d[2]) for g,d in active.items()}, "disk_free_gib":free,
             "holding_new_jobs":hold})
        if todo or active:
            time.sleep(5)
    metrics = [json.loads((out / (key(j)+".json")).read_text())["status"] for j in jobs]
    save(out / "outcome.json", {"finished":utc(),"completed":metrics.count("completed"),
                               "expected":len(jobs),"all_complete":all(v=="completed" for v in metrics)})


if __name__ == "__main__":
    main()
