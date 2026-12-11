"""Dispatch the approved V3 jobs across available L4s, with one GPU per controller."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

INTERRUPTED = {"cifar100-seed1-B", "cifar100-seed1-D"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if exclusive:
            os.link(temp, path)
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def key(job):
    task, seed, arm = job
    return f"{task}-seed{seed}-{arm}"


def jobs_for(protocol):
    if set(protocol["tasks"]) != {"covertype", "cifar100", "sst2"} or set(protocol["arms"]) != set("ABCD"):
        raise ValueError("Expected the approved three-task A–D protocol")
    jobs = []
    for i, seed in enumerate(protocol["seeds"]):
        order = [
            ("covertype", "A"), ("covertype", "C"), ("cifar100", "A"), ("cifar100", "C"),
            ("sst2", "A"), ("sst2", "C"), ("covertype", "D"), ("cifar100", "B"),
            ("cifar100", "D"), ("covertype", "B"), ("sst2", "B"), ("sst2", "D"),
        ] if i == 0 else [
            (task, arm)
            for arm in ("CADB" if i % 2 else "DBCA")
            for task in ("cifar100", "covertype", "sst2")
        ]
        jobs.extend((task, seed, arm) for task, arm in order)
    if len(set(jobs)) != len(jobs):
        raise ValueError("Repeated job in protocol")
    return jobs


def smi(query):
    result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                            check=True, text=True, capture_output=True, timeout=10)
    return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))


def discover(spec):
    available = {int(index): uuid for index, name, uuid in smi("--query-gpu=index,name,uuid")
                 if name.strip() == "NVIDIA L4"}
    if spec == "auto":
        ids = sorted(available)
    else:
        ids = [int(s) for s in spec.split(",")]
    if not ids or len(set(ids)) != len(ids) or set(ids) - set(available):
        raise ValueError(f"Need distinct visible L4 indices. Available L4s: {sorted(available)}")
    return {gpu: available[gpu] for gpu in ids}


def locked(path):
    if not path.is_file():
        return False
    with path.open("r") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def physical_busy(root, devices):
    rows = smi("--query-compute-apps=gpu_uuid,pid")
    compute_uuids = {row[0] for row in rows if row}
    return {g for g, uuid in devices.items()
            if uuid in compute_uuids or locked(root / "locks" / f"gpu-{g}.lock")}


def run_dir(root, job):
    task, seed, arm = job
    return root / "runs" / task / f"seed-{seed}" / arm


def complete(root, job):
    summary = run_dir(root, job) / "summary.json"
    return summary.exists() and read(summary).get("completed") is True


def permit_path(sup, name):
    return sup / "resume-ready" / f"{name}.json"


def admit(args):
    root = args.out.resolve()
    sup = root / "supervision"
    name = args.admit
    if name not in INTERRUPTED or not args.repair_receipt:
        raise ValueError("Admission requires one named interrupted CIFAR job and its repair receipt")
    repair = args.repair_receipt.resolve()
    relative = repair.relative_to(root)
    rec = sup / f"{name}.json"
    previous = read(rec)
    job = (previous["task"], previous["seed"], previous["arm"])
    if (key(job) != name or previous["status"] == "completed" or complete(root, job)
            or previous.get("resize_dispatch") or not repair.is_file()
            or not (root / "provenance/resize-stop/verified-idle.json").is_file()):
        raise ValueError("Job is not an original interrupted claim with recovery evidence")
    manifest = read(run_dir(root, job) / "manifest.json")
    data = {"job": name, "recorded": utc(), "claim_sha256": sha(rec),
            "repair_receipt": str(relative), "repair_sha256": sha(repair),
            "gpu": manifest["physical_gpu"]}
    write(permit_path(sup, name), data, exclusive=True)
    print(json.dumps(data), flush=True)


def state(root, jobs):
    """Classify saved evidence; no stale or partial job is automatically replayed."""
    sup = root / "supervision"
    pending, running, done, blocked = [], {}, [], {}
    for job in jobs:
        name = key(job)
        path = sup / f"{name}.json"
        if not path.is_file():
            if complete(root, job):
                done.append(job)
            elif run_dir(root, job).exists() or (sup / f"{name}.log").exists():
                blocked[name] = "unclaimed run artifacts require review"
            else:
                pending.append((job, None))
            continue
        rec = read(path)
        if (rec.get("task"), rec.get("seed"), rec.get("arm")) != job:
            blocked[name] = "supervisor identity mismatch"
        elif rec["status"] == "completed":
            if complete(root, job):
                done.append(job)
            else:
                blocked[name] = "completed claim lacks completed summary"
        elif name in INTERRUPTED and not rec.get("resize_dispatch") and rec["status"] in {
            "running", "needs_review", "interrupted", "stopped"
        }:
            permit = permit_path(sup, name)
            if not permit.is_file():
                blocked[name] = "awaiting resize recovery"
                continue
            allowed = read(permit)
            repair = root / allowed["repair_receipt"]
            if (allowed["job"] == name and sha(path) == allowed["claim_sha256"]
                    and repair.is_file() and sha(repair) == allowed["repair_sha256"]):
                pending.append((job, allowed))
            else:
                blocked[name] = "recovery authorization no longer matches evidence"
        elif rec["status"] in {"running", "launching"}:
            pid = rec.get("pid")
            if pid and not Path(f"/proc/{pid}").is_dir():
                # The wrapper may finish writing the result shortly after its child exits.
                blocked[name] = "claimed worker exited; check supervisor and summary"
            else:
                gpu = rec["gpu"]
                if gpu in running:
                    raise RuntimeError(f"Overlapping supervisor reservations on GPU {gpu}")
                running[gpu] = name
        elif rec["status"] == "needs_review" and job[2] in {"B", "D"}:
            import v3_adaptive_readmit
            try:
                approval = v3_adaptive_readmit.inspect(root, job, rec, sha(path))
            except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
                blocked[name] = f"planner recovery held: {error}"
                continue
            if approval is not None:
                pending.append((job, approval))
            else:
                blocked[name] = "needs_review"
        else:
            blocked[name] = rec["status"]
    return pending, running, done, blocked


def choose(pending, gpu):
    for j, (job, permit) in enumerate(pending):
        if permit is not None and permit["gpu"] == gpu:
            return pending.pop(j)
    for j, (job, permit) in enumerate(pending):
        if permit is None:
            return pending.pop(j)
    return None


def start(args, root, job, gpu, permit):
    sup = root / "supervision"
    name = key(job)
    path = sup / f"{name}.json"
    planner = permit is not None and permit.get("kind") == "planner-correction"
    if permit:
        archive = sup / "resize-history" / name
        if planner:
            archive = sup / "planner-recovery" / name / f"round-{permit['round']:04d}"
        archive.mkdir(parents=True, exist_ok=True)
        old = archive / "prior-supervisor.json"
        if not old.exists():
            with old.open("xb") as dest:
                dest.write(path.read_bytes())
        if sha(path) != permit["claim_sha256"] or sha(old) != permit["claim_sha256"]:
            raise RuntimeError(f"Prior claim for {name} changed during admission")
    if planner:
        proof = archive / "resume.json"
        if not proof.exists():
            write(proof, permit, exclusive=True)
        if read(proof) != permit:
            raise RuntimeError("Planner correction changed during admission")
        log = sup / f"{name}.corrected-round-{permit['round']:04d}.log"
    else:
        log = sup / (f"{name}.resize-1.log" if permit else f"{name}.log")
    receipt = {"status": "launching", "started": utc(), "task": job[0], "seed": job[1],
               "arm": job[2], "gpu": gpu, "log": log.name, "resize_dispatch": True}
    if planner:
        receipt.update(planner_correction=str(proof.relative_to(root)), corrected_round=permit["round"])
    elif permit:
        receipt.update(recovery_permit=str(permit_path(sup, name).relative_to(root)))
    with log.open("x") as stream:
        write(path, receipt, exclusive=permit is None)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
               "--task", job[0], "--seed", str(job[1]), "--arm", job[2], "--gpu", str(gpu),
               "--protocol", str(args.protocol.resolve()), "--out", str(root),
               "--env-file", str(args.env_file.resolve()), "--execute"]
        try:
            # The child owns its terminal receipt, including across scheduler restarts.
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                       start_new_session=True)
        except OSError as error:
            receipt.update(status="needs_review", finished=utc(), error=str(error))
            write(path, receipt)
            raise
    print(f"{utc()} dispatch {name} GPU {gpu} wrapper PID {process.pid}", flush=True)
    return process


def worker(args):
    if not args.execute or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise ValueError("Worker must start with exactly its assigned GPU visible")
    root = args.out.resolve()
    job = (args.task, args.seed, args.arm)
    path = root / "supervision" / f"{key(job)}.json"
    # Serialize startup before touching the existing exclusive controller locks.
    with (root / "supervision" / f"{key(job)}.dispatch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = read(path)
        if (receipt["status"] != "launching" or not receipt.get("resize_dispatch")
                or receipt["gpu"] != args.gpu or complete(root, job)):
            raise RuntimeError("Missing live launch claim or job already completed")
        receipt.update(status="running", pid=os.getpid())
        write(path, receipt)
        try:
            from rsi_ml.v3_controller import run
            if receipt.get("planner_correction"):
                import v3_adaptive_readmit
                proof = root / receipt["planner_correction"]
                previous = proof.parent / "prior-supervisor.json"
                verified = v3_adaptive_readmit.inspect(root, job, read(previous), sha(previous))
                if verified is None or verified != read(proof) or verified["gpu"] != args.gpu:
                    raise RuntimeError("Settled correction or previous training evidence changed")
            if receipt.get("recovery_permit"):
                if key(job) not in INTERRUPTED:
                    raise RuntimeError("Unexpected resize recovery job")
                permit = read(permit_path(root / "supervision", key(job)))
                recovery = root / "provenance" / "resize-recovery" / args.arm / "authorized.json"
                if (permit["job"] != key(job) or permit["gpu"] != args.gpu
                        or (root / permit["repair_receipt"]).resolve() != recovery.resolve()
                        or sha(recovery) != permit["repair_sha256"]):
                    raise RuntimeError("Resize recovery evidence or GPU assignment changed")
                authorization = read(recovery)
                helper = Path(__file__).with_name("v3_resize_recover.py")
                if (authorization["action"] != "recover-cifar-stage-before-controller"
                        or authorization["job"] != key(job) or authorization["arm"] != args.arm
                        or authorization["script_sha256"] != sha(helper)):
                    raise RuntimeError("Resize recovery implementation or claim mismatch")
                import v3_resize_recover
                v3_resize_recover.execute(root, args.arm)
            args.plan_only = False
            result = run(args)
            if not result.get("completed") or not complete(root, job):
                raise RuntimeError("Controller exited without a completed run summary")
        except BaseException:
            receipt.update(status="needs_review", exit_code=1, finished=utc())
            write(path, receipt)
            traceback.print_exc()
            return 1
        receipt.update(status="completed", exit_code=0, finished=utc())
        write(path, receipt)
        return 0


def schedule(args):
    root = args.out.resolve()
    sup = root / "supervision"
    jobs = jobs_for(read(args.protocol))
    if not args.execute:
        pending, running, done, blocked = state(root, jobs)
        print(json.dumps({"ordered_pending": [key(j) for j, _ in pending], "running": running,
                          "completed": [key(j) for j in done], "blocked": blocked}, indent=2))
        return 0
    if sys.platform != "linux" or read(args.protocol) != read(root / "protocol.json"):
        raise ValueError("Execution requires Linux and the frozen on-disk protocol")
    devices = discover(args.gpus)
    sup.mkdir(parents=True, exist_ok=True)
    with (sup / "scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = []
        while True:
            children = [proc for proc in children if proc.poll() is None]
            pending, running, done, blocked = state(root, jobs)
            free = shutil.disk_usage(root).free / 2**30
            hold = (root / "HOLD_NEW_JOBS").exists() or free < 20
            if pending and not hold:
                try:
                    busy = physical_busy(root, devices)
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"{utc()} GPU inventory unavailable: {error}", flush=True)
                    busy = set(devices)
                for gpu in devices:
                    if gpu in running or gpu in busy:
                        continue
                    candidate = choose(pending, gpu)
                    if candidate:
                        job, permit = candidate
                        children.append(start(args, root, job, gpu, permit))
                        running[gpu] = key(job)
            write(sup / "monitor.json", {"updated": utc(), "gpus": list(devices),
                  "gpu_uuids": devices, "pending": len(pending), "running": running,
                  "completed": len(done), "blocked": blocked, "disk_free_gib": free,
                  "holding_new_jobs": hold})
            if len(done) == len(jobs):
                write(sup / "outcome.json", {"finished": utc(), "completed": len(done),
                                             "expected": len(jobs), "all_complete": True})
                return 0
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--admit", choices=sorted(INTERRUPTED))
    parser.add_argument("--repair-receipt", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=list("ABCD"), help=argparse.SUPPRESS)
    parser.add_argument("--gpu", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.admit:
        admit(args)
        return 0
    if not args.protocol or (args.execute and not args.env_file):
        parser.error("Supply --protocol, and --env-file when executing")
    return worker(args) if args.worker else schedule(args)


if __name__ == "__main__":
    sys.exit(main())
