"""Audit planner repairs. --apply adds eligible, explicitly approved CPU-only recoveries."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import v3_planner_amendment as repair

HELPER_HASH = "caaf9e5c74abb17a3b471b42041b8b717b91c99345a5e6c7bcdcbf9f13dd9c39"


def now():
    return datetime.now(UTC).isoformat()


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temp.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def exhausted_batches(root):
    for scope, pattern in (
        ("fixed", "plans/*/seed-*/round-*/response-2.json"),
        ("adaptive", "runs/*/seed-*/[BD]/planning/round-*/response-2.json"),
    ):
        for path in sorted(root.glob(pattern)):
            batch = path.parent
            initial = [batch / f"response-{idx}.json" for idx in range(3)]
            if not all(p.is_file() and repair.read(p)["status"] == "invalid" for p in initial):
                continue
            parts = path.relative_to(root).parts
            yield (
                parts[1],
                int(parts[2].split("-")[1]),
                "fixed" if scope == "fixed" else parts[3],
                int(batch.name.split("-")[1]),
                batch,
            )


def account(batch):
    rows = []
    for i in (3, 4):
        request, reply = batch / f"request-{i}.json", batch / f"response-{i}.json"
        if not request.exists() and not reply.exists():
            continue
        if not reply.exists() or not request.exists():
            rows.append(
                {
                    "attempt": i + 1,
                    "status": "unsettled_receipt",
                    "cost_usd": None,
                    "seconds": None,
                    "tokens_in": None,
                    "tokens_out": None,
                }
            )
            continue
        request_data, result = repair.read(request), repair.read(reply)
        before, after = result["usage_before"], result["usage_after"]
        dollars = None
        if after["cost_usd"] is not None and (
            before["cost_usd"] is not None or before["calls"] == 0
        ):
            dollars = float(Decimal(str(after["cost_usd"])) - Decimal(str(before["cost_usd"] or 0)))
        seconds = (
            datetime.fromisoformat(result["timestamp"])
            - datetime.fromisoformat(request_data["timestamp"])
        ).total_seconds()
        known = before["tokens_known"] and after["tokens_known"]
        rows.append(
            {
                "attempt": i + 1,
                "status": result["status"],
                "cost_usd": dollars,
                "seconds": seconds,
                "logical_calls": after["calls"] - before["calls"],
                "transient_retries": after["transient_retries"] - before["transient_retries"],
                "tokens_in": after["input_tokens"] - before["input_tokens"] if known else None,
                "tokens_out": after["output_tokens"] - before["output_tokens"] if known else None,
                "error": result.get("error"),
            }
        )
    return rows


def summarize(root):
    rows = []
    for task, seed, planner, r, batch in exhausted_batches(root):
        extras = account(batch)
        if any(x["status"] == "unsettled_receipt" for x in extras):
            state = "unsettled_do_not_retry"
        elif any(x["status"] == "paused" for x in extras):
            state = "provider_or_budget_hold"
        elif (batch / "accepted.json").exists():
            state = "repaired"
        elif any(x["status"] == "accepted" for x in extras):
            state = "recover_accepted_journal"
        elif len(extras) == 2:
            state = "five_invalid_halt"
        else:
            state = "eligible" if not extras else "one_correction_left"
        rows.append(
            {
                "task": task,
                "seed": seed,
                "planner": planner,
                "round": r,
                "batch": str(batch.relative_to(root)),
                "state": state,
                "amendment_requests": extras,
                "original_rejections": [
                    repair.read(batch / f"response-{i}.json")["error"] for i in range(3)
                ],
            }
        )
    extra = [e for row in rows for e in row["amendment_requests"]]
    return {
        "timestamp": now(),
        "study": repair.STUDY,
        "protocol_hash": repair.PROTOCOL,
        "observed_originally_exhausted_batches": len(rows),
        "corrected_batches": sum(r["state"] == "repaired" for r in rows),
        "new_request_journals": len(extra),
        "with_known_cost": sum(e["cost_usd"] is not None for e in extra),
        "known_additional_api_usd": round(sum(e["cost_usd"] or 0 for e in extra), 12),
        "known_request_wall_seconds": sum(e["seconds"] or 0 for e in extra),
        "batches": rows,
    }


def call(directory, name, command):
    # Unique receipts and logs survive crashes, including restarts of this watcher.
    stem = f"{name}-{uuid4().hex[:12]}"
    logfile = directory / (stem + ".log")
    event_path = directory / (stem + ".json")
    event = {"action": name, "started": now(), "state": "launched", "log": str(logfile)}
    store(event_path, event)
    with logfile.open("xb") as log:
        p = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    event.update(ended=now(), state="finished", returncode=p.returncode)
    store(event_path, event)
    return p.returncode


def maybe_prime(row, args, root, protocol, events):
    task, seed = row["task"], row["seed"]
    plan = root / "plans" / task / f"seed-{seed}"
    remaining = [
        i
        for i in range(1, protocol["tasks"][task]["rounds"] + 1)
        if not (plan / f"round-{i:04d}" / "accepted.json").exists()
    ]
    if not remaining:
        return "fixed_plan_ready"
    nextdir = plan / f"round-{remaining[0]:04d}"
    if (nextdir / "response-2.json").is_file():
        return "next_batch_requires_eligibility_check"
    # Never automatically restart work whose CPU invocation lost its terminal receipt.
    frozen = {k: repair.sha(p) for k, p in ((p.name, p) for p in nextdir.glob("*-*.json"))}
    key = f"{task}-{seed}-fixed-prime-{remaining[0]}-{repair.digest(frozen)[:10]}"
    past = list(events.glob(key + "-*.json"))
    if past:
        return "fixed_priming_requires_operator_review"
    cmd = [
        sys.executable,
        "-m",
        "rsi_ml.v3_controller",
        "--protocol",
        str(root / "protocol.json"),
        "--out",
        str(root),
        "--task",
        task,
        "--seed",
        str(seed),
        "--arm",
        "A",
        "--gpu",
        "0",
        "--plan-only",
        "--execute",
        "--env-file",
        str(args.env_file),
    ]
    rc = call(events, key, cmd)
    return "fixed_priming_finished" if rc == 0 else "inspect_fixed_plan_only_log"


def apply_one(root, row, args, protocol, events):
    state = row["state"]
    batch = root / row["batch"]
    label = f"{row['task']}-{row['seed']}-{row['planner']}-{row['round']}"
    if state in {"eligible", "one_correction_left", "recover_accepted_journal"}:
        try:
            repair.inspect(batch)
        except (KeyError, OSError, ValueError) as exc:
            return "ineligible_manual_review: " + str(exc)
        # Re-running after an interrupted watcher is safe when its paid operation has
        # a complete response; a missing response is explicitly blocked by summarize.
        before = {p.name: repair.sha(p) for p in batch.glob("*-*.json")}
        key = label + "-correct-" + repair.digest(before)[:10]
        if list(events.glob(key + "-*.json")):
            return "prior_invocation_requires_operator_review"
        cmd = [
            sys.executable,
            str(Path(repair.__file__).resolve()),
            "--study",
            str(root),
            "--task",
            row["task"],
            "--seed",
            str(row["seed"]),
            "--planner",
            row["planner"],
            "--round",
            str(row["round"]),
            "--execute",
            "--amendment",
            str(args.amendment),
            "--approval",
            str(args.approval),
            "--approval-sha256",
            args.approval_sha256,
            "--env-file",
            str(args.env_file),
        ]
        rc = call(events, key, cmd)
        if rc:
            return "five_invalid_halt" if rc == 3 else "inspect_correction_log"
        state = "repaired"
    if state == "repaired":
        if row["planner"] == "fixed":
            return maybe_prime(row, args, root, protocol, events)
        summary = (
            root / "runs" / row["task"] / f"seed-{row['seed']}" / row["planner"] / "summary.json"
        )
        if summary.exists() and repair.read(summary)["completed"]:
            return "adaptive_arm_completed"
        return "adaptive_plan_ready_operator_controls_resume"
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, help="Optional destination for accounting.json. Required with --apply."
    )
    p.add_argument("--apply", action="store_true")
    p.add_argument("--watch", action="store_true", help="Continue checking after the initial pass.")
    p.add_argument("--interval", type=float, default=45)
    p.add_argument("--amendment", type=Path)
    p.add_argument("--approval", type=Path)
    p.add_argument("--approval-sha256")
    p.add_argument("--env-file", type=Path)
    args = p.parse_args()
    root = args.study.resolve()
    protocol = repair.read(root / "protocol.json")
    repair.require(repair.digest(protocol) == repair.PROTOCOL, "Unexpected study protocol.")
    if args.apply:
        repair.require(
            args.out is not None
            and args.env_file
            and args.env_file.is_file()
            and sys.platform == "linux"
            and repair.sha(Path(repair.__file__)) == HELPER_HASH,
            "Apply mode needs the reviewed helper, Linux VM, env file and output directory.",
        )
        repair.check_approval(args)
        args.out.mkdir(parents=True, exist_ok=True)
    repair.require(args.interval > 0, "Polling period must be positive.")
    events = args.out / "events" if args.out else None
    if args.apply:
        lock = (args.out / "watch.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    last = {}
    while True:
        snapshot = summarize(root)
        actions = {}
        if args.apply:
            for row in snapshot["batches"]:
                outcome = apply_one(root, row, args, protocol, events)
                actions[row["batch"]] = outcome
                if last.get(row["batch"]) != outcome:
                    print(now(), row["batch"], outcome, flush=True)
            snapshot = summarize(root)
        snapshot["actions"] = actions
        if args.out is not None:
            store(args.out / "accounting.json", snapshot)
        if not args.watch:
            print(json.dumps(snapshot, indent=2))
            return
        last = actions
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
