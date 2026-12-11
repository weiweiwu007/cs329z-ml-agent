"""Run only the approved agent stage, reusing all nine completed baselines.

Execute on the GPU VM, never on the Mac. The full protocol is frozen once;
--seeds 1 selects the first 15 jobs and --seeds 2 3 selects the remaining 30.
There is no baseline-training, data-download, or final-test-scoring path here.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from rsi_ml.api_check import api_preflight, study_api_key
from rsi_ml.autopilot import api_spend
from rsi_ml.baselines import training_identity
from rsi_ml.cli import load_task
from rsi_ml.storage import environment, now, read_json, training_fingerprint, write_json
from rsi_ml.study import build_study, job_action, run_stage, stage_jobs, unresolved_agent_settings
from rsi_ml.tasks.mlp import file_hash

TASKS = {"cifar100", "sst2", "mrpc"}
ARMS = {"A", "B", "C", "D", "random"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp():
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:6]


@contextmanager
def launch_lock(study):
    """Kernel releases this lock if the launcher dies; never unlink a live lock."""
    study.mkdir(parents=True, exist_ok=True)
    with (study / ".agent-launch.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another agent launcher is active for this study") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def input_identity(protocol_path, data_root, baseline_root):
    protocol = read_json(protocol_path)
    require(protocol.get("status") == "approved", "Protocol must be approved")
    require(set(protocol["tasks"]) == TASKS, "Expected CIFAR-100, SST-2 and MRPC only")
    require(
        set(protocol["arms"]) == ARMS and len(protocol["arms"]) == 5,
        "Expected A/B/C/D/random exactly once",
    )
    require(
        all(item["seeds"] == [1, 2, 3] for item in protocol["tasks"].values()),
        "Freeze all three seeds; select execution seeds with --seeds",
    )
    require(not unresolved_agent_settings(protocol), "Agent targets/budgets are unresolved")
    require(
        protocol["autopilot"].get("score_test_at_end") is False,
        "This launch scope excludes final-test scoring",
    )
    sources = {"policy": protocol_path.parent / protocol["policy"]}
    sources.update(
        {
            f"template.{task}": protocol_path.parent / spec["template"]
            for task, spec in protocol["tasks"].items()
        }
    )
    sources.update(
        {f"dataset.{task}": data_root / "selected" / task / "manifest.json" for task in TASKS}
    )
    sources["bert_pin"] = data_root / "models" / "bert-tiny.pin.json"
    identity = {
        "protocol": protocol,
        "protocol_sha256": file_hash(protocol_path),
        "input_hashes": {name: file_hash(path) for name, path in sources.items()},
        "data_root": str(data_root),
        "baseline_root": str(baseline_root),
    }
    return protocol, identity


def ensure_study(protocol_path, data_root, baseline_root, study):
    protocol, identity = input_identity(protocol_path, data_root, baseline_root)
    identity_path = study / "agent_launch.identity.json"
    if identity_path.exists():
        saved = read_json(identity_path)
        require(saved["inputs"] == identity, "Study inputs changed; use a new study directory")
        for name, expected in saved["built_hashes"].items():
            require(file_hash(study / name) == expected, f"Frozen study artifact changed: {name}")
        return protocol
    allowed = {
        ".agent-launch.lock",
        "study.json",
        "protocol.json",
        "policy.json",
        "tasks",
        "api_preflight.json",
        "runs",
        "provenance",
    }
    unexpected = [path.name for path in study.iterdir() if path.name not in allowed]
    require(not unexpected, f"Unrecognized preexisting study content: {unexpected}")
    require(
        not any((study / "provenance" / "agent_launches").glob("*")),
        "Existing launch receipts require their original study identity",
    )
    require(
        not any(path.name != "baseline" for path in (study / "runs").glob("*/*/*")),
        "Cannot initialize launch identity after agent jobs already exist",
    )
    # Build in a sibling; a failed build never overwrites an existing study.
    staging = study.with_name(study.name + ".build-" + stamp())
    staging.mkdir()
    build_study(protocol_path, data_root, staging)
    require(
        read_json(staging / "study.json")["stages"] == ["baselines", "agents"],
        "Agent stage was not built",
    )
    generated = [path for path in staging.rglob("*") if path.is_file()]
    # A coordinator may have built identical configs for the API preflight already.
    # Compare all files before installing anything; never overwrite those files.
    for path in generated:
        relative = path.relative_to(staging)
        target = study / relative
        if target.exists():
            expected, actual = read_json(path), read_json(target)
            if str(relative) == "study.json":
                expected.pop("built", None)
                actual.pop("built", None)
            require(actual == expected, f"Prebuilt study differs: {relative}")
    hashes = {}
    for path in generated:
        relative = path.relative_to(staging)
        target = study / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
        hashes[str(relative)] = file_hash(target)
    shutil.rmtree(staging)  # Only this invocation's disposable build staging directory.
    write_json(identity_path, {"created": now(), "inputs": identity, "built_hashes": hashes})
    return protocol


def verify_hash_map(directory, hashes):
    require(bool(hashes), f"Missing artifact hashes: {directory}")
    for name, expected in hashes.items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()), f"Unsafe artifact path: {name}")
        require(file_hash(path) == expected, f"Artifact hash mismatch: {path}")


def link_baselines(study, baseline_root, env):
    """Read/verify original artifacts; only create references in the new study."""
    fingerprint = training_fingerprint(env)
    records = []
    for job in stage_jobs(study, "baselines"):
        batch = "cnn" if job.task_id == "cifar100" else "text"
        source = (
            baseline_root
            / "studies"
            / f"{batch}-baselines-20261118"
            / "runs"
            / job.task_id
            / f"seed-{job.seed}"
            / "baseline"
        ).resolve()
        receipt = read_json(source / "baseline.json")
        result = receipt["result"]
        task = load_task(job.task_file)
        require(
            receipt["task_id"] == job.task_id and receipt["seed"] == job.seed,
            f"Baseline identity differs: {source}",
        )
        require(result["status"] == "completed", f"Baseline is incomplete: {source}")
        require(
            receipt["training_identity"] == training_identity(task),
            f"Baseline recipe/data identity differs: {job.job_id}",
        )
        require(
            receipt["training_fingerprint"] == fingerprint,
            f"Baseline training code/environment differs: {job.job_id}",
        )
        require(
            result == read_json(source / "trial-0000" / "result.json"),
            f"Baseline result and receipt differ: {source}",
        )
        verify_hash_map(source / "trial-0000", result["artifact_hashes"])
        prepared = read_json(source / "prepared" / "manifest.json")
        verify_hash_map(source / "prepared", prepared["artifact_hashes"])
        require(
            prepared["starting_model_hash"] == receipt["starting_model_hash"]
            and prepared["dataset_hash"] == receipt["dataset_hash"],
            f"Baseline preparation differs: {source}",
        )
        if job.out.exists() or job.out.is_symlink():
            require(
                job.out.is_symlink() and job.out.resolve() == source,
                f"Refusing to replace baseline destination: {job.out}",
            )
        else:
            job.out.parent.mkdir(parents=True, exist_ok=True)
            job.out.symlink_to(source, target_is_directory=True)
        records.append(
            {
                "job": job.job_id,
                "source": str(source),
                "receipt_sha256": file_hash(source / "baseline.json"),
                "training_identity": receipt["training_identity"],
                "training_fingerprint": fingerprint,
            }
        )
    require(len(records) == 9, "Exactly nine completed baseline references are required")
    return records


def check_no_live_workers(study, jobs):
    listing = subprocess.run(
        ["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True
    ).stdout
    for line in listing.splitlines():
        if "-m rsi_ml.worker" in line and str(study) in line:
            raise RuntimeError("A training worker still references this study; refusing overlap")
    for job in jobs:
        lock = job.out / ".run.lock"
        if not lock.exists():
            continue
        holder = read_json(lock).get("pid")
        require(type(holder) is int and holder > 0, f"Invalid run lock: {lock}")
        try:
            os.kill(holder, 0)
        except ProcessLookupError:
            continue  # Workflow's explicit recover path removes stale locks.
        raise RuntimeError(f"Agent run {job.job_id} is still held by live PID {holder}")


def prepare_actions(jobs, record):
    for job in jobs:
        action = job_action(job)
        if action == "done":
            require(
                (job.out / "state.json").exists() and (job.out / "manifest.json").exists(),
                f"Completed summary lacks state/manifest: {job.job_id}",
            )
            require(
                read_json(job.out / "state.json")["next_node"] == "done",
                f"Completed summary disagrees with state: {job.job_id}",
            )
        elif action == "restart":
            # Preserve every partial artifact. This is a fresh agent start, never a resume.
            # Refuse if trial computation exists but its accounting state was lost.
            require(
                not any((job.out / "trials").glob("trial-*")),
                f"Partial trials have no resumable state: {job.job_id}; inspect preserved run",
            )
            aside = job.out.with_name(job.out.name + ".aborted-" + stamp())
            job.out.rename(aside)
            record.setdefault("preserved_partials", []).append(
                {"job": job.job_id, "path": str(aside), "at": now()}
            )
            action = "start"
        record.setdefault("actions", []).append({"job": job.job_id, "action": action, "at": now()})


def outcome(jobs):
    rows = []
    for job in jobs:
        entry = {
            "job": job.job_id,
            "task": job.task_id,
            "seed": job.seed,
            "arm": job.arm,
            "path": str(job.out),
            "action": job_action(job),
        }
        if (job.out / "summary.json").exists():
            entry["summary"] = read_json(job.out / "summary.json")
            entry["summary_sha256"] = file_hash(job.out / "summary.json")
        elif (job.out / "state.json").exists():
            state = read_json(job.out / "state.json")
            entry.update(
                next_node=state.get("next_node"),
                stop_reason=state.get("stop_reason"),
                recorded_experiments=len(state.get("experiments", [])),
                usage=state.get("usage"),
            )
        rows.append(entry)
    return rows


def execute(args):
    require(sys.platform != "darwin", "This launcher must execute on the GPU VM, not the Mac")
    protocol_path, data_root, baseline_root, study = (
        path.resolve() for path in (args.protocol, args.data, args.baseline_root, args.out)
    )
    require(
        study != baseline_root and not study.is_relative_to(baseline_root / "studies"),
        "Agent study must not overwrite the baseline studies",
    )
    gpus = args.gpus.split(",")
    require(
        bool(gpus) and len(set(gpus)) == len(gpus) and all(x.isdigit() for x in gpus),
        "--gpus must contain distinct numeric GPU indices",
    )
    with launch_lock(study):
        protocol = ensure_study(protocol_path, data_root, baseline_root, study)
        tasks, seeds = set(args.tasks or TASKS), set(args.seeds or (1, 2, 3))
        require(tasks <= TASKS and seeds <= {1, 2, 3}, "Requested tasks/seeds exceed the protocol")
        jobs = stage_jobs(study, "agents", tasks=tasks, seeds=seeds)
        require(len(jobs) == len(tasks) * len(seeds) * 5, "Unexpected agent job inventory")
        check_no_live_workers(study, jobs)
        launch_dir = study / "provenance" / "agent_launches" / stamp()
        launch_dir.mkdir(parents=True)
        receipt_path = launch_dir / "execution.json"
        record = {
            "started": now(),
            "status": "preparing",
            "scope": "agents_only_no_test_scoring",
            "protocol_sha256": file_hash(protocol_path),
            "script_sha256": file_hash(Path(__file__)),
            "tasks": sorted(tasks),
            "seeds": sorted(seeds),
            "gpus": gpus,
            "jobs_per_gpu": 1,
            "jobs": [job.job_id for job in jobs],
            "passes": [],
            "api_guard_semantics": "Checked between jobs; running jobs may exceed the guard",
        }
        write_json(receipt_path, record)
        started = time.monotonic()
        try:
            env = environment()
            require(
                len(env["hardware"]["cuda_devices"]) > max(map(int, gpus)),
                "Requested GPUs are unavailable",
            )
            record["environment"] = env
            record["baseline_references"] = link_baselines(study, baseline_root, env)
            rules = protocol["autopilot"]
            preflight_path = study / "api_preflight.json"
            initial_preflight = study / "provenance" / "api_preflight_initial.json"
            if not preflight_path.exists() and initial_preflight.exists():
                checked = read_json(initial_preflight)
                require(
                    checked.get("model") == protocol["agent_stage"]["model"],
                    "Initial API preflight belongs to a different model",
                )
                write_json(preflight_path, checked)

            def guard():
                free = shutil.disk_usage(study).free
                if free < rules["min_free_disk_gb"] * 2**30:
                    return f"Free disk below {rules['min_free_disk_gb']} GiB"
                spent = api_spend(study)
                if preflight_path.exists():
                    spent += read_json(preflight_path).get("usage", {}).get("cost_usd") or 0
                if spent >= rules["max_api_usd"]:
                    return f"API spending reached the ${rules['max_api_usd']} guard"
                return None

            reason = guard()
            require(reason is None, reason)
            # Load credentials through the existing safe helper; never write them to provenance.
            key = study_api_key(args.env_file)
            if preflight_path.exists():
                require(
                    read_json(preflight_path).get("model") == protocol["agent_stage"]["model"],
                    "Saved API preflight belongs to a different model",
                )
            if args.api_check and not preflight_path.exists():
                checked = api_preflight(study, key)
                require(
                    checked.get("recipe_valid_for_task") is True,
                    "API preflight returned an invalid recipe",
                )
                write_json(preflight_path, checked)
            record["api_preflight"] = (
                str(preflight_path) if preflight_path.exists() else "not requested"
            )
            record["status"] = "running"
            max_passes = args.max_passes or rules["max_passes"]
            require(max_passes >= 1, "At least one execution pass is required")
            for index in range(max_passes):
                check_no_live_workers(study, jobs)
                prepare_actions(jobs, record)
                write_json(receipt_path, record)
                shift = index % len(gpus)
                result = run_stage(
                    study,
                    "agents",
                    gpus=gpus[shift:] + gpus[:shift],
                    cpu_slots=0,
                    jobs_per_gpu=1,
                    env_file=args.env_file,
                    recover=True,
                    tasks=tasks,
                    seeds=seeds,
                    guard=guard,
                )
                record["passes"].append({"pass": index + 1, "finished": now(), "result": result})
                write_json(
                    launch_dir / f"scheduler-pass-{index + 1:02d}.json",
                    read_json(study / "status" / "agents.json"),
                )
                record["job_results"] = outcome(jobs)
                write_json(receipt_path, record)
                print(json.dumps({"pass": index + 1, **result}), flush=True)
                if all(job_action(job) == "done" for job in jobs):
                    record["status"] = "completed"
                    break
                if result["held"]:
                    record.update(status="held", guard_reason=guard())
                    break
                if index + 1 < max_passes:
                    time.sleep(rules["seconds_between_passes"])
            else:
                record["status"] = "incomplete"
            return 0 if record["status"] == "completed" else 3 if record["status"] == "held" else 2
        except Exception as exc:  # noqa: BLE001 - persist a failure receipt for every launch.
            record.update(status="failed", error_type=type(exc).__name__)
            # Do not serialize arbitrary exception text: provider exceptions may contain credentials.
            if isinstance(exc, (ValueError, FileNotFoundError)):
                record["error"] = str(exc)[:1500]
            return 2
        finally:
            if sys.exc_info()[0] is not None:
                record.update(status="interrupted", error_type=sys.exc_info()[0].__name__)
            record.update(
                finished=now(),
                wall_seconds=time.monotonic() - started,
                free_disk_bytes=shutil.disk_usage(study).free,
                job_results=outcome(jobs),
                agent_api_spend_usd=api_spend(study),
            )
            write_json(receipt_path, record)
            print(
                json.dumps(
                    {
                        "status": record["status"],
                        "receipt": str(receipt_path),
                        "error_type": record.get("error_type"),
                        "error": record.get("error"),
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--baseline-root", type=Path, default=Path("/home/ml-agent-baselines-20261118")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--tasks", choices=sorted(TASKS), nargs="+")
    parser.add_argument("--max-passes", type=int)
    parser.add_argument("--api-check", action="store_true", help="One real largest-context call")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("This launcher requires --execute; it does not perform a hidden dry run")
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
