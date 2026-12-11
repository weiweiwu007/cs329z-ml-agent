"""Separate V2 study entry points; building a proposal never authorizes execution.

Use ``python -m rsi_ml.research_runner build|run-job|stage``. This module never
trains baselines, scores test sets, deletes incomplete work, or starts another phase.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .agents import PROVIDER_UNAVAILABLE_EXIT_CODE, ProviderUnavailable
from .baseline import RandomSearchBackend
from .baselines import training_identity
from .cli import load_policy, load_task
from .research_agents import ResearchBackend, ResearchProposal
from .research_budget import PRICING, SharedBudgetExceeded
from .research_workflow import DESIGN_VERSION, ResearchWorkflow
from .schemas import RunSummary, digest
from .storage import now, read_json, training_fingerprint, write_json
from .study import (
    FAST_FAILURE_SECONDS,
    LATIN_SQUARE,
    MAX_FAST_FAILURES,
    UNREACHABLE_TARGET,
    Job,
    _task,
    agent_environment,
    stage_jobs,
    unresolved_agent_settings,
)
from .tasks.mlp import file_hash
from .tasks.registry import parameter_count
from .workflow import preflight


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _stamp() -> str:
    return now().replace(":", "").replace("+", "_") + "-" + uuid.uuid4().hex[:8]


@contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process holds {path.name}.") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def _environment(values: dict[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_research_study(protocol_path: Path, data_root: Path, output: Path) -> dict:
    """Build immutable reviewable task files for a proposed or approved protocol."""
    protocol_path, data_root, output = (
        Path(p).resolve() for p in (protocol_path, data_root, output)
    )
    protocol = read_json(protocol_path)
    require(protocol.get("design_version") == DESIGN_VERSION, "A V2 design_version is required.")
    require(
        protocol.get("status") in {"proposed", "approved"}, "Protocol must be proposed or approved."
    )
    require(not output.exists(), "Refusing to overwrite an existing study; build a fresh snapshot.")
    require(
        protocol.get("autopilot", {}).get("score_test_at_end") is False,
        "V2 runner excludes final-test scoring.",
    )
    require(
        protocol.get("arms")
        and len(set(protocol["arms"])) == len(protocol["arms"])
        and set(protocol["arms"]) <= {"A", "B", "C", "D", "random"},
        "Invalid or duplicate arms.",
    )
    missing = unresolved_agent_settings(protocol)
    stages = ["baselines"] + ([] if missing else ["agents"])
    base = protocol_path.parent
    policy_path = (base / protocol["policy"]).resolve()
    policy = load_policy(policy_path)
    written = {"policy.json": policy.model_dump(mode="json"), "protocol.json": protocol}
    inputs = {"protocol": file_hash(protocol_path), "policy": file_hash(policy_path)}
    tasks = {}
    for task_id, specification in protocol["tasks"].items():
        seeds = specification["seeds"]
        require(seeds and len(set(seeds)) == len(seeds), f"Unique seeds required for {task_id}.")
        inputs[f"template.{task_id}"] = file_hash((base / specification["template"]).resolve())
        inputs[f"dataset.{task_id}"] = file_hash(data_root / "selected" / task_id / "manifest.json")
        orders = {}
        for index, seed in enumerate(seeds):
            orders[str(seed)] = list(LATIN_SQUARE[index % len(LATIN_SQUARE)])
            ceiling = protocol["baseline_stage"]["per_trial_seconds"][task_id]
            initial = _task(
                protocol, base, task_id, data_root, seed, UNREACHABLE_TARGET, ceiling, ceiling
            )
            written[f"tasks/baselines/{task_id}/seed-{seed}.json"] = initial.model_dump(mode="json")
            if initial.text_model:
                inputs["text_model_pin"] = file_hash(data_root / "models/bert-tiny.pin.json")
            if not missing:
                stage = protocol["agent_stage"]
                task = _task(
                    protocol,
                    base,
                    task_id,
                    data_root,
                    seed,
                    stage["targets"][task_id],
                    stage["per_trial_seconds"][task_id],
                    stage["total_compute_seconds"][task_id],
                )
                problems = preflight(task, "dspy")
                require(not problems, f"{task_id} seed {seed}: {'; '.join(problems)}")
                written[f"tasks/agents/{task_id}/seed-{seed}.json"] = task.model_dump(mode="json")
        tasks[task_id] = {
            "metric": initial.metric,
            "device": specification["device"],
            "seeds": seeds,
            "orders": orders,
            "initial_parameters": parameter_count(initial, initial.initial_recipe),
            "class_names_loaded": bool(initial.dataset.class_names),
        }
    order = protocol.get("task_order") or list(protocol["tasks"])
    require(
        len(order) == len(tasks) and set(order) == set(tasks),
        "task_order must name each task exactly once.",
    )
    sources = {
        task_id: str((base / source).resolve())
        for task_id, source in protocol.get("baseline_sources", {}).items()
    }
    approval = protocol.get("approval", {})
    decision = approval.get("decision_record")
    decision_path = str((base / decision).resolve()) if decision else None
    output.mkdir(parents=True, exist_ok=False)
    for relative, document in written.items():
        write_json(output / relative, document)
    study = {
        "study_id": protocol["study_id"],
        "design_version": DESIGN_VERSION,
        "built": now(),
        "protocol_status": protocol["status"],
        "stages": stages,
        "unresolved_for_agent_stage": missing,
        "arms": protocol["arms"],
        "agent_stage": {
            key: protocol["agent_stage"].get(key)
            for key in ("model", "reasoning_effort", "api_base", "api_timeout_seconds")
        },
        "max_trials": protocol["common_limits"]["max_trials"],
        "task_order": order,
        "tasks": tasks,
        "baseline_sources": sources,
        "decision_record_path": decision_path,
        "protocol_source_sha256": file_hash(protocol_path),
        "protocol_sha256": file_hash(output / "protocol.json"),
        "policy_sha256": file_hash(output / "policy.json"),
        "built_hashes": {relative: file_hash(output / relative) for relative in written},
    }
    write_json(output / "study.json", study)
    write_json(
        output / "build_manifest.json",
        {
            "design_version": DESIGN_VERSION,
            "study_sha256": file_hash(output / "study.json"),
            "input_hashes": inputs,
            "protocol_source": str(protocol_path),
            "data_root": str(data_root),
            "execution_authorized_by_build": False,
        },
    )
    return study


def load_study(study_dir: Path, *, approved: bool = False) -> tuple[dict, dict]:
    study_dir = Path(study_dir).resolve()
    manifest = read_json(study_dir / "build_manifest.json")
    require(manifest.get("design_version") == DESIGN_VERSION, "Unknown study build version.")
    require(
        file_hash(study_dir / "study.json") == manifest["study_sha256"],
        "Study metadata changed after build.",
    )
    study = read_json(study_dir / "study.json")
    require(study.get("design_version") == DESIGN_VERSION, "V1 study cannot run as V2.")
    for relative, expected in study["built_hashes"].items():
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts, "Invalid frozen artifact path.")
        require(
            file_hash(study_dir / path) == expected, f"Frozen study artifact changed: {relative}."
        )
    protocol = read_json(study_dir / "protocol.json")
    if approved:
        approval = protocol.get("approval", {})
        require(
            protocol.get("status") == "approved" and approval.get("status") == "approved",
            "Execution needs explicit approved protocol and approval.status; a proposed build grants no permission.",
        )
        require(not study["unresolved_for_agent_stage"], "Agent settings remain unresolved.")
        record, expected = study.get("decision_record_path"), approval.get("decision_record_sha256")
        require(
            bool(record) and isinstance(expected, str) and len(expected) == 64,
            "Approval must name its decision record and exact SHA256.",
        )
        require(
            file_hash(Path(record)) == expected,
            "Approval decision record hash differs or is unavailable.",
        )
        require(
            protocol.get("autopilot", {}).get("score_test_at_end") is False,
            "No final-test scoring is authorized by this runner.",
        )
    return study, protocol


def _selected_jobs(study_dir: Path, *, tasks=None, seeds=None, arms=None) -> list[Job]:
    study, _ = load_study(study_dir)
    if tasks:
        require(set(tasks) <= set(study["tasks"]), "Unknown task filter.")
    if arms:
        require(set(arms) <= set(study["arms"]), "Arm filter exceeds the built study.")
    jobs = stage_jobs(
        study_dir,
        "agents",
        tasks=set(tasks) if tasks else None,
        seeds=set(seeds) if seeds else None,
        arms=set(arms) if arms else None,
    )
    require(bool(jobs), "The requested phase contains no built jobs.")
    if seeds:
        require(set(seeds) <= {job.seed for job in jobs}, "Seed filter includes an unbuilt seed.")
    return jobs


def baseline_source(study: dict, job: Job) -> Path:
    source = study["baseline_sources"].get(job.task_id)
    require(bool(source), f"No baseline source declared for {job.task_id}.")
    return Path(source) / "runs" / job.task_id / f"seed-{job.seed}" / "baseline"


def verify_baseline(task, source: Path) -> dict:
    receipt = read_json(source / "baseline.json")
    require(receipt.get("kind") == "shared_baseline", "Source is not a shared baseline receipt.")
    require(receipt["result"]["status"] == "completed", "Baseline is not completed.")
    require(
        receipt["training_identity"] == training_identity(task),
        "Baseline training identity differs.",
    )
    require(
        receipt["training_fingerprint"] == training_fingerprint(),
        "Baseline training code/environment differs.",
    )
    require(bool(receipt["result"]["artifact_hashes"]), "Baseline has no artifact hashes.")
    for relative, expected in receipt["result"]["artifact_hashes"].items():
        path = Path(relative)
        require(
            not path.is_absolute() and ".." not in path.parts, "Invalid baseline artifact path."
        )
        require(
            file_hash(source / "trial-0000" / path) == expected,
            f"Baseline artifact changed: {relative}.",
        )
    return receipt


def job_action(job: Job) -> str:
    if not job.out.exists():
        return "start"
    require(
        (job.out / "manifest.json").is_file() and (job.out / "state.json").is_file(),
        f"Incomplete uncheckpointed output preserved at {job.out}; refusing replacement.",
    )
    manifest, state = read_json(job.out / "manifest.json"), read_json(job.out / "state.json")
    require(
        manifest.get("design_version") == DESIGN_VERSION
        and state.get("design_version") == DESIGN_VERSION,
        "Existing job is not a V2 run.",
    )
    require(manifest["task_hash"] == digest(load_task(job.task_file)), "Existing run task differs.")
    require(
        manifest["policy_hash"] == digest(load_policy(job.out.parents[3] / "policy.json")),
        "Existing run policy differs from the frozen study.",
    )
    if (job.out / "summary.json").exists():
        summary = RunSummary.model_validate(read_json(job.out / "summary.json"))
        research = read_json(job.out / "research_summary.json")
        require(state["next_node"] == "done", "Summary exists but graph is unfinished.")
        require(research.get("design_version") == DESIGN_VERSION, "Missing completed V2 receipt.")
        require(
            research["summary_sha256"] == file_hash(job.out / "summary.json"),
            "Completed summary changed.",
        )
        require(
            summary.task_hash == manifest["task_hash"]
            and summary.total_trials == len(state["experiments"]),
            "Completed summary and state disagree.",
        )
        require(
            (summary.backend == "random") == (job.arm == "random"),
            "Completed run arm/backend mismatch.",
        )
        require(
            summary.variant == ("A" if job.arm == "random" else job.arm),
            "Completed run variant mismatch.",
        )
        return "done"
    return "resume"


class RandomReference(RandomSearchBackend):
    """Original sampler, with V2 accounting and identical automatic diagnostic overhead."""

    def __init__(self, task, policy):
        super().__init__()
        self.task, self.policy = task, policy
        self.metadata.update(
            design_version=DESIGN_VERSION,
            reference_arm="random",
            workflow="V2 direct workflow; original sampler unchanged",
        )

    def propose(self, context, limits, *, focused):
        require(not focused, "Random reference cannot use focused refinement.")
        plan = self.call(
            "planner", {**context, "random_search": self.task.random_search}, self.policy, limits
        )
        return ResearchProposal(
            plan=plan,
            component=None,
            used_lesson_ids=[],
            approach="Independent draw from the original declared random-search distribution.",
        )


def _api_environment(study, protocol, env_file, ledger, *, run_id):
    require(ledger is not None, "A-D execution requires an explicit shared --budget-ledger path.")
    price = protocol["research"]["budget_reservations"]
    require(
        study["agent_stage"]["model"] == PRICING["model"],
        "Model differs from the frozen budget price card.",
    )
    require(
        price["input_usd_per_million"] == PRICING["input_usd_per_million_tokens"]
        and price["output_usd_per_million"] == PRICING["output_usd_per_million_tokens"]
        and price["prompt_overhead_tokens"] == PRICING["request_overhead_token_bound"],
        "Protocol pricing differs from the conservative reservation implementation.",
    )
    return {
        **agent_environment(study, env_file),
        "RSI_BUDGET_LEDGER": str(Path(ledger).resolve()),
        "RSI_MAX_API_USD": str(price["max_api_usd"]),
        "RSI_RUN_ID": run_id,
    }


def run_job(
    study_dir: Path,
    job_id: str,
    *,
    execute: bool = False,
    recover: bool = False,
    env_file: Path | None = None,
    budget_ledger: Path | None = None,
) -> dict:
    study_dir = Path(study_dir).resolve()
    study, protocol = load_study(study_dir, approved=True)
    matches = [job for job in _selected_jobs(study_dir) if job.job_id == job_id]
    require(len(matches) == 1, "Job ID must name one job in the frozen study.")
    job = matches[0]
    if not execute:
        return {"job_id": job_id, "action": job_action(job), "execution": "not_requested"}
    require(sys.platform == "linux", "Research execution is restricted to the GPU VM.")
    with _lock(study_dir / "locks" / f"{job_id}.lock"):
        action = job_action(job)
        if action == "done":
            return {
                "job_id": job_id,
                "status": "already_done",
                "summary": read_json(job.out / "summary.json"),
            }
        task, policy = load_task(job.task_file), load_policy(study_dir / "policy.json")
        source = baseline_source(study, job)
        receipt = verify_baseline(task, source)
        values = (
            {}
            if job.arm == "random"
            else _api_environment(
                study, protocol, env_file, budget_ledger, run_id=str(job.out.resolve())
            )
        )
        with _environment(values):
            backend = RandomReference(task, policy) if job.arm == "random" else ResearchBackend()
            workflow = ResearchWorkflow(
                task,
                policy,
                backend,
                job.out,
                variant="A" if job.arm == "random" else job.arm,
                baseline_dir=source,
                variant_settings={"reference_arm": "random"} if job.arm == "random" else None,
            )
            summary = workflow.run(resume=action == "resume", recover=recover)
        output = {
            "job_id": job_id,
            "arm": job.arm,
            "status": "completed",
            "action": action,
            "design_version": DESIGN_VERSION,
            "baseline_receipt_sha256": file_hash(source / "baseline.json"),
            "baseline_training_identity": receipt["training_identity"],
            "summary_sha256": file_hash(job.out / "summary.json"),
            "summary": summary.model_dump(mode="json"),
        }
        write_json(study_dir / "provenance" / "jobs" / job_id / f"{_stamp()}.json", output)
        return output


def _command(job, study_dir, *, recover, env_file, budget_ledger):
    command = [
        sys.executable,
        "-m",
        "rsi_ml.research_runner",
        "run-job",
        "--study",
        str(study_dir),
        "--job-id",
        job.job_id,
        "--execute",
    ]
    if recover:
        command.append("--recover")
    if env_file:
        command.extend(["--env-file", str(env_file)])
    if budget_ledger:
        command.extend(["--budget-ledger", str(budget_ledger)])
    return command


def run_phase(
    study_dir: Path,
    *,
    gpus: list[str],
    cpu_slots: int = 0,
    tasks=None,
    seeds=None,
    arms=None,
    execute: bool = False,
    recover: bool = False,
    env_file: Path | None = None,
    budget_ledger: Path | None = None,
    stop_file: Path | None = None,
) -> dict:
    study_dir = Path(study_dir).resolve()
    study, protocol = load_study(study_dir, approved=True)
    jobs = _selected_jobs(study_dir, tasks=tasks, seeds=seeds, arms=arms)
    require(
        len(gpus) == len(set(gpus)) and cpu_slots >= 0,
        "Use distinct GPU slots and nonnegative CPU slots.",
    )
    require(
        not any(job.device == "cuda" for job in jobs) or gpus, "CUDA jobs require explicit GPU IDs."
    )
    require(
        not any(job.device == "cpu" for job in jobs) or cpu_slots,
        "CPU jobs require an explicit CPU slot.",
    )
    planned = {
        "design_version": DESIGN_VERSION,
        "jobs": [job.job_id for job in jobs],
        "gpus": gpus,
        "cpu_slots": cpu_slots,
        "jobs_per_gpu": 1,
    }
    if not execute:
        return {**planned, "execution": "not_requested"}
    require(sys.platform == "linux", "Research execution is restricted to the GPU VM.")
    # Validate credentials/configuration once, without starting any model call.
    if any(job.arm != "random" and job_action(job) != "done" for job in jobs):
        _api_environment(study, protocol, env_file, budget_ledger, run_id="phase-preflight")
    for job in jobs:
        if job_action(job) != "done":
            require(
                (baseline_source(study, job) / "baseline.json").is_file(),
                f"Missing baseline for {job.job_id}; this runner never trains one implicitly.",
            )
    stop_file = Path(stop_file).resolve() if stop_file else study_dir / "STOP"
    with _lock(study_dir / ".research-stage.lock"):
        phase = study_dir / "provenance" / "phases" / _stamp()
        phase.mkdir(parents=True, exist_ok=False)
        status, lock, draining = {}, threading.Lock(), threading.Event()
        scheduler_path = study_dir / "status" / "agents.json"
        scheduler = (
            read_json(scheduler_path)
            if scheduler_path.exists()
            else {
                "design_version": DESIGN_VERSION,
                "stage": "agents",
                "jobs": {},
            }
        )
        require(
            scheduler.get("design_version") == DESIGN_VERSION,
            "Existing scheduler status is not V2.",
        )
        pending = {"cuda": queue.Queue(), "cpu": queue.Queue()}
        receipt = {
            **planned,
            "started": now(),
            "stop_file": str(stop_file),
            "phase": str(phase),
            "protocol_sha256": file_hash(study_dir / "protocol.json"),
            "decision_record_sha256": protocol["approval"]["decision_record_sha256"],
            "budget_ledger": str(Path(budget_ledger).resolve()) if budget_ledger else None,
            "status": "running",
            "job_status": status,
        }

        def record(job_id, **fields):
            with lock:
                status.setdefault(job_id, {}).update(fields)
                entry = {**status[job_id], "phase": str(phase)}
                entry["state"] = (
                    "done_before" if entry["status"] == "already_done" else entry["status"]
                )
                if entry["state"] == "done_before":
                    entry["exit_code"] = 0
                scheduler["jobs"][job_id] = entry
                scheduler["updated"] = now()
                write_json(scheduler_path, scheduler)
                write_json(phase / "execution.json", receipt)

        for job in jobs:
            action = job_action(job)
            if action == "done":
                record(
                    job.job_id,
                    status="already_done",
                    summary_sha256=file_hash(job.out / "summary.json"),
                )
            else:
                require(
                    (baseline_source(study, job) / "baseline.json").is_file(),
                    f"Missing baseline for {job.job_id}; this runner never trains one implicitly.",
                )
                pending[job.device].put(job)
                record(job.job_id, status="queued", action=action)

        def drain(signum, _frame):
            draining.set()  # Active children finish; no SIGTERM is forwarded to them.

        previous = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, drain)

        def worker(device_kind, device):
            failures = 0
            while True:
                try:
                    job = pending[device_kind].get_nowait()
                except queue.Empty:
                    return
                reason = None
                if draining.is_set() or stop_file.exists():
                    draining.set()
                    reason = "stop_requested; active jobs drain"
                elif failures >= MAX_FAST_FAILURES:
                    reason = "worker slot stopped after repeated fast failures"
                elif (
                    shutil.disk_usage(study_dir).free
                    < protocol["autopilot"]["min_free_disk_gb"] * 1024**3
                ):
                    draining.set()
                    reason = "disk reserve reached"
                if reason:
                    record(job.job_id, status="held", reason=reason)
                    continue
                started = time.monotonic()
                code = -1
                try:
                    command = _command(
                        job,
                        study_dir,
                        recover=recover,
                        env_file=env_file,
                        budget_ledger=budget_ledger,
                    )
                    child_env = {
                        **os.environ,
                        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "CUDA_VISIBLE_DEVICES": device,
                        "RSI_RUN_ID": str(job.out.resolve()),
                    }
                    with (phase / f"{job.job_id}.log").open("xb") as log:
                        # Check once more immediately before spawning, after preparing logs.
                        if draining.is_set() or stop_file.exists():
                            draining.set()
                            record(job.job_id, status="held", reason="stop_requested before spawn")
                            continue
                        process = subprocess.Popen(
                            command, stdout=log, stderr=subprocess.STDOUT, env=child_env
                        )
                        record(
                            job.job_id,
                            status="running",
                            pid=process.pid,
                            device=device,
                            started=now(),
                        )
                        code = process.wait()
                    if code == 0:
                        require(
                            job_action(job) == "done",
                            "Child exited zero without a verified completed receipt.",
                        )
                except (OSError, ValueError, RuntimeError) as error:
                    record(job.job_id, error=str(error)[:600])
                    code = -1
                elapsed = time.monotonic() - started
                if code == PROVIDER_UNAVAILABLE_EXIT_CODE:
                    draining.set()
                elif code and elapsed < FAST_FAILURE_SECONDS:
                    failures += 1
                else:
                    failures = 0
                fields = {
                    "status": "completed" if code == 0 else "failed",
                    "exit_code": code,
                    "seconds": elapsed,
                    "finished": now(),
                }
                if code == 0:
                    fields["summary_sha256"] = file_hash(job.out / "summary.json")
                record(job.job_id, **fields)

        threads = [threading.Thread(target=worker, args=("cuda", device)) for device in gpus]
        threads += [threading.Thread(target=worker, args=("cpu", "")) for _ in range(cpu_slots)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        receipt.update(
            finished=now(),
            failed=[job for job, value in status.items() if value["status"] == "failed"],
            held=[job for job, value in status.items() if value["status"] == "held"],
        )
        receipt["status"] = (
            "completed"
            if all(value["status"] in {"completed", "already_done"} for value in status.values())
            else "incomplete"
        )
        write_json(phase / "execution.json", receipt)
        return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="Build a reviewable snapshot; never launch experiments."
    )
    build.add_argument("--protocol", type=Path, required=True)
    build.add_argument("--data", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    for name in ("run-job", "stage"):
        command = commands.add_parser(name)
        command.add_argument("--study", type=Path, required=True)
        command.add_argument("--execute", action="store_true")
        command.add_argument("--recover", action="store_true")
        command.add_argument("--env-file", type=Path)
        command.add_argument("--budget-ledger", type=Path)
        if name == "run-job":
            command.add_argument("--job-id", required=True)
        else:
            command.add_argument(
                "--gpus", default="", help="Comma-separated GPU IDs, one job per GPU."
            )
            command.add_argument("--cpu-slots", type=int, default=0)
            command.add_argument("--tasks", nargs="+")
            command.add_argument("--seeds", nargs="+", type=int)
            command.add_argument("--arms", nargs="+", choices=["A", "B", "C", "D", "random"])
            command.add_argument("--stop-file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = build_research_study(args.protocol, args.data, args.out)
        elif args.command == "run-job":
            result = run_job(
                args.study,
                args.job_id,
                execute=args.execute,
                recover=args.recover,
                env_file=args.env_file,
                budget_ledger=args.budget_ledger,
            )
        else:
            result = run_phase(
                args.study,
                gpus=[value.strip() for value in args.gpus.split(",") if value.strip()],
                cpu_slots=args.cpu_slots,
                tasks=args.tasks,
                seeds=args.seeds,
                arms=args.arms,
                execute=args.execute,
                recover=args.recover,
                env_file=args.env_file,
                budget_ledger=args.budget_ledger,
                stop_file=args.stop_file,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("status") != "incomplete" else 2
    except (ProviderUnavailable, SharedBudgetExceeded) as error:
        print(json.dumps({"status": "paused", "error": str(error)}), file=sys.stderr)
        return PROVIDER_UNAVAILABLE_EXIT_CODE
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "blocked", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
