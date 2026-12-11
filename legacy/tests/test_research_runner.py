"""Runner gates and drain semantics with fake subprocesses; no GPU or API calls."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi_ml.baseline import RandomSearchBackend
from rsi_ml.cli import load_policy, load_task
from rsi_ml.research_runner import (
    RandomReference,
    build_research_study,
    job_action,
    load_study,
    run_job,
    run_phase,
)
from rsi_ml.research_workflow import DESIGN_VERSION
from rsi_ml.schemas import RunSummary, digest
from rsi_ml.storage import read_json, write_json
from rsi_ml.study import stage_jobs
from rsi_ml.tasks.mlp import file_hash

ROOT = Path(__file__).parents[1]


@pytest.fixture
def build_fixture(tmp_path, monkeypatch):
    task = load_task(ROOT / "configs/mlp-demo.json")
    task.device = "cpu"
    task.stop_on_target = False
    task.limits.max_context_chars = 200000
    task.limits.max_api_calls = 80
    monkeypatch.setattr("rsi_ml.research_runner._task", lambda *_args: task.model_copy(deep=True))
    monkeypatch.setattr("rsi_ml.research_runner.parameter_count", lambda *_: 100)
    monkeypatch.setattr("rsi_ml.research_runner.preflight", lambda *_: [])
    monkeypatch.setattr("rsi_ml.research_runner.sys.platform", "linux")
    monkeypatch.setattr("rsi_ml.research_runner.agent_environment", lambda *_: {})
    monkeypatch.setattr(
        "rsi_ml.research_runner.shutil.disk_usage", lambda *_: SimpleNamespace(free=100 * 1024**3)
    )
    data = tmp_path / "data"
    write_json(data / "selected/covertype/manifest.json", {"fixture": True})
    baseline = tmp_path / "baselines"
    write_json(baseline / "runs/covertype/seed-1/baseline/baseline.json", {"fixture": True})
    decision = tmp_path / "decision.md"
    decision.write_text("Fixture approval only. No real experiment is authorized.\n")
    protocol = {
        "study_id": "fixture-v2",
        "design_version": DESIGN_VERSION,
        "status": "proposed",
        "approval": {
            "status": "pending",
            "decision_record": str(decision),
            "decision_record_sha256": file_hash(decision),
        },
        "policy": str(ROOT / "configs/policy.json"),
        "arms": ["A", "B", "C", "D", "random"],
        "stop_on_target": False,
        "artifact_policy": {"retain_epoch_checkpoints": False, "retain_epoch_logits": True},
        "common_limits": {"max_trials": 2},
        "baseline_stage": {"per_trial_seconds": {"covertype": 100}},
        "autopilot": {"score_test_at_end": False, "min_free_disk_gb": 20},
        "agent_stage": {
            "model": "openrouter/openai/gpt-6-luna",
            "reasoning_effort": None,
            "api_base": "https://example.invalid",
            "api_timeout_seconds": 30,
            "targets": {"covertype": 0.9},
            "per_trial_seconds": {"covertype": 10},
            "total_compute_seconds": {"covertype": 20},
        },
        "tasks": {
            "covertype": {
                "template": str(ROOT / "configs/mlp-demo.json"),
                "device": "cpu",
                "seeds": [1],
            }
        },
        "task_order": ["covertype"],
        "baseline_sources": {"covertype": str(baseline)},
        "research": {
            "budget_reservations": {
                "max_api_usd": 25,
                "input_usd_per_million": 0.10,
                "output_usd_per_million": 0.50,
                "prompt_overhead_tokens": 1024,
            }
        },
    }

    def build(*, approved=False, label="study"):
        if approved:
            protocol["status"] = "approved"
            protocol["approval"]["status"] = "approved"
        source = tmp_path / f"{label}-protocol.json"
        write_json(source, protocol)
        destination = tmp_path / label
        build_research_study(source, data, destination)
        return destination, source, protocol

    return build


def complete(job, study):
    task, policy = load_task(job.task_file), load_policy(study / "policy.json")
    summary = RunSummary(
        run_id=job.out.name,
        task_id=task.task_id,
        purpose="demo",
        backend="random" if job.arm == "random" else "dspy",
        policy_hash=digest(policy),
        task_hash=digest(task),
        starting_model_hash="weights",
        dataset_hash="data",
        seed=1,
        metric="accuracy",
        target=0.9,
        device="cpu",
        reached_target=False,
        trials_to_target=None,
        compute_to_target=None,
        best_score=0.5,
        total_trials=1,
        total_compute_seconds=1,
        stop_reason="trial_budget_exhausted",
        usage={"calls": 0},
        trial_ids=["trial-0000"],
        variant="A" if job.arm == "random" else job.arm,
    )
    write_json(
        job.out / "manifest.json",
        {
            "design_version": DESIGN_VERSION,
            "task_hash": digest(task),
            "policy_hash": digest(policy),
        },
    )
    write_json(
        job.out / "state.json",
        {"design_version": DESIGN_VERSION, "next_node": "done", "experiments": [{}]},
    )
    write_json(job.out / "summary.json", summary)
    write_json(
        job.out / "research_summary.json",
        {"design_version": DESIGN_VERSION, "summary_sha256": file_hash(job.out / "summary.json")},
    )


def test_proposed_build_stays_proposed_and_launches_nothing(build_fixture, monkeypatch):
    study, source, _ = build_fixture()
    assert read_json(source)["status"] == "proposed"
    assert read_json(study / "protocol.json")["status"] == "proposed"
    assert not (study / "runs").exists()
    monkeypatch.setattr(
        "rsi_ml.research_runner.subprocess.Popen",
        lambda *_a, **_k: pytest.fail("No launch permitted"),
    )
    with pytest.raises(ValueError, match="explicit approved"):
        run_phase(study, gpus=[], cpu_slots=1, execute=True)
    with pytest.raises(ValueError, match="explicit approved"):
        run_job(study, "covertype.seed-1.A", execute=True)


def test_approval_requires_exact_record_hash(build_fixture):
    study, _, protocol = build_fixture(approved=True)
    load_study(study, approved=True)
    Path(protocol["approval"]["decision_record"]).write_text("Changed decision.\n")
    with pytest.raises(ValueError, match="decision record hash"):
        load_study(study, approved=True)


def test_built_protocol_cannot_be_promoted_by_editing_snapshot(build_fixture):
    study, _, _ = build_fixture()
    protocol = read_json(study / "protocol.json")
    protocol["status"] = "approved"
    write_json(study / "protocol.json", protocol)
    with pytest.raises(ValueError, match="Frozen study artifact changed"):
        load_study(study, approved=True)


def test_existing_build_is_not_overwritten(build_fixture):
    build_fixture()
    with pytest.raises(ValueError, match="overwrite"):
        build_fixture()


def test_complete_job_skipped_without_key_or_baseline_verification(build_fixture, monkeypatch):
    study, _, _ = build_fixture(approved=True)
    job = stage_jobs(study, "agents")[0]
    complete(job, study)
    monkeypatch.setattr(
        "rsi_ml.research_runner.verify_baseline",
        lambda *_: pytest.fail("Completed job must not rerun"),
    )
    result = run_job(study, job.job_id, execute=True)
    assert result["status"] == "already_done"


def test_incomplete_output_is_preserved(build_fixture):
    study, _, _ = build_fixture(approved=True)
    job = stage_jobs(study, "agents")[0]
    job.out.mkdir(parents=True)
    marker = job.out / "partial-important-output"
    marker.write_text("retain me")
    with pytest.raises(ValueError, match="preserved"):
        job_action(job)
    assert marker.read_text() == "retain me"


def test_stop_file_drains_active_and_holds_remaining_jobs(build_fixture, monkeypatch, tmp_path):
    study, _, _ = build_fixture(approved=True)
    jobs = {job.job_id: job for job in stage_jobs(study, "agents")}
    stop = study / "STOP"
    launched = []

    class Process:
        pid = 12345

        def __init__(self, command, **kwargs):
            self.job = jobs[command[command.index("--job-id") + 1]]
            launched.append(self.job.job_id)
            assert kwargs["env"]["RSI_RUN_ID"] == str(self.job.out.resolve())

        def wait(self):
            complete(self.job, study)
            stop.touch()
            return 0

    monkeypatch.setattr("rsi_ml.research_runner.subprocess.Popen", Process)
    result = run_phase(
        study, gpus=[], cpu_slots=1, execute=True, budget_ledger=tmp_path / "ledger.sqlite"
    )
    assert len(launched) == 1
    assert result["job_status"][launched[0]]["status"] == "completed"
    assert len(result["held"]) == 4
    assert result["status"] == "incomplete"
    scheduler = read_json(study / "status/agents.json")
    assert scheduler["jobs"][launched[0]]["state"] == "completed"
    assert scheduler["jobs"][launched[0]]["exit_code"] == 0


def test_random_reference_preserves_original_sampler(build_fixture):
    study, _, _ = build_fixture(approved=True)
    task = load_task(stage_jobs(study, "agents")[0].task_file)
    policy = load_policy(study / "policy.json")
    context = {"task": task.model_dump(mode="json"), "records": [], "history_count": 2}
    original = RandomSearchBackend().call(
        "planner", {**context, "random_search": task.random_search}, policy, task.limits
    )
    reference = RandomReference(task, policy)
    proposal = reference.propose(context, task.limits, focused=False)
    assert proposal.plan == original
    assert reference.name == "random"
    assert reference.usage.calls == 0
    assert reference.metadata["reference_arm"] == "random"


def test_no_execute_returns_plan_without_subprocess(build_fixture, monkeypatch):
    study, _, _ = build_fixture(approved=True)
    monkeypatch.setattr(
        "rsi_ml.research_runner.subprocess.Popen", lambda *_a, **_k: pytest.fail("No execute flag")
    )
    result = run_phase(study, gpus=[], cpu_slots=1)
    assert result["execution"] == "not_requested"
    assert len(result["jobs"]) == 5
    assert not (study / "provenance").exists()
