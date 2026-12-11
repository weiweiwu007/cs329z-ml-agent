"""Loop logic of the self-improvement agent with a scripted LLM and a fake trainer.

No model is built or trained here: the trainer and the dry run are replaced by functions.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rsi_ml.rsi.checker import CheckFailure, check_analysis, check_proposal
from rsi_ml.rsi.protocol import ProtocolError, parse_object
from rsi_ml.rsi.session import Rollout
from rsi_ml.rsi.statement import editable_fields, settings_of
from rsi_ml.rsi.tasks import _MLP_START
from rsi_ml.schemas import TaskSpec


def make_task(max_epochs=20) -> TaskSpec:
    return TaskSpec.model_validate(
        {
            "task_id": "toy",
            "adapter": "mlp_classification",
            "purpose": "evaluation",
            "protocol_status": "ready",
            "dataset": {
                "kind": "local_csv",
                "identity": "toy",
                "revision": "r",
                "input_dim": 8,
                "num_classes": 3,
                "standardize": True,
                "seed": 0,
                "train_rows": 100,
                "validation_rows": 50,
                "test_rows": 50,
            },
            "initial_recipe": _MLP_START,
            "metric": "accuracy",
            "target": 0.99,
            "seed": 1,
            "device": "cpu",
            "limits": {
                "max_trials": 6,
                "max_parameters": 10**13,
                "max_epochs": max_epochs,
                "per_trial_seconds": 60,
                "total_compute_seconds": 360,
                "max_api_calls": 100,
                "max_context_chars": 100000,
                "max_output_tokens": 1000,
            },
            "recipe_policy": "constraints",
        }
    )


START = {"status": "completed", "score": 0.5, "epochs_completed": 5, "gpu_seconds": 1.0, "curve": []}
INFO = {"description": "Toy task.", "input": "8 numbers"}


def proposal(task, **changes) -> str:
    settings = {**settings_of(task, task.initial_recipe), **changes}
    return json.dumps({"reason": "Try it.", "settings": settings})


class Script:
    """Replies in order; records what it was asked."""

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, system, messages, *, label=""):
        self.asked.append((label, system, messages))
        text = self.replies.pop(0)
        return SimpleNamespace(
            text=text, truncated=False, input_tokens=1, output_tokens=1, cost_usd=0.0, seconds=0.0, raw={}
        )


def fake_train(calls):
    def train(recipe, trial):
        calls.append(recipe)
        score = 0.5 + 0.01 * len(calls)
        return {
            "status": "completed",
            "error": None,
            "epochs_requested": recipe.epochs,
            "epochs_completed": recipe.epochs,
            "cut_by_time_limit": False,
            "gpu_seconds": 2.0,
            "seconds_per_epoch": 0.4,
            "parameter_count": 10,
            "score": score,
            "best_epoch_score": score,
            "best_epoch": recipe.epochs,
            "curve": [],
            "facts": {},
        }

    return train


def ok_dry_run(recipe, where):
    return {"ok": True}


def rollout(tmp_path, task, replies, calls, dry_run=ok_dry_run, runs=2, train=None):
    script = Script(replies)
    session = Rollout(
        task=task, info=INFO, start_results=START, directory=tmp_path / "r", llm=script,
        train=train or fake_train(calls), dry_run=dry_run, runs=runs,
    )
    return session, script


ANALYSIS = json.dumps({"analysis": "It improved."})


def test_protocol_is_strict():
    assert parse_object('{"a": 1}', {"a"}) == {"a": 1}
    for bad in ("", "```json\n{}\n```", '{"a": 1} extra', '{"a": 1, "a": 2}', "[1]", '{"b": 1}', '{"a": NaN}'):
        with pytest.raises(ProtocolError):
            parse_object(bad, {"a"})


def test_two_runs_are_logged_in_order(tmp_path):
    task, calls = make_task(), []
    session, script = rollout(
        tmp_path, task,
        [proposal(task, learning_rate=0.01), ANALYSIS, proposal(task, learning_rate=0.02), ANALYSIS],
        calls,
    )
    status = session.run()
    assert status["finished"] and status["stop_reason"] == "completed"
    entries = session.entries()
    assert [e["run"] for e in entries] == ["1.1", "1.2"]
    assert [e["settings"]["learning_rate"] for e in entries] == [0.01, 0.02]
    assert status["runs"][-1]["best_score_so_far"] == pytest.approx(0.52)
    # The second proposer call sees run 1.1 with its analysis; the barebone playbook is empty.
    _, system, messages = script.asked[2]
    context = json.loads(messages[0]["content"])
    assert context["rollout_log"][0]["analysis"] == "It improved."
    assert system.rstrip().endswith("(empty)")
    assert sorted(context["task"]["settings_fields"]) == editable_fields(task)
    assert "max_parameters" not in json.dumps(context)


def test_rejected_replies_get_the_error_back_and_cost_no_run(tmp_path):
    task, calls = make_task(), []
    missing = json.dumps({"reason": "x", "settings": {"learning_rate": 0.1}})
    session, script = rollout(
        tmp_path, task, ["not json", missing, proposal(task, dropout=0.2), ANALYSIS], calls, runs=1
    )
    session.run()
    entry = session.entries()[0]
    assert [e["stage"] for e in entry["check_errors"]] == ["format", "fields"]
    assert len(calls) == 1
    third = script.asked[2][2]
    assert third[-1]["role"] == "user" and "CHECK FAILED at step 'fields'" in third[-1]["content"]
    assert third[-2] == {"role": "assistant", "content": missing}


def test_three_malformed_replies_end_the_rollout(tmp_path):
    task, calls = make_task(), []
    session, _ = rollout(tmp_path, task, ["a", "b", "c"], calls)
    status = session.run()
    assert status["stop_reason"] == "malformed" and status["runs_done"] == 0 and not calls
    assert session.run()["stop_reason"] == "malformed"  # finished: nothing is asked again


def test_limits_duplicates_and_dry_run_are_checked(tmp_path):
    task = make_task(max_epochs=10)
    seen = {}
    with pytest.raises(CheckFailure) as failure:
        check_proposal(proposal(task, epochs=11), task, seen, lambda recipe: {"ok": True})
    assert failure.value.stage == "limits"
    with pytest.raises(CheckFailure) as failure:
        check_proposal(proposal(task, dropout=1.5), task, seen, lambda recipe: {"ok": True})
    assert failure.value.stage == "fields"
    with pytest.raises(CheckFailure) as failure:
        check_proposal(proposal(task, pooling="mean"), task, seen, lambda recipe: {"ok": True})
    assert failure.value.stage == "fields"
    with pytest.raises(CheckFailure) as failure:
        check_proposal(
            proposal(task, dropout=0.3), task, seen,
            lambda recipe: {"ok": False, "error": "OutOfMemoryError: CUDA out of memory"},
        )
    assert failure.value.stage == "dry run" and "out of memory" in failure.value.message
    accepted = check_proposal(proposal(task, dropout=0.3), task, seen, lambda recipe: {"ok": True})
    from rsi_ml.schemas import digest

    with pytest.raises(CheckFailure) as failure:
        check_proposal(
            proposal(task, dropout=0.3), task, {digest(accepted.recipe): "run 1.1"},
            lambda recipe: {"ok": True},
        )
    assert "already trained" in failure.value.message
    with pytest.raises(CheckFailure):
        check_analysis(json.dumps({"analysis": ""}))


def test_resume_repeats_no_llm_call_and_no_finished_run(tmp_path):
    task, calls = make_task(), []

    def broken(recipe, trial):
        raise RuntimeError("machine died")

    session, script = rollout(
        tmp_path, task, [proposal(task, dropout=0.2)], calls, runs=1, train=broken
    )
    with pytest.raises(RuntimeError):
        session.run()
    session, script = rollout(tmp_path, task, [ANALYSIS], calls, runs=1)
    status = session.run()
    assert status["stop_reason"] == "completed" and len(calls) == 1
    assert [label.split("/")[-1] for label, _, _ in script.asked] == ["analyzer"]
