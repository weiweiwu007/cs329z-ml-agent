"""Updater, playbook and exam logic with a scripted LLM and a fake trainer. Nothing is trained."""

from __future__ import annotations

import json

import pytest

from rsi_ml.rsi.checker import CheckFailure, check_update
from rsi_ml.rsi.session import Rollout
from test_rsi_loop import ANALYSIS, INFO, START, Script, fake_train, make_task, ok_dry_run, proposal


def update(*edits, reason="Because the log shows it.") -> str:
    return json.dumps({"reason": reason, "edits": list(edits)})


def add(text, *runs):
    return {"action": "add", "text": text, "runs": list(runs)}


def practice(tmp_path, task, replies, calls, runs=2, playbook=None, history=None, rollout_id=1, name="p"):
    script = Script(replies)
    session = Rollout(
        task=task, info=INFO, start_results=START, directory=tmp_path / name, llm=script,
        train=fake_train(calls), dry_run=ok_dry_run, runs=runs, arm="study", update=True,
        playbook=playbook, history=history, rollout_id=rollout_id,
    )
    return session, script


def test_updater_edits_and_the_next_proposer_reads_the_playbook(tmp_path):
    task, calls = make_task(), []
    session, script = practice(
        tmp_path, task,
        [proposal(task, learning_rate=0.01), ANALYSIS, update(add("Use wide layers.", "1.1")),
         proposal(task, learning_rate=0.02), ANALYSIS, update()],
        calls,
    )
    status = session.run()
    assert status["stop_reason"] == "completed"
    first, second = session.entries()
    assert first["playbook_edits"][0]["id"] == "b1" and first["playbook_version"] == 1
    assert first["playbook_version_read"] == 0 and second["playbook_version_read"] == 1
    assert second["playbook_edits"] == [] and second["playbook_version"] == 1  # no change is valid
    assert script.asked[0][1].rstrip().endswith("(empty)")
    assert script.asked[3][1].rstrip().endswith("1. Use wide layers.")
    # The updater reads the playbook and the whole practice log; the analyzer never sees the playbook.
    context = json.loads(script.asked[5][2][0]["content"])
    assert context["playbook"] == [{"bullet": 1, "text": "Use wide layers."}]
    assert [item["run"] for item in context["practice_log"]] == ["1.1", "1.2"]
    assert context["practice_log"][0]["playbook_edits"][0]["text"] == "Use wide layers."
    assert "Use wide layers." not in script.asked[4][1] + script.asked[4][2][0]["content"]


def test_rejected_update_gets_the_error_and_three_leave_the_playbook_unchanged(tmp_path):
    task, calls = make_task(), []
    three = update(add("a", "1.1"), add("b", "1.1"), add("c", "1.1"))
    session, script = practice(
        tmp_path, task,
        [proposal(task, learning_rate=0.01), ANALYSIS, three, update(add("Fine.", "1.1")),
         proposal(task, learning_rate=0.02), ANALYSIS, "no", three, update(add("x", "9.9"))],
        calls,
    )
    status = session.run()
    assert status["stop_reason"] == "completed" and len(calls) == 2
    first, second = session.entries()
    assert "At most 2 edits" in script.asked[3][2][-1]["content"]
    assert [b["text"] for b in first["playbook_after"]["bullets"]] == ["Fine."]
    assert len(second["update_check_errors"]) == 3 and second["playbook_edits"] == []
    assert second["playbook_after"] == first["playbook_after"]


def test_check_update_rules():
    bullets = [{"id": f"b{i}", "text": f"t{i}"} for i in range(1, 11)]
    known = {"1.1", "1.2"}
    with pytest.raises(CheckFailure, match="limit is 10"):
        check_update(update(add("new", "1.1")), bullets, 11, known)
    _, edits, after, next_id = check_update(
        update({"action": "delete", "bullet": 3, "runs": ["1.2"]}, add("new", "1.1")), bullets, 11, known
    )
    assert [b["id"] for b in after] == ["b1", "b2", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11"]
    assert next_id == 12 and edits[0]["old_text"] == "t3"
    _, _, after, _ = check_update(
        update({"action": "rewrite", "bullet": 2, "text": "better", "runs": ["1.1"]}), bullets, 11, known
    )
    assert after[1] == {"id": "b2", "text": "better"} and len(after) == 10
    for bad, message in [
        (update({"action": "rewrite", "bullet": 2, "text": "a", "runs": ["1.1"]},
                {"action": "delete", "bullet": 2, "runs": ["1.1"]}), "edited twice"),
        (update({"action": "delete", "bullet": 11, "runs": ["1.1"]}), "from 1 to 10"),
        (update(add("x", "3.3")), "not in the log"),
        (update(add("word " * 41, "1.1")), "41 words"),
        (update({"action": "add", "text": "x", "runs": []}), "non-empty list"),
        (update({"action": "add", "text": "x", "runs": ["1.1"], "bullet": 1}), "exactly the keys"),
        (json.dumps({"reason": "r"}), "exactly the keys"),
    ]:
        with pytest.raises(CheckFailure, match=message):
            check_update(bad, bullets, 11, known)


def test_second_practice_rollout_carries_the_playbook_and_the_history(tmp_path):
    task, calls = make_task(), []
    one, _ = practice(
        tmp_path, task, [proposal(task, learning_rate=0.01), ANALYSIS, update(add("First.", "1.1"))],
        calls, runs=1,
    )
    one.run()
    history = one.entries()
    two, script = practice(
        tmp_path, task,
        [proposal(task, learning_rate=0.03), ANALYSIS,
         update({"action": "rewrite", "bullet": 1, "text": "First, revised.", "runs": ["1.1", "2.1"]})],
        calls, runs=1, playbook=history[-1]["playbook_after"], history=history, rollout_id=2, name="q",
    )
    two.run()
    entry = two.entries()[0]
    assert entry["run"] == "2.1" and entry["playbook_after"]["bullets"] == [{"id": "b1", "text": "First, revised."}]
    assert json.loads(script.asked[0][2][0]["content"])["rollout_log"] == []  # the proposer sees no other rollout
    assert [i["run"] for i in json.loads(script.asked[2][2][0]["content"])["practice_log"]] == ["1.1", "2.1"]


def test_exam_is_one_run_with_a_frozen_playbook_and_no_analyzer(tmp_path):
    task, calls = make_task(), []
    playbook = {"bullets": [{"id": "b4", "text": "Start wide."}], "next_id": 7, "version": 5}
    script = Script([proposal(task, learning_rate=0.01)])
    session = Rollout(
        task=task, info=INFO, start_results=START, directory=tmp_path / "e", llm=script,
        train=fake_train(calls), dry_run=ok_dry_run, runs=1, arm="playbook", playbook=playbook,
        analyze=False,
    )
    status = session.run()
    assert status["stop_reason"] == "completed" and len(script.asked) == 1 and len(calls) == 1
    entry = session.entries()[0]
    assert entry["analysis"] == "" and entry["playbook_edits"] == [] and entry["playbook_after"] is None
    assert entry["playbook_version"] == 5 and script.asked[0][1].rstrip().endswith("1. Start wide.")
    assert json.loads(script.asked[0][2][0]["content"])["task"]["limits"]["training_runs_per_rollout"] == 1


def test_resume_after_an_update_repeats_nothing(tmp_path):
    task, calls = make_task(), []
    session, _ = practice(
        tmp_path, task, [proposal(task, learning_rate=0.01), ANALYSIS, update(add("Keep.", "1.1"))],
        calls, runs=2,
    )
    with pytest.raises(IndexError):  # the script runs out at the second proposer call
        session.run()
    again, script = practice(
        tmp_path, task, [proposal(task, learning_rate=0.02), ANALYSIS, update()], calls, runs=2
    )
    again.run()
    assert len(calls) == 2 and len(script.asked) == 3
    assert script.asked[0][1].rstrip().endswith("1. Keep.")
    assert [e["playbook_version"] for e in again.entries()] == [1, 1]
