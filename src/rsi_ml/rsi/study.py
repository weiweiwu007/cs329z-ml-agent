"""Study (practice rollouts with the updater), exam (frozen playbook) and ablations.

Two phases. Study: the agent works on the practice task and edits its playbook after every
training run. Exam: the playbook is frozen and the agent works on tasks it has not seen. The
barebone agent takes the same exam with an empty playbook.
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from rsi_ml.storage import now, read_json, write_json

from .prompts import render
from .tasks import build_task, task_info

EMPTY = {"bullets": [], "next_id": 1, "version": 0}


@contextmanager
def locked(path: Path):
    """Several GPUs share one output folder; shared steps run one process at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _session(data, out, name, seed, directory, llm, *, runs, arm, playbook, analyze, update,
             phase, history=None, rollout_id=1):
    from rsi_ml.tasks.registry import prepare_task

    from .cli import starting_model
    from .session import Rollout
    from .trainer import dry_run, train

    with locked(out / "locks" / f"start-{name}.lock"):
        start = starting_model(data, out, name)
    task = build_task(data, name, seed)
    prepared = out / "prepared" / name / f"seed-{seed}"
    with locked(out / "locks" / f"prepared-{name}-{seed}.lock"):
        prepare_task(task, prepared)
    return Rollout(
        task=task,
        info=task_info(name),
        start_results=start,
        directory=directory,
        llm=llm,
        train=lambda recipe, trial: train(
            task, recipe, prepared, trial, task.limits.per_trial_seconds
        ),
        dry_run=lambda recipe, where: dry_run(task, recipe, where),
        runs=runs,
        rollout_id=rollout_id,
        playbook=playbook,
        arm=arm,
        analyze=analyze,
        update=update,
        history=history,
        phase=phase,
    )


def _score(value) -> str:
    return "none" if value is None else f"{100 * value:.2f}"


def _save_playbook(root: Path, name: str, label: str, rollouts: int, runs: int,
                   playbook: dict, history: list[dict], finished: bool) -> None:
    edits = [
        {"run": entry["run"], "score": entry["results"].get("score"),
         "reason": entry.get("playbook_reason"), "edits": entry.get("playbook_edits", []),
         "bullets_after": (entry.get("playbook_after") or {}).get("bullets")}
        for entry in history
    ]
    write_json(
        root / "playbook.json",
        {"task": name, "label": label, "rollouts": rollouts, "runs_per_rollout": runs,
         "runs_done": len(history), "finished": finished, "time": now(), **playbook,
         "history": edits},
    )
    lines = [f"# Playbook `{label}` (practice task: {name})", "",
             f"{len(history)} practice training runs, playbook version {playbook['version']}.", ""]
    lines += [f"{number}. {bullet['text']}  `{bullet['id']}`"
              for number, bullet in enumerate(playbook["bullets"], 1)] or ["(empty)"]
    lines += ["", "## Edit history", ""]
    for item in edits:
        lines.append(f"- **Run {item['run']}** (score {_score(item['score'])}): "
                     + (item["reason"] or "no update recorded"))
        for edit in item["edits"]:
            what = edit.get("text", edit.get("old_text", ""))
            lines.append(f"  - {edit['action']} `{edit['id']}` (runs {', '.join(edit['runs'])}): {what}")
    (root / "playbook.md").write_text("\n".join(lines) + "\n")


def study(data: Path, out: Path, name: str, label: str, rollouts: int, runs: int, llm,
          seed: int | None = None) -> dict:
    """Practice: `rollouts` rollouts on one task; the playbook is carried from one to the next."""
    root = out / "study" / label
    playbook, history = json.loads(json.dumps(EMPTY)), []
    for number in range(1, rollouts + 1):
        session = _session(
            data, out, name, seed or number, root / f"rollout-{number}", llm, runs=runs, arm="study",
            playbook=playbook, analyze=True, update=True, phase="practice", history=list(history),
            rollout_id=number,
        )
        status = session.run()
        entries = session.entries()
        history += entries
        for entry in entries:
            if entry.get("playbook_after") is not None:
                playbook = entry["playbook_after"]
        _save_playbook(root, name, label, rollouts, runs, playbook, history,
                       finished=number == rollouts)
        scores = " ".join(_score(row["score"]) for row in status["runs"])
        print(f"study {label} rollout {number}: {scores} | bullets {len(playbook['bullets'])} "
              f"(version {playbook['version']}) | {status['stop_reason']}", flush=True)
        # A rollout that ended on three rejected replies keeps its finished runs; the study goes on.
    return read_json(root / "playbook.json")


def load_playbook(path: Path | None, drop: str | None = None) -> dict | None:
    """A finished study's playbook, optionally with one bullet removed (by id, for ablations)."""
    if path is None:
        return None
    saved = read_json(path)
    if not saved["finished"]:
        raise ValueError(f"The study that wrote {path} has not finished.")
    bullets = saved["bullets"]
    if drop is not None:
        if drop not in {bullet["id"] for bullet in bullets}:
            raise ValueError(f"No bullet {drop} in {path}.")
        bullets = [bullet for bullet in bullets if bullet["id"] != drop]
    return {"bullets": bullets, "next_id": saved["next_id"], "version": saved["version"]}


def exam(data: Path, out: Path, name: str, arm: str, playbook: dict | None, seeds: list[int],
         runs: int, llm) -> list[dict]:
    """Exam: the playbook is frozen. With one training run there is no analyzer and no feedback."""
    rows = []
    for seed in seeds:
        directory = out / "exam" / name / arm / f"seed-{seed}"
        session = _session(
            data, out, name, seed, directory, llm, runs=runs, arm=arm, playbook=playbook,
            analyze=runs > 1, update=False, phase="exam",
        )
        status = session.run()
        scores = " ".join(_score(row["score"]) for row in status["runs"])
        print(f"exam {name} {arm} seed {seed}: {scores} | {status['stop_reason']}", flush=True)
        rows.append(status)
    return rows


def ablate(data: Path, out: Path, name: str, label: str, playbook_path: Path, seeds: list[int],
           runs: int, llm, only: list[str] | None = None) -> None:
    """Remove one bullet at a time from the final playbook and retake the exam."""
    for bullet in read_json(playbook_path)["bullets"]:
        if only and bullet["id"] not in only:
            continue
        exam(data, out, name, f"{label}-minus-{bullet['id']}",
             load_playbook(playbook_path, bullet["id"]), seeds, runs, llm)


def show(playbook: dict | None) -> str:
    return render(playbook["bullets"]) if playbook else "(empty)"
