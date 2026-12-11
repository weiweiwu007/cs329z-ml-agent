"""One rollout: a bounded loop of proposer -> checker -> trainer -> analyzer (-> updater).

Every step leaves a file before the next one starts, so a stopped rollout resumes without
repeating an LLM call or a training run. The run log is append-only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from collections.abc import Callable

from rsi_ml.schemas import Recipe, TaskSpec, digest
from rsi_ml.storage import now, read_json, write_json

from .checker import CheckFailure, Proposal, check_analysis, check_proposal, check_update
from .prompts import (
    ANALYZER,
    MAX_BULLETS,
    MAX_EDITS,
    NO_REPEAT_ACROSS_ROLLOUTS,
    PROMPT_VERSION,
    RETRY,
    UPDATE_RETRY,
    UPDATER,
    proposer_system,
    render,
)
from .statement import recipe_from, shown_results, task_statement

MAX_MALFORMED = 3
PHASES = {
    "practice": "practice: these training runs are for learning; their scores do not count",
    "exam": "exam: every training run counts",
}


class Rollout:
    def __init__(
        self,
        *,
        task: TaskSpec,
        info: dict,
        start_results: dict,
        directory: Path,
        llm: Callable,
        train: Callable[[Recipe, Path], dict],
        dry_run: Callable[[Recipe, Path], dict],
        runs: int = 6,
        rollout_id: int = 1,
        playbook: dict | None = None,
        arm: str = "barebone",
        analyze: bool = True,
        update: bool = False,
        history: list[dict] | None = None,
        phase: str | None = None,
    ):
        """`playbook` is {"bullets": [{"id", "text"}], "next_id": int, "version": int}.

        `update` switches the updater on (practice rollouts only). `history` holds the log
        entries of earlier practice rollouts; only the updater reads them.
        """
        self.task, self.directory, self.llm = task, Path(directory), llm
        self.train, self.dry_run = train, dry_run
        self.runs, self.rollout_id, self.arm = runs, rollout_id, arm
        self.initial_playbook = playbook or {"bullets": [], "next_id": 1, "version": 0}
        self.playbook = json.loads(json.dumps(self.initial_playbook))
        self.analyze, self.update, self.history = analyze, update, list(history or [])
        self.statement = task_statement(task, info, start_results, runs)
        if phase is not None:
            self.statement = {"phase": PHASES[phase], **self.statement}
        self.start_results = start_results
        self.log_path = self.directory / "log.jsonl"
        self.calls = 0

    # ---- storage -------------------------------------------------------------------------
    def entries(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines() if line]

    def _append(self, entry: dict) -> None:
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")

    def _ask(self, role: str, run: str, system: str, messages: list[dict]) -> str:
        """One LLM call. The raw request and reply are saved whether or not the reply is valid."""
        directory = self.directory / "llm"
        self.calls = len(list(directory.glob("*.json"))) if directory.exists() else 0
        reply = self.llm(system, messages, label=f"{self.task.task_id}/{run}/{role}")
        write_json(
            directory / f"{self.calls + 1:04d}-{role}-run-{run}.json",
            {
                "time": now(),
                "role": role,
                "run": run,
                "system": system,
                "messages": messages,
                "reply": reply.text,
                "truncated": reply.truncated,
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "cost_usd": reply.cost_usd,
                "seconds": reply.seconds,
                "raw": reply.raw,
            },
        )
        return (
            reply.text
            if not reply.truncated
            else "__TRUNCATED__"  # never parsed: a cut-off reply is malformed by definition
        )

    def _converse(self, role, run, system, context, check, retry=RETRY):
        """HW1-style retry: a rejected reply and the exact error go back to the model."""
        messages = [{"role": "user", "content": json.dumps(context, allow_nan=False)}]
        errors = []
        for attempt in range(1, MAX_MALFORMED + 1):
            text = self._ask(role, run, system, messages)
            try:
                if text == "__TRUNCATED__":
                    raise CheckFailure("format", "The reply was cut off before it finished.")
                return check(text, attempt), errors
            except CheckFailure as failure:
                errors.append({"attempt": attempt, "stage": failure.stage, "error": failure.message})
                feedback = retry.format(stage=failure.stage, message=failure.message)
                messages = [
                    *messages,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": feedback},
                ]
        return None, errors

    # ---- context shown to the LLM --------------------------------------------------------
    def _shown(self, entry: dict) -> dict:
        return {
            "run": entry["run"],
            "reason": entry["reason"],
            "settings": entry["settings"],
            "results": shown_results(entry["results"]),
            "analysis": entry["analysis"],
        }

    def _shown_with_edits(self, entry: dict) -> dict:
        return {
            **self._shown(entry),
            "playbook_edits": [
                {key: value for key, value in edit.items() if key != "id"}
                for edit in entry.get("playbook_edits", [])
            ],
            "playbook_edit_reason": entry.get("playbook_reason"),
        }

    def _best_before(self, entries: list[dict]) -> float | None:
        scores = [self.start_results.get("score")]
        scores += [entry["results"].get("score") for entry in entries]
        scores = [score for score in scores if score is not None]
        return max(scores) if scores else None

    # ---- the loop ------------------------------------------------------------------------
    def run(self) -> dict:
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "task": self.task.task_id,
            "task_hash": digest(self.task),
            "seed": self.task.seed,
            "arm": self.arm,
            "rollout": self.rollout_id,
            "runs": self.runs,
            "prompt_version": PROMPT_VERSION,
            "playbook_version": self.initial_playbook["version"],
            "playbook_text": render(self.initial_playbook["bullets"]),
            "playbook": self.initial_playbook,
            "analyze": self.analyze,
            "update": self.update,
            "history_runs": [entry["run"] for entry in self.history],
            "statement": self.statement,
        }
        path = self.directory / "manifest.json"
        if path.exists():
            if digest(read_json(path)) != digest(manifest):
                raise ValueError(f"Rollout directory holds a different protocol: {path}")
        else:
            write_json(path, manifest)
        status_path = self.directory / "status.json"
        if status_path.exists() and read_json(status_path)["finished"]:
            return read_json(status_path)
        stop = "completed"
        for entry in self.entries():  # resume: the playbook is whatever the last run left
            if entry.get("playbook_after") is not None:
                self.playbook = entry["playbook_after"]
        for index in range(len(self.entries()) + 1, self.runs + 1):
            if not self._one_run(index):
                stop = "malformed"
                break
        status = self.summary(finished=True, stop_reason=stop)
        write_json(status_path, status)
        return status

    def _one_run(self, index: int) -> bool:
        run = f"{self.rollout_id}.{index}"
        entries = self.entries()
        run_dir = self.directory / f"run-{index}"
        run_dir.mkdir(exist_ok=True)
        seen = {digest(self.task.initial_recipe): "the starting model"}
        for entry in entries:
            seen[digest(recipe_from(self.task, entry["settings"]))] = f"run {entry['run']}"
        if self.update and NO_REPEAT_ACROSS_ROLLOUTS:  # optional, off by default since v10
            for entry in self.history:
                key = digest(recipe_from(self.task, entry["settings"]))
                seen.setdefault(key, f"practice run {entry['run']} of an earlier rollout")

        # 1. proposer + checker
        proposal_path = run_dir / "proposal.json"
        if not proposal_path.exists():
            context = {
                "task": self.statement,
                "this_is_training_run": index,
                "training_runs_left_after_this_one": self.runs - index,
                "rollout_log": [self._shown(entry) for entry in entries],
            }

            def check(text: str, attempt: int) -> Proposal:
                return check_proposal(
                    text,
                    self.task,
                    seen,
                    lambda recipe: self.dry_run(recipe, run_dir / f"dry-run-{attempt}"),
                )

            proposal, errors = self._converse(
                "proposer", run, proposer_system(render(self.playbook["bullets"])), context, check
            )
            if proposal is None:
                write_json(run_dir / "malformed.json", {"run": run, "check_errors": errors})
                return False
            write_json(
                proposal_path,
                {
                    "reason": proposal.reason,
                    "settings": proposal.settings,
                    "parameter_count": proposal.parameter_count,
                    "dry_run": proposal.dry_run,
                    "check_errors": errors,
                    "playbook_version": self.playbook["version"],
                    "time": now(),
                },
            )
        proposal = read_json(proposal_path)
        recipe = recipe_from(self.task, proposal["settings"])

        # 2. trainer
        results_path = run_dir / "results.json"
        if not results_path.exists():
            trial = run_dir / "trial"
            if trial.exists():  # a training process died with the machine; keep it, train again
                number = len(list(run_dir.glob("trial.interrupted-*"))) + 1
                shutil.move(trial, run_dir / f"trial.interrupted-{number}")
            results = self.train(recipe, trial)
            write_json(results_path, results)
        results = read_json(results_path)

        # 3. analyzer
        analysis_path = run_dir / "analysis.json"
        if not self.analyze and not analysis_path.exists():
            write_json(analysis_path, {"analysis": "", "facts": {}, "check_errors": []})
        if not analysis_path.exists():
            previous_best = self._best_before(entries)
            facts = dict(results.get("facts", {}))
            facts["starting_model_score"] = self.start_results.get("score")
            facts["best_score_before_this_run"] = previous_best
            if results.get("score") is not None and previous_best is not None:
                facts["score_minus_best_before"] = float(
                    f"{results['score'] - previous_best:.5g}"
                )
            context = {
                "task": self.statement,
                "this_run": {
                    "run": run,
                    "reason": proposal["reason"],
                    "settings": proposal["settings"],
                    "results": shown_results(results),
                    "facts_computed_by_code": facts,
                },
                "earlier_runs": [self._shown(entry) for entry in entries],
            }
            analysis, errors = self._converse(
                "analyzer", run, ANALYZER, context, lambda text, attempt: check_analysis(text)
            )
            if analysis is None:
                write_json(run_dir / "malformed.json", {"run": run, "check_errors": errors})
                return False
            write_json(
                analysis_path, {"analysis": analysis, "facts": facts, "check_errors": errors}
            )
        analysis = read_json(analysis_path)

        entry = {
                "run": run,
                "rollout": self.rollout_id,
                "index": index,
                "task": self.task.task_id,
                "seed": self.task.seed,
                "arm": self.arm,
                "reason": proposal["reason"],
                "settings": proposal["settings"],
                "parameter_count": proposal["parameter_count"],
                "check_errors": proposal["check_errors"],
                "dry_run": proposal["dry_run"],
                "results": results,
                "analysis": analysis["analysis"],
                "analysis_facts": analysis["facts"],
                "playbook_version_read": proposal.get("playbook_version", 0),
        }

        # 4. updater: practice rollouts only. Never in the barebone agent or in the exam.
        update = {"reason": None, "edits": [], "playbook_after": None, "check_errors": []}
        if self.update:
            update_path = run_dir / "update.json"
            if not update_path.exists():
                log = [*self.history, *entries]
                context = {
                    "task": self.statement,
                    "playbook": [
                        {"bullet": number, "text": bullet["text"]}
                        for number, bullet in enumerate(self.playbook["bullets"], 1)
                    ],
                    "bullets_allowed": MAX_BULLETS,
                    "edits_allowed": MAX_EDITS,
                    "run_that_just_finished": run,
                    "practice_log": [
                        *[self._shown_with_edits(item) for item in log],
                        self._shown(entry),
                    ],
                }
                known = {item["run"] for item in log} | {run}
                bullets, next_id = self.playbook["bullets"], self.playbook["next_id"]
                checked, errors = self._converse(
                    "updater", run, UPDATER, context,
                    lambda text, attempt: check_update(text, bullets, next_id, known),
                    retry=UPDATE_RETRY,
                )
                after = dict(self.playbook)
                reason, edits = None, []
                if checked is not None:  # three rejected replies: the playbook stays as it is
                    reason, edits, new_bullets, new_next = checked
                    after = {
                        "bullets": new_bullets,
                        "next_id": new_next,
                        "version": self.playbook["version"] + (1 if edits else 0),
                    }
                write_json(
                    update_path,
                    {"reason": reason, "edits": edits, "playbook_after": after,
                     "check_errors": errors, "rejected": checked is None, "time": now()},
                )
            update = read_json(update_path)
            self.playbook = update["playbook_after"]
        self._append(
            {
                **entry,
                "playbook_version": self.playbook["version"],
                "playbook_edits": update["edits"],
                "playbook_reason": update["reason"],
                "playbook_after": update["playbook_after"],
                "update_check_errors": update["check_errors"],
                "time": now(),
            }
        )
        write_json(self.directory / "status.json", self.summary(finished=False, stop_reason=None))
        return True

    def summary(self, *, finished: bool, stop_reason: str | None) -> dict:
        entries = self.entries()
        best, seconds, rows = self.start_results.get("score"), 0.0, []
        for entry in entries:
            results = entry["results"]
            seconds += results["gpu_seconds"]
            if results.get("score") is not None and (best is None or results["score"] > best):
                best = results["score"]
            rows.append(
                {
                    "run": entry["run"],
                    "status": results["status"],
                    "score": results.get("score"),
                    "best_epoch_score": results.get("best_epoch_score"),
                    "epochs_completed": results["epochs_completed"],
                    "gpu_seconds": results["gpu_seconds"],
                    "cumulative_gpu_seconds": round(seconds, 3),
                    "best_score_so_far": best,
                    "parameter_count": entry["parameter_count"],
                    "check_errors": len(entry["check_errors"]),
                }
            )
        return {
            "task": self.task.task_id,
            "seed": self.task.seed,
            "arm": self.arm,
            "rollout": self.rollout_id,
            "metric": self.task.metric,
            "starting_score": self.start_results.get("score"),
            "runs_done": len(entries),
            "runs": rows,
            "finished": finished,
            "stop_reason": stop_reason,
            "time": now(),
        }
