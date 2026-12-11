"""V2 search and comparative learning; trusted training remains the V1 implementation.

Recipe parents are search provenance, never weight-continuation instructions. A durable
receipt surrounds each paid call and execution. Recovery replays receipts and refuses
unaccounted work instead of silently granting a fresh experiment or API call.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .agents import BackendError, BudgetExceeded, ProviderUnavailable
from .baselines import adopt_baseline
from .context import attempt_table, knowledge_for, public_task
from .diagnostics import diagnostic_report
from .evaluation import summarize_run
from .report import write_report
from .research_agents import (
    COMPONENT_FIELDS,
    MAX_LESSONS,
    LessonDraft,
    ResearchProposal,
    Selection,
    validate_focus,
)
from .research_budget import BudgetLedgerUnavailable, SharedBudgetExceeded
from .schemas import Experiment, Recipe, RunSummary, TaskSpec, TrialResult, Usage, digest
from .storage import (
    RunLock,
    comparable_environment,
    environment,
    read_events,
    read_json,
    write_json,
)
from .tasks.base import require_device
from .tasks.mlp import file_hash
from .tasks.registry import prepare_task, recipe_rules, run_trial, validate_recipe
from .workflow import MAX_RECIPE_REPAIRS, State, Workflow, failure_reason, preflight

DESIGN_VERSION = "v2-search-refinement"


class ResearchState(State, total=False):
    design_version: str
    branches: dict[str, dict]
    trial_metadata: dict[str, dict]
    lessons: list[dict]
    selection: dict | None
    proposal: dict | None
    branch_creation_required: bool
    analyst_feedback: dict | None
    analyst_repairs: int
    selection_feedback: dict | None
    selection_repairs: int


def variant_settings(variant: str) -> dict:
    if variant not in {"A", "B", "C", "D"}:
        raise ValueError("V2 variants are A, B, C, and D.")
    return {
        "design_version": DESIGN_VERSION,
        "search": "two_lineages" if variant in {"B", "D"} else "global_best",
        "refinement": "focused_with_lessons" if variant in {"C", "D"} else "direct",
        "branch_count": 2 if variant in {"B", "D"} else 1,
        "detailed_error_reports": True,
        "automatic_diagnostics": True,
        "separate_reviewer": False,
        "max_repairs": MAX_RECIPE_REPAIRS,
        "memory_initialization": "empty_per_run",
        "parent_weights_reused": False,
    }


def _brief_key(text: str) -> str:
    return " ".join(text.casefold().split())


class ResearchWorkflow(Workflow):
    def __init__(
        self,
        task: TaskSpec,
        policy,
        backend,
        root: Path,
        *,
        variant: str,
        baseline_dir: Path,
        variant_settings: dict | None = None,
    ):
        super().__init__(task, policy, backend, root, variant=variant, baseline_dir=baseline_dir)
        expected = globals()["variant_settings"](variant)
        supplied = variant_settings or {}
        conflicts = [key for key in supplied if key in expected and supplied[key] != expected[key]]
        if conflicts:
            raise ValueError("Variant settings contradict V2: " + ", ".join(conflicts))
        self.settings = {**expected, **supplied}
        self.branched = variant in {"B", "D"}
        self.focused = variant in {"C", "D"}
        self._operation: str | None = None
        self._resume_operation: dict | None = None

    def _operation_dir(self) -> Path:
        if not self._operation:
            raise RuntimeError("Research operations require a durable graph boundary.")
        return self.root / "research" / "operations" / self._operation

    def _best(self, records: list[dict]) -> dict:
        completed = [r for r in records if r["result"]["status"] == "completed"]
        if not completed:
            raise ValueError("V2 needs a completed verified baseline.")
        # Stable ties retain the earlier recipe; only code-produced scores rank models.
        return max(completed, key=lambda r: r["result"]["metrics"][self.task.metric])

    def _record_by_id(self, state: dict, trial_id: str) -> dict:
        for record in state["experiments"]:
            if record["trial_id"] == trial_id and record["result"]["status"] == "completed":
                return record
        raise ValueError(f"Parent/evidence must name a completed current-run trial: {trial_id}.")

    def _public_record(self, state: dict, record: dict) -> dict:
        result = deepcopy(record)
        result["result"].pop("artifact_hashes", None)
        trial_id = record["trial_id"]
        if trial_id in state.get("diagnostic_reports", {}):
            result["diagnostic_report"] = state["diagnostic_reports"][trial_id]
        if trial_id in state.get("trial_metadata", {}):
            result["research"] = state["trial_metadata"][trial_id]
        return result

    def _comparison(self, state: dict) -> dict:
        candidate = state["experiments"][-1]
        metadata = state["trial_metadata"][candidate["trial_id"]]
        parent = self._record_by_id(state, metadata["parent_trial_id"])
        parent_score = parent["result"]["metrics"][self.task.metric]
        candidate_score = candidate["result"]["metrics"][self.task.metric]
        parent_cost = parent["result"]["compute_seconds"]
        candidate_cost = candidate["result"]["compute_seconds"]
        return {
            "parent_trial_id": parent["trial_id"],
            "candidate_trial_id": candidate["trial_id"],
            "branch_id": metadata["branch_id"],
            "component": metadata["component"],
            "recipe_diff": {
                key: {"before": parent["recipe"][key], "after": value}
                for key, value in candidate["recipe"].items()
                if value != parent["recipe"][key]
            },
            "metric": self.task.metric,
            "parent_score": parent_score,
            "candidate_score": candidate_score,
            "score_delta": candidate_score - parent_score,
            "parent_compute_seconds": parent_cost,
            "candidate_compute_seconds": candidate_cost,
            "compute_delta_seconds": candidate_cost - parent_cost,
            "outcome": "improved"
            if candidate_score > parent_score
            else ("regressed" if candidate_score < parent_score else "tied"),
            "evidence_scope": "One paired training seed; changes are a bundle, not a causal law.",
            "parent": self._public_record(state, parent),
            "candidate": self._public_record(state, candidate),
        }

    def _context(self, state: dict, role: str) -> dict:
        records = state["experiments"]
        context = {
            "task": public_task(self.task),
            "role": role,
            "recipe_rules": recipe_rules(self.task),
            "knowledge": knowledge_for(self.task.adapter),
            "records": [self._public_record(state, r) for r in records],
            "all_attempts": attempt_table(self.task, records),
            "history_count": len(records),
            "history_omitted": 0,
            "branches": deepcopy(state["branches"]),
            "trial_metadata": deepcopy(state["trial_metadata"]),
            "lessons": [
                {
                    **{key: value for key, value in lesson.items() if key != "comparison"},
                    "comparison": {
                        key: value
                        for key, value in lesson["comparison"].items()
                        if key not in {"parent", "candidate"}
                    },
                }
                for lesson in state["lessons"][-MAX_LESSONS:]
            ]
            if self.focused
            else [],
            "lessons_omitted": max(0, len(state["lessons"]) - MAX_LESSONS),
            "remaining": {
                "trials": self.task.limits.max_trials - len(records),
                "compute_seconds": max(
                    0,
                    self.task.limits.total_compute_seconds
                    - sum(r["result"]["compute_seconds"] for r in records)
                    - state.get("diagnostic_seconds", 0),
                ),
                "api_calls": max(0, self.task.limits.max_api_calls - self.backend.usage.calls),
            },
            "tools": {},
            "component_fields": {key: sorted(value) for key, value in COMPONENT_FIELDS.items()},
            "branch_creation_required": state.get("branch_creation_required", False),
            "parent_semantics": "Recipe lineage only; each candidate uses the prescribed initialization.",
        }
        if state.get("selection"):
            selection = state["selection"]
            context["selection"] = deepcopy(selection)
            context["selected_branch"] = selection["branch_id"]
            context["selected_parent"] = self._public_record(
                state, self._record_by_id(state, selection["parent_trial_id"])
            )
        if role == "selector":
            context["allowed_parents"] = [
                {"branch_id": name, "parent_trial_id": branch["best_trial_id"]}
                for name, branch in sorted(state["branches"].items())
            ]
            context["selection_feedback"] = state.get("selection_feedback")
        elif role == "proposer":
            context["recipe_feedback"] = state.get("recipe_feedback")
        elif role == "analyst":
            # Both measured records already appear in records. Do not send their
            # diagnostics/curves three times through comparison and selected_parent.
            context["comparison"] = {
                key: value
                for key, value in self._comparison(state).items()
                if key not in {"parent", "candidate"}
            }
            context.pop("selected_parent", None)
            context["analyst_feedback"] = state.get("analyst_feedback")
        # All arms use the same compaction rule. Complete inputs remain in the journal.
        # Never remove the selected parent, baseline, current trial, or global best.
        protected = {
            records[0]["trial_id"],
            records[-1]["trial_id"],
            self._best(records)["trial_id"],
        }
        if role == "selector":
            protected.update(branch["best_trial_id"] for branch in state["branches"].values())
        if state.get("selection"):
            protected.add(state["selection"]["parent_trial_id"])
        limit = self.task.limits.max_context_chars - 16000
        # DSPy inserts serialized context into another JSON string in its messages;
        # escaped newlines/quotes therefore count again at the actual API boundary.
        while len(json.dumps(json.dumps(context, sort_keys=True))) > limit:
            removable = next(
                (r for r in context["records"] if r["trial_id"] not in protected), None
            )
            if removable is None:
                raise BudgetExceeded("Essential V2 context exceeds its declared character budget.")
            context["records"].remove(removable)
            context["history_omitted"] += 1
        return context

    def _research_call(self, role: str, state: dict):
        contracts = {"selector": Selection, "proposer": ResearchProposal, "analyst": LessonDraft}
        path = self._operation_dir() / "call.json"
        if path.exists():
            receipt = read_json(path)
            if receipt["status"] == "completed":
                self.backend.restore_usage(Usage.model_validate(receipt["usage_after"]))
                state["usage"] = receipt["usage_after"]
                self.store.event(
                    "research_call_replayed", {"role": role, "operation": self._operation}
                )
                return contracts[role].model_validate(receipt["output"])
            if receipt["status"] == "failed" and "usage_after" in receipt:
                self.backend.restore_usage(Usage.model_validate(receipt["usage_after"]))
                state["usage"] = receipt["usage_after"]
                error_types = {
                    "BackendError": BackendError,
                    "BudgetExceeded": BudgetExceeded,
                    "ProviderUnavailable": ProviderUnavailable,
                    "ValueError": ValueError,
                    "SharedBudgetExceeded": SharedBudgetExceeded,
                    "BudgetLedgerUnavailable": BudgetLedgerUnavailable,
                }
                if receipt["error_type"] in error_types:
                    raise error_types[receipt["error_type"]](receipt["error"])
            raise RuntimeError(
                "Paid call has no replayable response; refusing an unaccounted retry."
            )
        context = self._context(state, role)
        receipt = {
            "role": role,
            "status": "started",
            "context": context,
            "usage_before": self.backend.usage.model_dump(mode="json"),
        }
        write_json(path, receipt)
        self.store.event(
            "agent_input", {"role": role, "context": context, "operation": self._operation}
        )
        try:
            if role == "selector":
                output = self.backend.select(context, self.task.limits)
            elif role == "proposer":
                output = self.backend.propose(context, self.task.limits, focused=self.focused)
            else:
                output = self.backend.learn(context, self.task.limits)
            output = contracts[role].model_validate(output)
        except Exception as error:
            receipt.update(
                status="failed", error_type=type(error).__name__, error=failure_reason(error)
            )
            raise
        else:
            receipt.update(status="completed", output=output.model_dump(mode="json"))
            return output
        finally:
            state["usage"] = self.backend.usage.model_dump(mode="json")
            receipt["usage_after"] = state["usage"]
            # The typed backend may reject a parsed reply for an invalid citation or
            # parent. Preserve that safe model-generated object for failure analysis.
            returned = getattr(self.backend, "last_research_output", None)
            if returned is not None:
                receipt["returned_output"] = deepcopy(returned)
            # Preserve upstream model text even when JSON/schema parsing failed.
            # The backend exposes response.text only, never provider headers or keys.
            response_text = getattr(self.backend, "last_research_response_text", None)
            if response_text is not None:
                receipt["response_text"] = response_text
            write_json(path, receipt)
            self.store.event(
                "agent_output",
                {
                    "role": role,
                    "status": receipt["status"],
                    "output": receipt.get("output"),
                    "error_type": receipt.get("error_type"),
                    "error": receipt.get("error"),
                    "usage": state["usage"],
                    "operation": self._operation,
                },
            )

    def _guard(self, state: ResearchState) -> ResearchState:
        reason = self._stop_reason(state)
        state.update(
            stop_reason=reason or "",
            next_node="finish" if reason else "selection",
            plan=None,
            recipe=None,
            proposal=None,
            selection=None,
            recipe_feedback=None,
            decision_repairs=0,
            selection_feedback=None,
            selection_repairs=0,
            analyst_feedback=None,
            analyst_repairs=0,
        )
        return state

    def _budget_boundary(self, state: dict, error: BudgetExceeded) -> None:
        self.store.event(
            "research_budget_boundary",
            {"error_type": type(error).__name__, "error": failure_reason(error)},
        )
        if (
            isinstance(error, SharedBudgetExceeded)
            or self.backend.usage.calls < self.task.limits.max_api_calls
        ):
            # A project-level dollar guard or a prompt-size problem does not mean this
            # independent scientific run finished its per-run experiment allowance.
            raise error
        state.update(next_node="finish", stop_reason="api_budget_exhausted")

    def _selection(self, state: ResearchState) -> ResearchState:
        branches = state["branches"]
        state["branch_creation_required"] = self.branched and len(branches) < 2
        if not self.branched:
            choice = Selection(
                branch_id="main",
                parent_trial_id=self._best(state["experiments"])["trial_id"],
                rationale="Deterministic selection of the best completed validation score.",
            )
        elif len(branches) < 2:
            choice = Selection(
                branch_id=f"branch-{len(branches) + 1}",
                parent_trial_id="trial-0000",
                rationale="Establish a distinct approach from the common baseline.",
            )
        else:
            try:
                choice = self._research_call("selector", state)
                if choice.branch_id not in branches:
                    raise BackendError("Selector must choose an existing branch.")
                if choice.parent_trial_id != branches[choice.branch_id]["best_trial_id"]:
                    raise BackendError("Selector must choose that branch's best completed parent.")
                self._record_by_id(state, choice.parent_trial_id)
            except BudgetExceeded as error:
                self._budget_boundary(state, error)
                return state
            except (BackendError, ValueError) as error:
                repairs = state.get("selection_repairs", 0)
                if repairs < MAX_RECIPE_REPAIRS:
                    state.update(
                        selection_repairs=repairs + 1,
                        selection_feedback={"problem": failure_reason(error)},
                        next_node="selection",
                    )
                else:
                    self._reject(state, "Selection failed: " + failure_reason(error))
                return state
        state["selection"] = choice.model_dump(mode="json")
        self.store.event(
            "parent_selected",
            {**state["selection"], "branch_creation": state["branch_creation_required"]},
        )
        state["next_node"] = "proposal"
        return state

    def _reject(self, state: dict, error: str) -> None:
        trial_id = self._trial_id(state)
        self._record(state, TrialResult(status="rejected", compute_seconds=0, error=error))
        metadata = self._metadata(state)
        metadata["rejection"] = error
        state["trial_metadata"][trial_id] = metadata
        write_json(self.root / "trials" / trial_id / "research.json", metadata)
        self.store.event("research_attempt_rejected", {"trial_id": trial_id, **metadata})
        state["next_node"] = "guard"

    def _metadata(self, state: dict) -> dict:
        proposal = state.get("proposal") or {}
        selected = state.get("selection") or {}
        return {
            "design_version": DESIGN_VERSION,
            "parent_trial_id": selected.get("parent_trial_id"),
            "branch_id": selected.get("branch_id"),
            "selection": deepcopy(selected),
            "component": proposal.get("component"),
            "approach": proposal.get("approach"),
            "used_lesson_ids": proposal.get("used_lesson_ids", []),
            "changed_fields": proposal.get("changed_fields", []),
            "branch_creation": state.get("branch_creation_required", False),
            "proposal_operation": proposal.get("operation"),
        }

    def _proposal(self, state: ResearchState) -> ResearchState:
        state["plan"], state["proposal"], state["recipe"] = None, None, None
        try:
            proposal = self._research_call("proposer", state)
            state["proposal"] = proposal.model_dump(mode="json")
            state["proposal"]["operation"] = self._operation
            state["plan"] = proposal.plan.model_dump(mode="json")
            selected = state["selection"]
            parent = self._record_by_id(state, selected["parent_trial_id"])
            changed = validate_focus(
                Recipe.model_validate(parent["recipe"]), proposal, focused=self.focused
            )
            validate_recipe(self.task, proposal.plan.recipe)
            if proposal.plan.diagnostic_trial_id:
                raise BackendError(
                    "All reports are automatic; proposals cannot request another diagnostic step."
                )
            if proposal.plan.stop:
                raise BackendError(
                    "The declared experiment budget controls stopping; set stop false."
                )
            completed_ids = {
                r["trial_id"] for r in state["experiments"] if r["result"]["status"] == "completed"
            }
            valid_evidence = completed_ids | {k["id"] for k in knowledge_for(self.task.adapter)}
            if set(proposal.plan.evidence_ids) - valid_evidence:
                raise BackendError(
                    "Proposal cites evidence outside completed trials and supplied knowledge."
                )
            valid_lessons = {lesson["lesson_id"] for lesson in state["lessons"]}
            if set(proposal.used_lesson_ids) - valid_lessons:
                raise BackendError("Proposal cites an unknown current-run lesson.")
            if not self.focused and proposal.used_lesson_ids:
                raise BackendError("Direct refinement has no comparative lesson memory.")
            if state["branch_creation_required"]:
                if not proposal.approach.strip():
                    raise BackendError("A new branch requires a distinct approach brief.")
                for branch in state["branches"].values():
                    if _brief_key(proposal.approach) == _brief_key(branch["approach"]):
                        raise BackendError(
                            "The second branch must propose a different approach brief."
                        )
                    origin = next(
                        r
                        for r in state["experiments"]
                        if r["trial_id"] == branch["origin_trial_id"]
                    )
                    if origin.get("recipe") == proposal.plan.recipe.model_dump(mode="json"):
                        raise BackendError(
                            "The second branch must start with a different executable recipe."
                        )
                state["branches"][selected["branch_id"]] = {
                    "approach": proposal.approach,
                    "origin_trial_id": self._trial_id(state),
                    "best_trial_id": "trial-0000",
                    "trial_ids": [],
                }
            state["proposal"]["changed_fields"] = changed
            state["recipe"] = proposal.plan.recipe.model_dump(mode="json")
            state["recipe_feedback"] = None
            state["next_node"] = "execute"
        except BudgetExceeded as error:
            self._budget_boundary(state, error)
        except (BackendError, ValueError) as error:
            repairs = state.get("decision_repairs", 0)
            if repairs < MAX_RECIPE_REPAIRS:
                state.update(
                    decision_repairs=repairs + 1,
                    recipe_feedback={
                        "problem": failure_reason(error),
                        "rejected_recipe": state["plan"]["recipe"] if state.get("plan") else None,
                        "repairs_left": MAX_RECIPE_REPAIRS - repairs - 1,
                        "note": "No training occurred; repair the proposal while preserving the selected parent.",
                    },
                    next_node="proposal",
                )
                self.store.event("recipe_repair_requested", state["recipe_feedback"])
            else:
                self._reject(state, "Planning failed: " + failure_reason(error))
        return state

    def _execute(self, state: ResearchState) -> ResearchState:
        recipe = Recipe.model_validate(state["recipe"])
        trial_id = self._trial_id(state)
        destination = self.root / "trials" / trial_id
        used = sum(r["result"]["compute_seconds"] for r in state["experiments"]) + state.get(
            "diagnostic_seconds", 0
        )
        timeout = min(
            self.task.limits.per_trial_seconds, self.task.limits.total_compute_seconds - used
        )
        if timeout <= 0:
            state.update(next_node="finish", stop_reason="compute_budget_exhausted")
            return state
        if (destination / "result.json").exists():
            # An interrupted graph may already have a fully written trusted receipt.
            result = TrialResult.model_validate(read_json(destination / "result.json"))
            saved_recipe = Recipe.model_validate(read_json(destination / "recipe.json"))
            if recipe != saved_recipe:
                raise RuntimeError(
                    "Recovered execution recipe differs from the committed proposal."
                )
            for name, expected in result.artifact_hashes.items():
                if file_hash(destination / name) != expected:
                    raise RuntimeError(f"Recovered execution artifact mismatch: {name}.")
            self.store.event("execution_receipt_replayed", {"trial_id": trial_id})
        elif destination.exists():
            raise RuntimeError(
                "Partial training has no complete cost receipt; preserve it and reconcile before resuming."
            )
        elif not state["experiments"]:
            result = adopt_baseline(
                self.task,
                self.baseline_dir,
                destination,
                read_json(self.root / "manifest.json")["prepared"],
            )
            self.store.event(
                "baseline_adopted",
                {"source": str(self.baseline_dir), "compute_seconds": result.compute_seconds},
            )
        else:
            result = run_trial(self.task, recipe, self.root / "prepared", destination, timeout)
        self._record(state, result, recipe)
        metadata = self._metadata(state)
        if len(state["experiments"]) == 1:
            metadata.update(
                parent_trial_id=None,
                branch_id=None,
                approach="shared_baseline",
                component=None,
                changed_fields=[],
                used_lesson_ids=[],
                branch_creation=False,
            )
            if not self.branched:
                state["branches"]["main"] = {
                    "approach": "Develop the best recipe so far.",
                    "origin_trial_id": trial_id,
                    "best_trial_id": trial_id,
                    "trial_ids": [],
                }
        else:
            branch = state["branches"][metadata["branch_id"]]
            branch["trial_ids"].append(trial_id)
            parent_best = self._record_by_id(state, branch["best_trial_id"])
            # A branch owns its completed candidates even when all trail the common
            # baseline. Keeping baseline as its incumbent would erase a weaker idea
            # before the selector can develop it. Baseline remains the global best.
            founding_completion = self.branched and branch["best_trial_id"] == "trial-0000"
            if result.status == "completed" and (
                founding_completion
                or result.metrics[self.task.metric]
                > parent_best["result"]["metrics"][self.task.metric]
            ):
                branch["best_trial_id"] = trial_id
        state["trial_metadata"][trial_id] = metadata
        write_json(destination / "research.json", metadata)
        if result.status == "completed":
            state["diagnostic_trial_id"] = trial_id
            state["next_node"] = "diagnostics"
        else:
            state["next_node"] = "guard"
        return state

    def _diagnostics(self, state: ResearchState) -> ResearchState:
        trial_id = state["diagnostic_trial_id"]
        receipt_path = self._operation_dir() / "diagnostics.json"
        if receipt_path.exists():
            receipt = read_json(receipt_path)
        else:
            started = time.monotonic()
            try:
                report = diagnostic_report(self.root / "trials" / trial_id)
            except (ValueError, KeyError, FileNotFoundError) as error:
                receipt = {"trial_id": trial_id, "report": None, "error": failure_reason(error)}
            else:
                receipt = {"trial_id": trial_id, "report": report, "error": None}
            receipt["seconds"] = time.monotonic() - started
            write_json(receipt_path, receipt)
        state["diagnostic_seconds"] += receipt["seconds"]
        # The legacy standalone report also reads these events. Do not append the
        # same measured overhead twice when replaying a completed diagnostic node.
        cost_recorded = any(
            event["event"] == "diagnostic_cost" and event["payload"]["trial_id"] == trial_id
            for event in read_events(self.root / "events.jsonl")
        )
        if not cost_recorded:
            self.store.event(
                "diagnostic_cost",
                {
                    "trial_id": trial_id,
                    "seconds": receipt["seconds"],
                    "after_attempt": len(state["experiments"]),
                },
            )
        if receipt["report"] is not None:
            state["diagnostic_reports"][trial_id] = receipt["report"]
            self.store.event(
                "diagnostic_report", {"trial_id": trial_id, "report": receipt["report"]}
            )
        else:
            self.store.event(
                "diagnostics_failed", {"trial_id": trial_id, "error": receipt["error"]}
            )
        state["next_node"] = (
            "analyst" if self.focused and len(state["experiments"]) > 1 else "guard"
        )
        return state

    def _analyst(self, state: ResearchState) -> ResearchState:
        try:
            lesson = self._research_call("analyst", state)
            comparison = self._comparison(state)
            evidence = set(lesson.evidence_trial_ids)
            needed = {comparison["parent_trial_id"], comparison["candidate_trial_id"]}
            completed = {
                r["trial_id"] for r in state["experiments"] if r["result"]["status"] == "completed"
            }
            if not needed <= evidence or not evidence <= completed:
                raise BackendError(
                    "Lesson must cite its measured parent and candidate, and only completed current-run trials."
                )
            stored = {
                **lesson.model_dump(mode="json"),
                "lesson_id": f"lesson-{len(state['lessons']) + 1:04d}",
                "parent_trial_id": comparison["parent_trial_id"],
                "candidate_trial_id": comparison["candidate_trial_id"],
                "branch_id": comparison["branch_id"],
                "component": comparison["component"],
                "comparison": comparison,
                "operation": self._operation,
            }
            state["lessons"].append(stored)
            write_json(self.root / "research" / "lessons" / f"{stored['lesson_id']}.json", stored)
            self.store.event("lesson_recorded", stored)
            state["next_node"] = "guard"
        except BudgetExceeded as error:
            self._budget_boundary(state, error)
        except (BackendError, ValueError) as error:
            used = state.get("analyst_repairs", 0)
            self.store.event("lesson_rejected", {"error": failure_reason(error), "repair": used})
            if used < MAX_RECIPE_REPAIRS:
                state.update(
                    analyst_repairs=used + 1,
                    analyst_feedback={"problem": failure_reason(error)},
                    next_node="analyst",
                )
            else:
                # The already executed trial remains counted and its trusted metrics unchanged.
                state["next_node"] = "guard"
        return state

    def _persist_research(self, state: dict) -> None:
        write_json(
            self.root / "research" / "tree.json",
            {
                "design_version": DESIGN_VERSION,
                "branches": state["branches"],
                "trials": state["trial_metadata"],
            },
        )
        write_json(self.root / "research" / "lessons.json", state["lessons"])

    def graph(self):
        builder = StateGraph(ResearchState)
        names = ["guard", "selection", "proposal", "execute", "diagnostics", "analyst", "finish"]
        for name in names:
            function = getattr(self, f"_{name}")

            def node(state, fn=function, stage=name):
                state = deepcopy(state)
                if self._resume_operation:
                    pending = self._resume_operation
                    if pending["node"] != stage:
                        raise RuntimeError(
                            "Recovered operation does not match the saved next node."
                        )
                    token = pending["operation"]
                    self._resume_operation = None
                else:
                    token = self.store.begin(stage)
                self._operation = token
                before = self._operation_dir() / "before.json"
                if not before.exists():
                    write_json(before, state)
                try:
                    result = fn(state)
                except (ProviderUnavailable, BudgetExceeded):
                    # Usage survives a provider outage. Explicit resume tries a new call,
                    # with previous calls still charged and the previous receipt retained.
                    state["next_node"] = stage
                    self.store.commit(stage, token, state)
                    self._persist_research(state)
                    raise
                write_json(self._operation_dir() / "after.json", result)
                self.store.commit(stage, token, result)
                self._persist_research(result)
                return result

            builder.add_node(name, node)
        routes = {name: name for name in names} | {"done": END}
        builder.add_conditional_edges(START, lambda state: state["next_node"], routes)
        for name in names:
            builder.add_conditional_edges(name, lambda state: state["next_node"], routes)
        return builder.compile()

    def _resume(self, *, recover: bool) -> dict:
        state = read_json(self.root / "state.json")
        pending_path = self.root / "inflight.json"
        if not pending_path.exists():
            return state
        pending = read_json(pending_path)
        if state.get("completed_operation") == pending["operation"]:
            pending_path.unlink()
            return state
        if not recover:
            raise RuntimeError(
                "Interrupted V2 operation detected. No automatic rerun; inspect receipts then explicitly recover."
            )
        operation_dir = self.root / "research" / "operations" / pending["operation"]
        if (operation_dir / "after.json").exists():
            state = read_json(operation_dir / "after.json")
            self.store.commit(pending["node"], pending["operation"], state)
            self._persist_research(state)
            return state
        if pending["node"] in {"selection", "proposal", "analyst"}:
            receipt_path = operation_dir / "call.json"
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                known_failure = (
                    receipt["status"] == "failed"
                    and "usage_after" in receipt
                    and receipt.get("error_type")
                    in {
                        "BackendError",
                        "BudgetExceeded",
                        "ProviderUnavailable",
                        "ValueError",
                        "SharedBudgetExceeded",
                        "BudgetLedgerUnavailable",
                    }
                )
                if receipt["status"] != "completed" and not known_failure:
                    raise RuntimeError(
                        "Interrupted paid call has no replayable output; reconcile its receipt before recovery."
                    )
        if pending["node"] == "execute":
            trial = self.root / "trials" / f"trial-{len(state['experiments']):04d}"
            if trial.exists() and not (trial / "result.json").exists():
                raise RuntimeError(
                    "Interrupted training lacks a complete cost receipt; no free rerun is allowed."
                )
        self._resume_operation = pending
        self.store.event("research_operation_recovering", pending)
        return state

    def run(self, *, resume: bool = False, recover: bool = False) -> RunSummary:
        problems = preflight(self.task, self.backend.name)
        if problems:
            raise ValueError("\n".join(problems))
        if self.baseline_dir is None:
            raise ValueError("V2 requires an explicitly supplied shared baseline.")
        require_device(self.task)
        identity = {
            "design_version": DESIGN_VERSION,
            "variant": self.variant.name,
            "variant_settings": self.settings,
            "task_hash": digest(self.task),
            "policy_hash": digest(self.policy),
            "backend_fingerprint": digest(self.backend.metadata),
            "execution_fingerprint": digest(comparable_environment()),
            "memory_fingerprint": digest([]),
            "baseline_dir": str(self.baseline_dir),
        }
        if not resume:
            self.root.mkdir(parents=True, exist_ok=False)
        with RunLock(self.root, recover=recover):
            if resume:
                manifest = read_json(self.root / "manifest.json")
                if any(manifest.get(key) != value for key, value in identity.items()):
                    raise ValueError(
                        "V2 resume requires unchanged design, task, policy, backend, baseline, and source/environment."
                    )
                state = self._resume(recover=recover)
                if state.get("design_version") != DESIGN_VERSION:
                    raise ValueError("Cannot resume a V1 or unknown workflow as V2.")
                self.backend.restore_usage(Usage.model_validate(state["usage"]))
                prepared = prepare_task(self.task, self.root / "prepared")
            else:
                write_json(self.root / "task.json", self.task)
                write_json(self.root / "policy.json", self.policy)
                write_json(self.root / "shared_memory.json", [])
                started = time.monotonic()
                prepared = prepare_task(self.task, self.root / "prepared")
                prepared["preparation_seconds"] = time.monotonic() - started
                write_json(
                    self.root / "manifest.json",
                    {
                        **identity,
                        "run_id": self.root.name,
                        "backend": self.backend.metadata,
                        "environment": environment(),
                        "prepared": prepared,
                        "mock_warning": self.backend.name == "mock",
                    },
                )
                state = ResearchState(
                    design_version=DESIGN_VERSION,
                    next_node="execute",
                    experiments=[],
                    recipe=self.task.initial_recipe.model_dump(mode="json"),
                    plan=None,
                    stop_reason="",
                    usage=self.backend.usage.model_dump(mode="json"),
                    prior_evidence=[],
                    diagnostic_reports={},
                    diagnostic_seconds=0.0,
                    diagnostic_requests=0,
                    branches={},
                    trial_metadata={},
                    lessons=[],
                    selection=None,
                    proposal=None,
                    branch_creation_required=False,
                )
                write_json(self.root / "state.json", state)
            if state["next_node"] != "done":
                state = self.graph().invoke(
                    state, {"recursion_limit": self.task.limits.max_trials * 24 + 30}
                )
            records = [Experiment.model_validate(record) for record in state["experiments"]]
            summary = summarize_run(
                self.root.name,
                self.task,
                self.policy,
                self.backend.name,
                records,
                self.backend.usage,
                prepared,
                state["stop_reason"],
            )
            summary.backend_fingerprint = identity["backend_fingerprint"]
            summary.execution_fingerprint = identity["execution_fingerprint"]
            summary.memory_fingerprint = identity["memory_fingerprint"]
            summary.variant = self.variant.name
            summary.diagnostic_seconds = state.get("diagnostic_seconds", 0)
            summary.preparation_seconds = read_json(self.root / "manifest.json")["prepared"].get(
                "preparation_seconds", 0
            )
            summary.total_compute_seconds += summary.diagnostic_seconds
            if summary.reached_target:
                # State is authoritative: recovery can repeat an informational event.
                unique_costs = {}
                for event in read_events(self.root / "events.jsonl"):
                    if (
                        event["event"] == "diagnostic_cost"
                        and event["payload"]["after_attempt"] < summary.trials_to_target
                    ):
                        unique_costs[event["payload"]["trial_id"]] = event["payload"]["seconds"]
                summary.compute_to_target += sum(unique_costs.values())
            write_json(self.root / "summary.json", summary)
            self._persist_research(state)
            write_json(
                self.root / "research_summary.json",
                {
                    "design_version": DESIGN_VERSION,
                    "variant": self.variant.name,
                    "variant_settings": self.settings,
                    "branch_count": len(state["branches"]),
                    "lessons": len(state["lessons"]),
                    "summary_sha256": file_hash(self.root / "summary.json"),
                    "memory_initialization": "empty_per_run",
                    "test_access": "none",
                },
            )
            write_report(self.root, summary, records)
            return summary
