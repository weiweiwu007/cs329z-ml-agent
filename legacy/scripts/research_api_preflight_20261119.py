#!/usr/bin/env python3
"""Three billed schema-compatibility fixtures; never training or research results.

Requires an approved frozen study and its shared dollar ledger. A successful
execution makes exactly three typed decisions, with the protocol's transport
retry policy. Failures stop immediately; no format repairs or automatic reruns.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

from rsi_ml import agents as agents_module
from rsi_ml import research_agents as research_agents_module
from rsi_ml import research_budget as research_budget_module
from rsi_ml import schemas as schemas_module
from rsi_ml.agents import BackendError, ProviderUnavailable
from rsi_ml.cli import load_task
from rsi_ml.research_agents import ResearchBackend, validate_focus
from rsi_ml.research_budget import provider_charge
from rsi_ml.research_runner import _api_environment, _environment, _selected_jobs, load_study
from rsi_ml.schemas import Recipe, digest
from rsi_ml.storage import now, write_json
from rsi_ml.tasks.mlp import file_hash
from rsi_ml.tasks.registry import recipe_rules

LABEL = "synthetic_api_compatibility_fixture_not_research_results"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BackendError(message)


def safe_error(error: Exception) -> dict:
    return {
        "type": type(error).__name__,
        "message": str(error)
        if isinstance(error, (BackendError, ProviderUnavailable))
        else "Compatibility preflight failed; no automatic retry or training is permitted.",
    }


def run(args) -> dict:
    study_dir, output = args.study.resolve(), args.output.resolve()
    study, protocol = load_study(study_dir, approved=True)
    jobs = _selected_jobs(study_dir, tasks={"covertype"}, seeds={1}, arms={"A"})
    require(len(jobs) == 1, "Compatibility check requires exactly one Covertype seed-1 A task.")
    task = load_task(jobs[0].task_file)
    require(task.limits.max_api_calls >= 3, "Approved task must allow three compatibility calls.")
    limits = task.limits.model_copy(update={"max_api_calls": 3})
    plan = {
        "kind": LABEL,
        "model": study["agent_stage"]["model"],
        "typed_calls": ["selector", "focused_proposer", "analyst"],
        "maximum_typed_calls": 3,
        "training_calls": 0,
        "research_results": False,
        "limits": limits.model_dump(mode="json"),
        "study_sha256": file_hash(study_dir / "study.json"),
        "protocol_sha256": file_hash(study_dir / "protocol.json"),
        "task_sha256": file_hash(jobs[0].task_file),
        "source_sha256": {
            "preflight_script": file_hash(Path(__file__)),
            **{
                module.__name__: file_hash(Path(module.__file__))
                for module in (
                    agents_module,
                    research_agents_module,
                    research_budget_module,
                    schemas_module,
                )
            },
        },
    }
    if not args.execute:
        return {**plan, "status": "not_executed", "requires": "--execute"}
    require(sys.platform == "linux", "Paid compatibility checks run only on the VM.")
    require(
        not output.exists(), "Refusing to overwrite or repeat an existing compatibility receipt."
    )
    values = _api_environment(
        study, protocol, args.env_file, args.budget_ledger, run_id=str(output)
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {**plan, "status": "started", "started_at": now()})

    with _environment(values):
        backend = ResearchBackend()
        require(backend._budget is not None, "Compatibility calls require the shared dollar guard.")
        write_json(output / "backend.json", backend.metadata)
        write_json(output / "budget_before.json", backend._budget.snapshot())
        base = task.initial_recipe.model_copy(deep=True)
        alternative = Recipe.model_validate(
            {**base.model_dump(), "learning_rate": base.learning_rate / 2}
        )
        records = {
            "fixture-parent-a": {
                "trial_id": "fixture-parent-a",
                "recipe": base.model_dump(),
                "result": {
                    "status": "completed",
                    "metrics": {"accuracy": 0.60},
                    "compute_seconds": 10.0,
                },
                "source": LABEL,
            },
            "fixture-parent-b": {
                "trial_id": "fixture-parent-b",
                "recipe": alternative.model_dump(),
                "result": {
                    "status": "completed",
                    "metrics": {"accuracy": 0.55},
                    "compute_seconds": 8.0,
                },
                "source": LABEL,
            },
        }
        lesson_id = "fixture-lesson-1"
        common = {
            "fixture_notice": "All scores and costs below are invented compatibility fixtures, not measured research evidence. No model was trained.",
            "task": {
                "task_id": "synthetic-api-fixture",
                "metric": "accuracy",
                "target": 0.8,
                "initial_recipe": base.model_dump(),
                "recipe_policy": "constraints",
                "limits": limits.model_dump(),
            },
            "records": list(records.values()),
            "recipe_rules": recipe_rules(task),
            "remaining": {"trials": 1, "compute_seconds": 100.0, "api_calls": 3},
            "lessons": [
                {
                    "lesson_id": lesson_id,
                    "finding": "Synthetic fixture: reducing learning rate may be worth testing.",
                    "applicability": "Synthetic compatibility context only.",
                    "caveat": "No real model performance has been measured.",
                    "next_test": "A focused optimization change.",
                }
            ],
            "tools": {},
        }

        def call(role: str, context: dict, invoke):
            number = backend.usage.calls + 1
            history_before = len(getattr(backend._lm, "history", []))
            retries_before = backend.usage.transient_retries
            receipt_path = output / f"{number:02d}-{role}.json"
            receipt = {
                "kind": LABEL,
                "role": role,
                "status": "started",
                "context": context,
                "context_sha256": digest(context),
                "usage_before": backend.usage.model_dump(),
                "started_at": now(),
            }
            write_json(receipt_path, receipt)
            try:
                result = invoke()
                receipt["output"] = result.model_dump(mode="json")
                require(backend.usage.calls == number, "Unexpected number of typed API decisions.")
                charge = provider_charge(
                    getattr(backend._lm, "history", [])[history_before:],
                    transient_retries=backend.usage.transient_retries - retries_before,
                )
                receipt["provider_charge_usd"] = charge
                require(
                    charge is not None
                    and backend.usage.cost_usd is not None
                    and backend.usage.tokens_known,
                    "Provider usage/cost is incomplete; stop before research and inspect receipts.",
                )
                receipt["status"] = "completed"
                return result
            except Exception as error:
                receipt.update(status="failed", error=safe_error(error))
                raise
            finally:
                receipt.update(
                    response_text=backend.last_research_response_text,
                    returned_output=backend.last_research_output,
                    usage_after=backend.usage.model_dump(mode="json"),
                    budget_after=backend._budget.snapshot(),
                    finished_at=now(),
                )
                write_json(receipt_path, receipt)

        try:
            selection_context = {
                **deepcopy(common),
                "allowed_parents": [
                    {"branch_id": "fixture-branch-a", "parent_trial_id": "fixture-parent-a"},
                    {"branch_id": "fixture-branch-b", "parent_trial_id": "fixture-parent-b"},
                ],
            }
            selected = call(
                "selector", selection_context, lambda: backend.select(selection_context, limits)
            )
            parent = records[selected.parent_trial_id]
            parent_recipe = Recipe.model_validate(parent["recipe"])
            proposal_context = {
                **deepcopy(common),
                "selected_parent": parent,
                "selected_branch": selected.branch_id,
                "branch_creation_required": False,
                "recipe_feedback": {
                    "problem": "Compatibility fixture: make one focused component change; do not claim any measured gain."
                },
            }
            proposed = call(
                "proposer",
                proposal_context,
                lambda: backend.propose(proposal_context, limits, focused=True),
            )
            changed = validate_focus(parent_recipe, proposed, focused=True)
            require(
                set(proposed.used_lesson_ids) <= {lesson_id}, "Unexpected fixture lesson citation."
            )
            candidate_id = "fixture-candidate"
            parent_score = parent["result"]["metrics"]["accuracy"]
            parent_cost = parent["result"]["compute_seconds"]
            candidate_score, candidate_cost = parent_score + 0.01, parent_cost + 0.2
            comparison = {
                "parent_trial_id": selected.parent_trial_id,
                "candidate_trial_id": candidate_id,
                "recipe_diff": {
                    key: {
                        "before": parent["recipe"][key],
                        "after": proposed.plan.recipe.model_dump()[key],
                    }
                    for key in changed
                },
                "metric": "accuracy",
                "parent_score": parent_score,
                "candidate_score": candidate_score,
                "score_delta": candidate_score - parent_score,
                "parent_compute_seconds": parent_cost,
                "candidate_compute_seconds": candidate_cost,
                "compute_delta_seconds": candidate_cost - parent_cost,
                "source": LABEL,
                "evidence_scope": "Invented API fixture values only; not experimental evidence.",
            }
            analyst_context = {**deepcopy(common), "comparison": comparison}
            analyst_context["records"].append(
                {
                    "trial_id": candidate_id,
                    "recipe": proposed.plan.recipe.model_dump(mode="json"),
                    "result": {
                        "status": "completed",
                        "metrics": {"accuracy": candidate_score},
                        "compute_seconds": candidate_cost,
                    },
                    "source": LABEL,
                }
            )
            learned = call(
                "analyst", analyst_context, lambda: backend.learn(analyst_context, limits)
            )
            require(
                set(learned.evidence_trial_ids) == {selected.parent_trial_id, candidate_id},
                "Analyst failed fixture evidence grounding.",
            )
            require(
                backend.usage.calls == 3,
                "Compatibility preflight did not complete exactly three calls.",
            )
            summary = {
                **plan,
                "status": "passed",
                "research_results": False,
                "changed_fields": changed,
                "usage": backend.usage.model_dump(mode="json"),
                "budget_after": backend._budget.snapshot(),
                "finished_at": now(),
            }
        except Exception as error:
            summary = {
                **plan,
                "status": "failed",
                "error": safe_error(error),
                "usage": backend.usage.model_dump(mode="json"),
                "budget_after": backend._budget.snapshot(),
                "finished_at": now(),
            }
            write_json(output / "summary.json", summary)
            raise
        write_json(output / "summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget-ledger", type=Path, required=True)
    parser.add_argument("--output", "--out", dest="output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:  # noqa: BLE001 - sanitize failures; never print provider internals.
        print(json.dumps({"status": "failed", "kind": LABEL, "error": safe_error(error)}))
        return 1
    print(
        json.dumps(
            {
                "status": result["status"],
                "kind": LABEL,
                "model": result["model"],
                "typed_calls": result.get("usage", {}).get("calls", 0),
                "receipt_directory": str(args.output.resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
