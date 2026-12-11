"""Read-only V2 research report: branching search x focused comparative refinement.

python scripts/research_study_report_20261119.py \
  --study artifacts/research-v2-20261119/remote/studies/research-v2-20261119 \
  --out artifacts/research-v2-20261119/report

Requires explicit protocol/manifest design_version='v2-search-refinement'. V1
results cannot enter this report. No model, training, workflow, or API imports.
The frozen V1 report supplies only CPU accounting and rendering utilities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import agent_study_report_20261119 as common

plt = common.plt
DESIGN_VERSION = "v2-search-refinement"
ARMS = common.ARMS
COLORS = common.SLIDE_COLORS
TASK_ORDER = ("covertype", "cifar100", "sst2", "mrpc")
NAMES = {
    "A": "A · Best / direct",
    "B": "B · Branches / direct",
    "C": "C · Best / focused",
    "D": "D · Branches / focused",
    "random": "Random search",
}
COMPONENTS = {
    "architecture": common.GROUPS["Architecture"],
    "optimization": common.GROUPS["Optimization"],
    "regularization": common.GROUPS["Regularization"],
    "input_or_class": common.GROUPS["Input / class handling"],
}
num, mean, sd, fmt = common.num, common.mean, common.sd, common.fmt
escape, slug, table, image = common.escape, common.slug, common.table, common.image
SCOPE = (
    "This study compares fixed search and refinement workflows inside constrained ML recipe builders. "
    "It does not evaluate arbitrary repository coding or reproduce the full AIRA, AIDE, MLE-STAR or MARS systems. "
    "The agents improve candidate models; their language-model weights and workflow implementation remain fixed. "
    "Focused refinement bundles component-restricted changes with comparative lessons, so its effect is not an isolated memory effect."
)


@dataclass
class ResearchRun(common.Run):
    directory: Path | None = None
    records: list = field(default_factory=list)
    trial_metadata: dict = field(default_factory=dict)
    branches: dict = field(default_factory=dict)
    lessons: list = field(default_factory=list)
    events: list = field(default_factory=list)
    limits: dict = field(default_factory=dict)
    completion_verified: bool = False
    completion_issues: list = field(default_factory=list)

    @property
    def horizon(self):
        if not self.points:
            return 0.0
        if (
            self.completion_verified
            and self.status == "completed"
            and self.additional_budget is not None
        ):
            return self.additional_budget
        return (
            min(self.observed_seconds, self.additional_budget)
            if self.additional_budget is not None
            else self.observed_seconds
        )


def completion_issues(run, state, summary, research_summary, job, spec, summary_sha256):
    """A summary file alone is not proof of a coherent finished-run snapshot."""
    issues = []
    if not summary:
        return ["final summary missing"]
    if state.get("design_version") != DESIGN_VERSION or state.get("next_node") != "done":
        issues.append("state is not a finished V2 state")
    terminal_reasons = {
        "compute_budget_exhausted",
        "trial_budget_exhausted",
        "api_budget_exhausted",
    }
    if spec.get("stop_on_target") is True:
        terminal_reasons.add("target_reached")
    if summary.get("stop_reason") not in terminal_reasons or summary.get(
        "stop_reason"
    ) != state.get("stop_reason"):
        issues.append(
            "terminal reason is missing, inconsistent, or not a declared per-run boundary"
        )
    if (
        summary.get("task_id") != run.task
        or summary.get("seed") != run.seed
        or summary.get("metric") != run.metric
    ):
        issues.append("summary task/seed/metric identity mismatch")
    state_ids = [record["trial_id"] for record in state.get("experiments", [])]
    if (
        not state_ids
        or summary.get("trial_ids") != state_ids
        or summary.get("total_trials") != len(state_ids)
        or state_ids != [r["trial_id"] for r in run.records]
    ):
        issues.append("summary and state trial lists/counts do not match")
    measured_best = run.points[-1]["best_score"] if run.points else None
    summary_best = num(summary.get("best_score"))
    if (
        measured_best is None
        or summary_best is None
        or not math.isclose(summary_best, measured_best, rel_tol=1e-10, abs_tol=1e-12)
    ):
        issues.append("summary best score does not match recorded completed trials")
    state_diagnostics = num(state.get("diagnostic_seconds"))
    summary_diagnostics = num(summary.get("diagnostic_seconds"))
    if (
        state_diagnostics is None
        or summary_diagnostics is None
        or not math.isclose(state_diagnostics, summary_diagnostics, abs_tol=1e-6)
    ):
        issues.append("summary and state diagnostic charges do not match")
    observed_total = (
        sum(float(record["result"]["compute_seconds"]) for record in run.records)
        + run.diagnostics_seconds
    )
    supplied_total = num(summary.get("total_compute_seconds"))
    if supplied_total is None or not math.isclose(supplied_total, observed_total, abs_tol=0.05):
        issues.append("summary compute does not match recorded trial and diagnostic charges")
    if summary.get("usage") != state.get("usage"):
        issues.append("summary and state API usage do not match")
    if (
        research_summary.get("design_version") != DESIGN_VERSION
        or research_summary.get("summary_sha256") != summary_sha256
    ):
        issues.append("research completion receipt is missing or does not hash this summary")
    if research_summary.get("branch_count") != len(
        state.get("branches", {})
    ) or research_summary.get("lessons") != len(state.get("lessons", [])):
        issues.append("research completion counts do not match state branches/lessons")
    if job.get("state") not in {"completed", "done_before"} or (
        job.get("state") == "completed" and job.get("exit_code") != 0
    ):
        issues.append("successful final scheduler status is not available")
    if not job.get("phase_receipt_verified") or job.get("phase_consistency_issues"):
        issues.append("authoritative phase receipt is missing or inconsistent")
    if job.get("summary_sha256") != summary_sha256:
        issues.append("latest phase receipt does not identify this completed summary")
    return issues


def read_phase_scheduler(path, spec, inputs):
    """Merge authoritative phase receipts without dropping older jobs or execution costs."""
    expected = {
        f"{task}.seed-{seed}.{arm}"
        for task, meta in spec["tasks"].items()
        for seed in meta["seeds"]
        for arm in spec["arms"]
    }
    protocol_hash = inputs.hashes.get(str((path / "protocol.json").resolve()))
    if protocol_hash is None:
        inputs.json(path / "protocol.json")
        protocol_hash = inputs.hashes.get(str((path / "protocol.json").resolve()))
    phases = []
    for source in sorted((path / "provenance" / "phases").glob("*/execution.json")):
        receipt = inputs.json(source)
        problems = []
        if receipt.get("design_version") != DESIGN_VERSION:
            problems.append("phase design version mismatch")
        if receipt.get("protocol_sha256") != protocol_hash:
            problems.append("phase protocol hash differs from copied protocol")
        try:
            started = datetime.fromisoformat(receipt["started"])
            if started.tzinfo is None:
                raise ValueError("timezone missing")
            order = started.astimezone(UTC).isoformat()
        except (KeyError, TypeError, ValueError):
            order = None
            problems.append("phase start time missing or invalid; chronology unverified")
        statuses = receipt.get("job_status", {})
        if not isinstance(statuses, dict):
            raise TypeError(f"Invalid phase job_status mapping: {source}")
        if set(statuses) - set(receipt.get("jobs", [])):
            problems.append("phase status contains an undeclared job")
        if receipt.get("status") == "completed" and set(statuses) != set(receipt.get("jobs", [])):
            problems.append("completed phase is missing declared job statuses")
        phases.append(
            {
                "phase_id": source.parent.name,
                "source": str(source.resolve()),
                "source_sha256": inputs.hashes[str(source.resolve())],
                "order": order,
                "issues": problems,
                "receipt": receipt,
            }
        )
    # Invalid chronology sorts last and censors its affected jobs, rather than silently using an old completion.
    phases.sort(key=lambda p: (p["order"] is None, p["order"] or "", p["phase_id"]))
    histories = {}
    phase_positions = {phase["phase_id"]: index for index, phase in enumerate(phases)}
    for phase in phases:
        for job_id, raw in phase["receipt"].get("job_status", {}).items():
            issues = list(phase["issues"])
            if job_id not in expected:
                issues.append("job lies outside the frozen study scope")
            history = histories.setdefault(job_id, [])
            if history and history[-1]["phase_started"] == phase["receipt"].get("started"):
                issues.append(
                    "overlapping job phases have the same start time; latest status ambiguous"
                )
            status = raw.get("status")
            normalized = {
                **raw,
                "state": "done_before" if status == "already_done" else status,
                "phase_id": phase["phase_id"],
                "phase_source": phase["source"],
                "phase_source_sha256": phase["source_sha256"],
                "phase_started": phase["receipt"].get("started"),
                "phase_status": phase["receipt"].get("status"),
                "phase_receipt_verified": not issues,
                "phase_consistency_issues": issues,
            }
            if status == "already_done":
                normalized["exit_code"] = 0
            history.append(normalized)
    jobs = {}
    for job_id, history in histories.items():
        latest = dict(history[-1])
        completed_hashes = {
            entry.get("summary_sha256")
            for entry in history
            if entry.get("state") in {"completed", "done_before"} and entry.get("summary_sha256")
        }
        if len(completed_hashes) > 1:
            latest["phase_consistency_issues"].append(
                "successful phases identify different completed summaries for the same job"
            )
            latest["phase_receipt_verified"] = False
        execution_entries = [
            entry
            for entry in history
            if entry.get("state") in {"running", "failed", "completed"}
            or entry.get("started")
            or entry.get("pid")
        ]
        known = [num(entry.get("seconds")) for entry in execution_entries]
        latest["latest_phase_seconds"] = num(latest.get("seconds"))
        latest["recorded_wall_seconds"] = sum(value for value in known if value is not None)
        latest["wall_time_complete"] = bool(execution_entries) and all(
            value is not None and value >= 0 for value in known
        )
        latest["seconds"] = (
            latest["recorded_wall_seconds"] if latest["wall_time_complete"] else None
        )
        latest["execution_phase_count"] = len(execution_entries)
        latest["phase_history"] = history
        jobs[job_id] = latest
    mirror = inputs.json(path / "status" / "agents.json", {})
    if mirror:
        for job_id, entry in mirror.get("jobs", {}).items():
            if job_id not in expected:
                inputs.warnings.append(
                    f"{spec['study_id']}: mirror contains out-of-scope job {job_id}."
                )
                continue
            mirror_phase = Path(entry.get("phase", "")).name
            current = jobs.get(job_id)
            if current is None:
                jobs[job_id] = {
                    **entry,
                    "phase_receipt_verified": False,
                    "phase_consistency_issues": [
                        "job exists only in the compatibility mirror; phase receipt not copied"
                    ],
                    "phase_history": [],
                    "seconds": None,
                    "recorded_wall_seconds": None,
                    "wall_time_complete": False,
                }
                continue
            issues = current["phase_consistency_issues"]
            if mirror.get("design_version") != DESIGN_VERSION:
                issues.append("compatibility mirror design version mismatch")
            elif mirror_phase == current["phase_id"]:
                for key in ("state", "exit_code", "summary_sha256"):
                    if entry.get(key) != current.get(key):
                        issues.append(f"same-phase mirror disagrees on {key}")
            elif (
                mirror_phase in phase_positions
                and phase_positions[mirror_phase] < phase_positions[current["phase_id"]]
            ):
                inputs.warnings.append(
                    f"{spec['study_id']}/{job_id}: older compatibility mirror ignored; newer authoritative phase retained."
                )
            else:
                issues.append("mirror refers to an uncopied or conflicting latest phase")
            if issues:
                current["phase_receipt_verified"] = False
    for job_id, entry in jobs.items():
        if entry.get("phase_consistency_issues"):
            inputs.warnings.append(
                f"{spec['study_id']}/{job_id}: phase provenance unverified: "
                + "; ".join(entry["phase_consistency_issues"])
            )
    return {
        "source": "authoritative phase execution receipts",
        "jobs": jobs,
        "phases": phases,
        "mirror_present": bool(mirror),
    }


def read_run(study, task, seed, arm, inputs):
    directory = Path(study["path"]) / "runs" / task / f"seed-{seed}" / arm
    spec = inputs.json(directory / "task.json", {}) or inputs.json(
        Path(study["path"]) / "tasks" / "agents" / task / f"seed-{seed}.json", {}
    )
    manifest = inputs.json(directory / "manifest.json", {})
    state = inputs.json(directory / "state.json", {})
    summary = inputs.json(directory / "summary.json", {})
    research_summary = inputs.json(directory / "research_summary.json", {})
    if manifest and manifest.get("design_version") != DESIGN_VERSION:
        raise ValueError(
            f"Refusing non-V2 run: {directory}; manifest design_version={manifest.get('design_version')!r}."
        )
    if (state or summary) and not manifest:
        raise ValueError(f"Run data lacks a versioned manifest: {directory}.")
    job = study["scheduler"].get("jobs", {}).get(f"{task}.seed-{seed}.{arm}", {})
    status = job.get("state", "partial" if state else "missing")
    if status in {"completed", "done_before"}:
        status = "unverified completion"
    run = ResearchRun(
        study["id"],
        task,
        seed,
        arm,
        spec.get("metric", study["spec"]["tasks"][task].get("metric", "accuracy")),
        "V2 raw records",
        status=status,
        directory=directory,
    )
    run.limits = spec.get("limits", {})
    run.total_budget = num(run.limits.get("total_compute_seconds"))
    run.wall_seconds = num(job.get("seconds"))
    run.usage = state.get("usage", summary.get("usage", {}))
    run.stop_reason = state.get("stop_reason", summary.get("stop_reason", ""))
    run.records = state.get("experiments", [])
    if not run.records:
        run.records = [
            inputs.json(p) for p in sorted((directory / "trials").glob("trial-*/experiment.json"))
        ]
    run.events = inputs.events(directory / "events.jsonl")
    run.branches = state.get("branches", {})
    run.lessons = state.get("lessons", [])
    run.trial_metadata = state.get("trial_metadata", {})
    for record in run.records:
        trial_id = record["trial_id"]
        standalone = inputs.json(directory / "trials" / trial_id / "research.json", {})
        if trial_id not in run.trial_metadata and standalone:
            run.trial_metadata[trial_id] = standalone
    # Durable state is primary; standalone research files are a fallback for copied final exports.
    if not run.lessons:
        saved = inputs.json(directory / "research" / "lessons.json", [])
        run.lessons = saved.get("lessons", []) if isinstance(saved, dict) else saved
    prepared = manifest.get("prepared", {})
    run.identity = {
        key: summary.get(key, manifest.get(key, prepared.get(key))) for key in common.IDENTITY
    }
    run.snapshot = {
        "design_version": manifest.get("design_version"),
        "research_summary": research_summary,
        "scheduler": job,
        "manifest_settings": {
            k: v
            for k, v in manifest.items()
            if k in {"research_design", "variant_settings", "design_settings", "arm"}
        },
    }
    # A recovered node can repeat an informational event; one trial has one diagnostic charge.
    costs = list(
        {
            e["payload"]["trial_id"]: e["payload"]
            for e in run.events
            if e.get("event") == "diagnostic_cost"
        }.values()
    )
    state_diagnostics = num(state.get("diagnostic_seconds"))
    run.diagnostics_seconds = (
        state_diagnostics
        if state_diagnostics is not None
        else sum(float(c["seconds"]) for c in costs)
    )
    account_records(run, costs, inputs)
    if summary or status == "unverified completion":
        run.completion_issues = completion_issues(
            run,
            state,
            summary,
            research_summary,
            job,
            spec,
            inputs.hashes.get(str((directory / "summary.json").resolve())),
        )
        run.completion_verified = not run.completion_issues
        run.status = "completed" if run.completion_verified else "inconsistent snapshot"
        if run.completion_issues:
            inputs.warnings.append(
                f"{run.task}/{run.seed}/{arm}: no completion/carryforward claim: "
                + "; ".join(run.completion_issues)
            )
    return run


def account_records(run, costs, inputs):
    """Derive outcomes only from code-measured trial receipts, never lesson opinions."""
    records = run.records
    by_id = {record["trial_id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError(f"Duplicate trial IDs in {run.directory}")
    events = Counter(e.get("event") for e in run.events)
    calls = Counter(
        e.get("payload", {}).get("role") for e in run.events if e.get("event") == "agent_input"
    )
    run.counts = {
        "recipe_repairs": events["recipe_repair_requested"],
        "reports_delivered": len(
            {
                e["payload"].get("trial_id")
                for e in run.events
                if e.get("event") == "diagnostic_report"
            }
        ),
        "report_failures": len(
            {
                e["payload"].get("trial_id")
                for e in run.events
                if e.get("event") == "diagnostics_failed"
            }
        ),
        "invalid_citations": events["invalid_evidence_citation"],
        **{f"calls_{role}": count for role, count in calls.items()},
    }
    if records and not run.events:
        inputs.warnings.append(
            f"{run.study}/{run.task}/{run.seed}/{run.arm}: no readable events; event counts are unavailable."
        )
        run.counts = {key: None for key in run.counts}
    lesson_map = {lesson["lesson_id"]: lesson for lesson in run.lessons}
    best = None
    cumulative = 0.0
    raw_points, seen_recipes = [], set()
    processed = set()
    for index, record in enumerate(records):
        result = record["result"]
        charge = num(result.get("compute_seconds"))
        if charge is None or charge < 0:
            raise ValueError(f"Invalid charged duration: {run.directory}/{record['trial_id']}")
        cumulative += charge
        score = (
            num(result.get("metrics", {}).get(run.metric))
            if result.get("status") == "completed"
            else None
        )
        if result.get("status") == "completed" and (score is None or not 0 <= score <= 1):
            raise ValueError(
                f"Invalid completed {run.metric}: {run.directory}/{record['trial_id']}"
            )
        timestamp = cumulative + sum(
            float(c["seconds"]) for c in costs if c["after_attempt"] < index + 1
        )
        raw_points.append(
            {
                "attempt": index + 1,
                "trial_id": record["trial_id"],
                "status": result["status"],
                "score": score,
                "compute_seconds": charge,
                "cumulative_compute_seconds": timestamp,
            }
        )
        metadata = run.trial_metadata.get(record["trial_id"], {})
        parent_id, branch = metadata.get("parent_trial_id"), metadata.get("branch_id")
        parent = by_id.get(parent_id) if parent_id in processed else None
        parent_score = (
            num(parent["result"].get("metrics", {}).get(run.metric))
            if parent and parent["result"]["status"] == "completed"
            else None
        )
        recipe = record.get("recipe")
        recipe_key = json.dumps(recipe, sort_keys=True) if recipe else None
        changes = common.recipe_changes(recipe, parent.get("recipe") if parent else None)
        used = metadata.get("used_lesson_ids", [])
        known_lessons = [
            lesson_map[k]
            for k in used
            if k in lesson_map and lesson_map[k].get("candidate_trial_id") in processed
        ]
        missing_lessons = [k for k in used if k not in lesson_map]
        future_lessons = [
            k
            for k in used
            if k in lesson_map and lesson_map[k].get("candidate_trial_id") not in processed
        ]
        if missing_lessons:
            inputs.warnings.append(
                f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: unknown cited lessons {missing_lessons}."
            )
        if future_lessons:
            inputs.warnings.append(
                f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: cited lesson evidence does not precede this proposal: {future_lessons}."
            )
        component = metadata.get("component")
        scope_violations = (
            sorted(set(changes) - COMPONENTS[component]) if component in COMPONENTS else []
        )
        if index:
            if not metadata:
                inputs.warnings.append(
                    f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: research metadata missing; no parent or branch is inferred."
                )
            if parent_id and not parent:
                inputs.warnings.append(
                    f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: parent is missing or not an earlier recorded trial."
                )
            outcome = result["status"]
            if score is not None and best is not None:
                outcome = "improvement" if score > best else "regression" if score < best else "tie"
            nonleading = parent_score is not None and best is not None and parent_score < best
            creating = metadata.get("branch_creation") is True
            if (
                result["status"] == "completed"
                and run.arm in {"A", "C"}
                and parent_score is not None
                and best is not None
                and parent_score != best
            ):
                inputs.warnings.append(
                    f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: best-only design used a nonleading parent."
                )
            if (
                result["status"] == "completed"
                and run.arm in {"C", "D"}
                and (component not in COMPONENTS or scope_violations)
            ):
                inputs.warnings.append(
                    f"{run.task}/{run.seed}/{run.arm}/{record['trial_id']}: completed focused proposal has missing/invalid component or out-of-component fields: {scope_violations}."
                )
            plan = record.get("plan") or {}
            run.decisions.append(
                {
                    "study": run.study,
                    "task": run.task,
                    "seed": run.seed,
                    "arm": run.arm,
                    "decision": index,
                    "trial_id": record["trial_id"],
                    "parent_trial_id": parent_id,
                    "parent_verified": parent is not None,
                    "branch_id": branch,
                    "branch_creation": creating,
                    "component": component,
                    "status": result["status"],
                    "outcome": outcome,
                    "score": score,
                    "parent_score": parent_score,
                    "best_before": best,
                    "gain_over_parent_pp": (score - parent_score) * 100
                    if score is not None and parent_score is not None
                    else None,
                    "gain_over_best_pp": (score - best) * 100
                    if score is not None and best is not None
                    else None,
                    "parent_was_nonleading": nonleading,
                    "new_best_from_nonleading_existing_branch": bool(
                        run.arm in {"B", "D"}
                        and outcome == "improvement"
                        and nonleading
                        and not creating
                    ),
                    "compute_seconds": charge,
                    "cumulative_compute_seconds": timestamp,
                    "fields_changed_from_parent": ";".join(changes),
                    "number_changed_from_parent": len(changes),
                    "changes_from_parent": changes,
                    "component_scope_violations": scope_violations,
                    "exact_repeat": recipe_key in seen_recipes if recipe_key else False,
                    "used_lesson_ids": used,
                    "unknown_lesson_ids": missing_lessons,
                    "nonpreceding_lesson_ids": future_lessons,
                    "verified_lesson_ids": [lesson["lesson_id"] for lesson in known_lessons],
                    "cross_branch_lesson_ids": [
                        lesson["lesson_id"]
                        for lesson in known_lessons
                        if branch and lesson.get("branch_id") and branch != lesson["branch_id"]
                    ],
                    "approach": metadata.get("approach", ""),
                    "selection": metadata.get("selection", {}),
                    "hypothesis": plan.get("hypothesis", ""),
                    "predicted_effect": plan.get("predicted_effect", ""),
                    "experiment": plan.get("experiment", ""),
                    "observation": plan.get("observation", ""),
                    "error": result.get("error"),
                    "metrics": result.get("metrics", {}),
                    "recipe": recipe,
                }
            )
        if recipe_key:
            seen_recipes.add(recipe_key)
        processed.add(record["trial_id"])
        if score is not None and (best is None or score > best):
            best = score
            run.best_metrics = result.get("metrics", {})
            run.best_parameters = result.get("parameter_count")
    common.update_points(run, raw_points, cumulative + run.diagnostics_seconds)
    if records and not run.points:
        inputs.warnings.append(
            f"{run.task}/{run.seed}/{run.arm}: initial baseline has no completed score; excluded from model-performance analysis."
        )


def load_study(path, inputs):
    spec = inputs.json(path / "study.json")
    protocol = inputs.json(path / "protocol.json")
    if not spec or not protocol:
        raise ValueError(f"Copy study.json and protocol.json before reporting: {path}")
    if protocol.get("design_version") != DESIGN_VERSION:
        raise ValueError(
            f"Refusing study without protocol design_version={DESIGN_VERSION!r}: {path}"
        )
    if spec.get("design_version", DESIGN_VERSION) != DESIGN_VERSION:
        raise ValueError(f"Study and protocol design versions disagree: {path}")
    tasks = [task for task in TASK_ORDER if task in spec["tasks"]]
    tasks += [task for task in spec["tasks"] if task not in tasks]
    result = {
        "id": spec["study_id"],
        "path": str(path),
        "kind": "raw",
        "design_version": DESIGN_VERSION,
        "tasks": tasks,
        "spec": spec,
        "protocol": protocol,
        "scheduler": read_phase_scheduler(path, spec, inputs),
        "runs": [],
    }
    for task in tasks:
        for seed in spec["tasks"][task]["seeds"]:
            for arm in ARMS:
                if arm in spec.get("arms", ARMS):
                    result["runs"].append(read_run(result, task, seed, arm, inputs))
    result["expected"] = len(result["runs"])
    return result


def summarize(study):
    rows = []
    for task in study["tasks"]:
        observed = [r for r in study["runs"] if r.task == task and r.points]
        horizon = min((r.horizon for r in observed), default=0)
        for arm in ARMS:
            expected = [r for r in study["runs"] if r.task == task and r.arm == arm]
            runs = [r for r in expected if r.points]
            scores = [r.score_at(horizon) for r in runs]
            gains = [(r.score_at(horizon) - r.baseline) * 100 for r in runs]
            decisions = [d for r in runs for d in r.decisions]
            counts = Counter(d["outcome"] for d in decisions)
            charged = sum(d["compute_seconds"] for d in decisions)
            unsuccessful_charge = sum(
                d["compute_seconds"] for d in decisions if d["outcome"] != "improvement"
            )
            rows.append(
                {
                    "study": study["id"],
                    "task": task,
                    "arm": arm,
                    "expected_runs": len(expected),
                    "complete_runs": sum(r.status == "completed" for r in expected),
                    "observed_runs": len(runs),
                    "common_additional_seconds": horizon,
                    "mean_validation_score": mean(scores),
                    "score_sample_sd": sd(scores),
                    "mean_gain_pp": mean(gains),
                    "gain_sample_sd_pp": sd(gains),
                    "postbaseline_attempts": len(decisions),
                    "new_best_count": counts["improvement"],
                    "new_best_rate": counts["improvement"] / len(decisions) if decisions else None,
                    "rejected_rate": counts["rejected"] / len(decisions) if decisions else None,
                    "failed_or_timeout_rate": (counts["failed"] + counts["timeout"])
                    / len(decisions)
                    if decisions
                    else None,
                    "trial_compute_without_new_best_seconds": unsuccessful_charge,
                    "trial_compute_without_new_best_share": unsuccessful_charge / charged
                    if charged
                    else None,
                    "nonleading_existing_branch_new_bests": sum(
                        d["new_best_from_nonleading_existing_branch"] for d in decisions
                    ),
                    "branch_creation_new_bests": sum(
                        d["branch_creation"] and d["outcome"] == "improvement" for d in decisions
                    ),
                    "lesson_citing_attempts": sum(bool(d["used_lesson_ids"]) for d in decisions),
                    "cross_branch_lesson_citing_attempts": sum(
                        bool(d["cross_branch_lesson_ids"]) for d in decisions
                    ),
                    "exact_recipe_repeats": sum(d["exact_repeat"] for d in decisions),
                    "mean_fields_changed_from_parent": mean(
                        [d["number_changed_from_parent"] for d in decisions if d["parent_verified"]]
                    ),
                    "mean_api_usd": mean([num(r.usage.get("cost_usd")) for r in runs]),
                    "known_api_cost_runs": sum(
                        num(r.usage.get("cost_usd")) is not None for r in runs
                    ),
                    "mean_api_calls": mean([num(r.usage.get("calls")) for r in runs]),
                    "mean_recorded_additional_seconds": mean([r.observed_seconds for r in runs]),
                    "mean_job_wall_seconds": mean([r.wall_seconds for r in runs]),
                    "known_wall_time_runs": sum(r.wall_seconds is not None for r in runs),
                }
            )
    return rows


def factor_contrasts(study):
    rows = []
    definitions = (
        ("A", "B", "Branching search with direct refinement"),
        ("C", "D", "Branching search with focused refinement"),
        ("A", "C", "Focused refinement with best-only search"),
        ("B", "D", "Focused refinement with branching search"),
    )
    for task in study["tasks"]:
        for seed in sorted({r.seed for r in study["runs"] if r.task == task}):
            cell = {
                r.arm: r
                for r in study["runs"]
                if r.task == task and r.seed == seed and r.points and r.arm != "random"
            }
            if len(cell) < 2:
                continue
            horizon = min(r.horizon for r in cell.values())
            scores = {arm: run.score_at(horizon) for arm, run in cell.items()}
            pairs = []
            for before, after, question in definitions:
                if before in cell and after in cell:
                    pairs.append(
                        (
                            f"{after} − {before}",
                            question,
                            [before, after],
                            (scores[after] - scores[before]) * 100,
                        )
                    )
            if set(cell) == set("ABCD"):
                pairs.append(
                    (
                        "(D − C) − (B − A)",
                        "Interaction: does branching help more with focused refinement?",
                        list("ABCD"),
                        (scores["D"] - scores["C"] - scores["B"] + scores["A"]) * 100,
                    )
                )
            for label, question, arms, difference in pairs:
                members = [cell[arm] for arm in arms]
                mismatched, unavailable = [], []
                for key in common.IDENTITY:
                    values = [r.identity.get(key) for r in members]
                    if any(not v for v in values):
                        unavailable.append(key)
                    elif len(set(values)) > 1:
                        mismatched.append(key)
                if len({r.total_budget for r in members}) > 1:
                    mismatched.append("total_compute_budget")
                if len({r.limits.get("max_api_calls") for r in members}) > 1:
                    mismatched.append("max_api_calls")
                if len({r.baseline for r in members}) > 1:
                    mismatched.append("baseline_score")
                rows.append(
                    {
                        "study": study["id"],
                        "task": task,
                        "seed": seed,
                        "contrast": label,
                        "question": question,
                        "additional_seconds": horizon,
                        "difference_pp": None if mismatched else difference,
                        "identity_check": "mismatch: " + ", ".join(mismatched)
                        if mismatched
                        else "unverified fields: " + ", ".join(unavailable)
                        if unavailable
                        else "matched",
                        "all_compared_runs_completed": all(
                            r.status == "completed" for r in members
                        ),
                        "full_abcd_seed_available": set(cell) == set("ABCD"),
                    }
                )
    return rows


def lesson_rows(study, inputs):
    rows = []
    for run in study["runs"]:
        records = {r["trial_id"]: r for r in run.records}
        for lesson in run.lessons:
            parent = records.get(lesson.get("parent_trial_id"))
            candidate = records.get(lesson.get("candidate_trial_id"))
            before = num(parent["result"].get("metrics", {}).get(run.metric)) if parent else None
            after = (
                num(candidate["result"].get("metrics", {}).get(run.metric)) if candidate else None
            )
            missing = [
                trial for trial in lesson.get("evidence_trial_ids", []) if trial not in records
            ]
            if missing:
                inputs.warnings.append(
                    f"{run.task}/{run.seed}/{run.arm}/{lesson['lesson_id']}: evidence trials missing: {missing}"
                )
            citations = [d for d in run.decisions if lesson["lesson_id"] in d["used_lesson_ids"]]
            rows.append(
                {
                    "study": run.study,
                    "task": run.task,
                    "seed": run.seed,
                    "arm": run.arm,
                    **lesson,
                    "parent_score_from_receipt": before,
                    "candidate_score_from_receipt": after,
                    "measured_parent_delta_pp": (after - before) * 100
                    if before is not None and after is not None
                    else None,
                    "missing_evidence_trial_ids": missing,
                    "later_citing_trial_ids": [d["trial_id"] for d in citations],
                    "cross_branch_citing_trial_ids": [
                        d["trial_id"]
                        for d in citations
                        if lesson["lesson_id"] in d["cross_branch_lesson_ids"]
                    ],
                }
            )
    return rows


def axes_for(tasks, height=3.55):
    columns = min(2, len(tasks))
    rows = math.ceil(len(tasks) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(7 * columns, height * rows + 0.7), squeeze=False
    )
    flat = list(axes.flat)
    for axis in flat[len(tasks) :]:
        axis.set_visible(False)
    return figure, flat[: len(tasks)]


def performance(study, out, relative=False):
    figure, axes = axes_for(study["tasks"], 3.8)
    mean_rows = []
    for task, axis in zip(study["tasks"], axes):
        runs = [r for r in study["runs"] if r.task == task and r.points]
        expected = [r for r in study["runs"] if r.task == task]
        for arm in ARMS:
            group = [r for r in runs if r.arm == arm]
            if not group:
                continue
            for run in group:
                observed_end = min(run.observed_seconds, run.horizon)
                points = [p for p in run.points if p["additional_compute_seconds"] <= observed_end]
                xs = [p["additional_compute_seconds"] / 60 for p in points] + [observed_end / 60]
                ys = [
                    (p["best_score"] - (run.baseline if relative else 0)) * 100 for p in points
                ] + [(run.score_at(observed_end) - (run.baseline if relative else 0)) * 100]
                axis.step(xs, ys, where="post", color=COLORS[arm], alpha=0.21, linewidth=0.8)
                if observed_end < run.horizon:
                    axis.plot(
                        [observed_end / 60, run.horizon / 60],
                        [ys[-1], ys[-1]],
                        color=COLORS[arm],
                        linestyle=":",
                        alpha=0.4,
                        linewidth=0.8,
                    )
                axis.scatter(
                    xs[-1],
                    ys[-1],
                    color=COLORS[arm],
                    marker="o" if run.status == "completed" else "x",
                    s=14,
                    alpha=0.55,
                )
            end = min(r.horizon for r in group)
            measured_end = min(end, *(r.observed_seconds for r in group))
            grid = sorted(
                {
                    0.0,
                    end,
                    measured_end,
                    *(
                        p["additional_compute_seconds"]
                        for r in group
                        for p in r.points
                        if p["additional_compute_seconds"] <= end
                    ),
                }
            )
            values = [
                [(r.score_at(x) - (r.baseline if relative else 0)) * 100 for r in group]
                for x in grid
            ]
            means = [mean(values_at_x) for values_at_x in values]
            measured_indices = [index for index, x in enumerate(grid) if x <= measured_end]
            axis.step(
                [grid[index] / 60 for index in measured_indices],
                [means[index] for index in measured_indices],
                where="post",
                color=COLORS[arm],
                linewidth=2.2,
                linestyle="-." if arm == "random" else "--" if arm in {"C", "D"} else "-",
                label=f"{arm if arm != 'random' else 'Random'} · n={len(group)}",
            )
            if measured_end < end:
                retained_indices = [index for index, x in enumerate(grid) if x >= measured_end]
                axis.step(
                    [grid[index] / 60 for index in retained_indices],
                    [means[index] for index in retained_indices],
                    where="post",
                    color=COLORS[arm],
                    linewidth=1.8,
                    linestyle=":",
                    alpha=0.75,
                )
            mean_rows.extend(
                {
                    "study": study["id"],
                    "task": task,
                    "arm": arm,
                    "additional_seconds": x,
                    "observed_seeds": len(group),
                    "mean": mean(v),
                    "sample_sd": sd(v),
                    "unit": "gain_pp" if relative else "validation_percent",
                }
                for x, v in zip(grid, values)
            )
        if runs:
            by_seed = {r.seed: r.baseline for r in runs}
            for baseline in by_seed.values():
                axis.axhline(
                    0 if relative else baseline * 100,
                    color="#A5B0BC",
                    linewidth=0.6,
                    linestyle="--",
                    alpha=0.35,
                )
            axis.axhline(
                0 if relative else mean(list(by_seed.values())) * 100,
                color="#57677A",
                linewidth=1,
                linestyle="--",
            )
            axis.legend(loc="best", ncol=3, fontsize=8, frameon=False)
            axis.set_xlim(left=0)
        else:
            axis.text(
                0.5,
                0.5,
                "No scored V2 runs in this snapshot",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="#72849A",
            )
            axis.set_xticks([])
            axis.set_yticks([])
        metric = next((r.metric for r in expected), "accuracy")
        axis.set_title(
            f"{common.TITLES.get(task, task)} · {sum(r.status == 'completed' for r in expected)}/{len(expected)} complete",
            pad=12,
        )
        axis.set_xlabel("Additional charged compute (minutes)")
        axis.set_ylabel(
            "Gain from baseline (percentage points)"
            if relative
            else f"Best validation {'positive-class F1' if metric == 'f1' else metric.replace('_', ' ')} (%)"
        )
        axis.grid(alpha=0.8)
    single_task = len(study["tasks"]) == 1
    single_seed = all(
        len({r.seed for r in study["runs"] if r.task == task}) == 1 for task in study["tasks"]
    )
    if single_seed:
        caption = (
            "One seed per design; no between-seed uncertainty estimate. Gray: starting baseline.\n"
            "Circles: actual finished-search cost; crosses: partial searches. Dotted tails retain the achieved score.\n"
            "Dotted tails do not represent extra training or consumed compute.\n"
            "Scores use final-epoch validation; shared baseline cost is excluded from the x-axis."
        )
    else:
        caption = (
            "Bold: available-seed mean. Thin: individual seeds. Gray: starting baseline.\n"
            "Circles: actual finished-search cost; crosses: partial searches.\n"
            "Dotted segments include retained scores after a finished search stopped; they are not extra work.\n"
            "Validation only. Paired-seed plots show endpoint variation."
        )
    figure.tight_layout(rect=(0, 0.16 if single_task else 0.09, 1, 1), h_pad=2.8, w_pad=2.8)
    figure.text(
        0.025,
        0.018,
        caption,
        fontsize=8 if single_task else 10,
        color="#596D84",
    )
    return common.save_figure(
        figure, out, f"{slug(study['id'])}-{'gain' if relative else 'performance'}"
    ), mean_rows


def individual_candidate_rows(study):
    """Every completed candidate; repeated copies of the shared baseline appear once."""
    rows, baselines = [], {}
    for run in study["runs"]:
        for index, record in enumerate(run.records):
            result = record["result"]
            score = num(result.get("metrics", {}).get(run.metric))
            seconds = num(result.get("compute_seconds"))
            if result.get("status") != "completed" or score is None or seconds is None:
                continue
            row = {
                "study": run.study,
                "task": run.task,
                "seed": run.seed,
                "arm": run.arm if index else "baseline",
                "trial_id": record["trial_id"],
                "metric": run.metric,
                "validation_score": score,
                "individual_compute_seconds": seconds,
                "parameter_count": result.get("parameter_count"),
                "recipe": record.get("recipe"),
                "source_arms": [run.arm],
                "run_status": run.status,
            }
            if index == 0:
                # A disagreement is shown separately, never hidden by baseline deduplication.
                key = (
                    run.task,
                    run.seed,
                    json.dumps(
                        {"identity": run.identity, "recipe": row["recipe"], "result": result},
                        sort_keys=True,
                    ),
                )
                if key in baselines:
                    baselines[key]["source_arms"].append(run.arm)
                    continue
                baselines[key] = row
            rows.append(row)
    return rows


def individual_candidate_plot(study, out):
    rows = individual_candidate_rows(study)
    figure, axes = axes_for(study["tasks"], 3.8)
    markers = {"A": "o", "B": "s", "C": "^", "D": "P", "random": "x"}
    for task, axis in zip(study["tasks"], axes):
        task_rows = [row for row in rows if row["task"] == task]
        for arm in ARMS:
            candidates = [row for row in task_rows if row["arm"] == arm]
            if candidates:
                axis.scatter(
                    [row["individual_compute_seconds"] for row in candidates],
                    [row["validation_score"] * 100 for row in candidates],
                    color=COLORS[arm],
                    marker=markers[arm],
                    s=44,
                    alpha=0.8,
                    linewidths=0.7,
                    label=f"{arm if arm != 'random' else 'Random'} · {len(candidates)} candidates",
                )
        baseline = [row for row in task_rows if row["arm"] == "baseline"]
        if baseline:
            axis.scatter(
                [row["individual_compute_seconds"] for row in baseline],
                [row["validation_score"] * 100 for row in baseline],
                color="#57677A",
                marker="D",
                s=50,
                label="Starting baseline",
                zorder=5,
            )
        if task_rows:
            axis.legend(loc="best", ncol=2, fontsize=7.5, frameon=False)
        else:
            axis.text(
                0.5,
                0.5,
                "No completed candidates",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        metric = next((row["metric"] for row in task_rows), "accuracy")
        task_runs = [run for run in study["runs"] if run.task == task]
        completed = sum(run.status == "completed" for run in task_runs)
        axis.set(
            title=f"{common.TITLES.get(task, task)}\nIndividual models · {completed}/{len(task_runs)} searches complete",
            xlabel="Candidate execution time (seconds)",
            ylabel=f"Final validation {'positive-class F1' if metric == 'f1' else metric.replace('_', ' ')} (%)",
            xlim=(0, None),
        )
        axis.grid(alpha=0.8)
    figure.tight_layout(rect=(0, 0.12 if len(study["tasks"]) == 1 else 0.07, 1, 1))
    figure.text(
        0.025,
        0.018,
        "Every completed candidate is shown; no fitting or smoothing. Shared baseline shown once per seed.\n"
        "Time is result.compute_seconds for this candidate; separate diagnostics, API and prior trials excluded.\n"
        "This shows model execution efficiency, not the total agent search effort needed to discover a model.",
        fontsize=8 if len(study["tasks"]) == 1 else 10,
        color="#596D84",
    )
    return common.save_figure(figure, out, f"{slug(study['id'])}-individual-candidates"), rows


def endpoints(study, out):
    figure, axes = axes_for(study["tasks"], 3.2)
    rows = []
    for task, axis in zip(study["tasks"], axes):
        runs = [r for r in study["runs"] if r.task == task and r.points]
        horizon = min((r.horizon for r in runs), default=0)
        seeds = sorted({r.seed for r in runs})
        for index, seed in enumerate(seeds):
            cell = {r.arm: r for r in runs if r.seed == seed}
            xs, ys = [], []
            for x, arm in enumerate(ARMS):
                if arm not in cell:
                    continue
                score = cell[arm].score_at(horizon)
                xs.append(x)
                ys.append(score * 100)
                axis.scatter(
                    x,
                    score * 100,
                    marker=("o", "s", "^")[index % 3],
                    color=COLORS[arm],
                    s=45,
                    zorder=3,
                    edgecolor="white",
                    linewidth=0.5,
                )
                rows.append(
                    {
                        "study": study["id"],
                        "task": task,
                        "seed": seed,
                        "arm": arm,
                        "additional_seconds": horizon,
                        "validation_score": score,
                        "status": cell[arm].status,
                    }
                )
            axis.plot(xs, ys, color="#A9B5C3", alpha=0.6, linewidth=0.8)
        for x, arm in enumerate(ARMS):
            values = [r.score_at(horizon) * 100 for r in runs if r.arm == arm]
            if values:
                axis.plot([x - 0.17, x + 0.17], [mean(values)] * 2, color=COLORS[arm], linewidth=3)
        axis.set_xticks(range(5), ["A", "B", "C", "D", "Random"])
        axis.set_ylabel("Best validation score (%)")
        axis.set_title(
            f"{common.TITLES.get(task, task)} · {horizon / 60:.2f} additional min"
            if runs
            else f"{common.TITLES.get(task, task)} · no scored runs"
        )
        if not runs:
            axis.set_yticks([])
        axis.grid(axis="y")
        if seeds:
            axis.legend(
                handles=[
                    common.Line2D(
                        [],
                        [],
                        marker=("o", "s", "^")[i % 3],
                        color="#79899B",
                        linestyle="none",
                        label=f"Seed {seed}",
                    )
                    for i, seed in enumerate(seeds)
                ],
                frameon=False,
                fontsize=8,
            )
    figure.tight_layout(rect=(0, 0.12, 1, 1), h_pad=2.8, w_pad=2.8)
    figure.text(
        0.025,
        0.018,
        "Symbols: individual seeds. Lines pair the same seed; short colored bars show means.\n"
        "Compared at the same budget allowance; completed searches may consume less.\n"
        "These are descriptive differences, not confidence intervals.",
        fontsize=8.5 if len(study["tasks"]) == 1 else 10,
        color="#596D84",
    )
    return common.save_figure(figure, out, f"{slug(study['id'])}-paired-seeds"), rows


def branch_tree(run, out):
    """Draw only recorded parent links. Node position never invents a lineage."""
    branch_ids = list(
        dict.fromkeys(m.get("branch_id") for m in run.trial_metadata.values() if m.get("branch_id"))
    )
    lanes = {branch: index + 1 for index, branch in enumerate(branch_ids)}
    positions, rows = {}, []
    for index, record in enumerate(run.records):
        metadata = run.trial_metadata.get(record["trial_id"], {})
        lane = 0 if index == 0 else lanes.get(metadata.get("branch_id"), -1)
        positions[record["trial_id"]] = (index, lane)
    figure, axis = plt.subplots(
        figsize=(max(10, min(18, len(run.records) * 0.8)), max(3.6, len(lanes) * 1.1 + 1.8))
    )
    decisions = {d["trial_id"]: d for d in run.decisions}
    for index, record in enumerate(run.records):
        trial_id = record["trial_id"]
        x, y = positions[trial_id]
        metadata = run.trial_metadata.get(trial_id, {})
        parent = metadata.get("parent_trial_id")
        decision = decisions.get(trial_id, {})
        score = (
            num(record["result"].get("metrics", {}).get(run.metric))
            if record["result"]["status"] == "completed"
            else None
        )
        color = (
            "#7D91A8"
            if index == 0
            else common.OUTCOMES.get(decision.get("outcome"), ("", "#7D91A8"))[1]
        )
        if parent in positions:
            axis.annotate(
                "",
                xy=(x, y),
                xytext=positions[parent],
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#8193A8",
                    "lw": 1,
                    "connectionstyle": "arc3,rad=0.12",
                    "shrinkA": 15,
                    "shrinkB": 15,
                },
                zorder=1,
            )
        elif parent:
            axis.text(x, y - 0.23, "parent missing", ha="center", fontsize=7, color="#AC464E")
        axis.scatter(x, y, color=color, s=330, zorder=3, edgecolor="white", linewidth=1)
        axis.text(
            x, y, str(index), color="white", ha="center", va="center", fontsize=8, fontweight="bold"
        )
        axis.text(
            x,
            y + 0.28,
            f"{score * 100:.2f}%" if score is not None else record["result"]["status"],
            ha="center",
            va="bottom",
            fontsize=8,
        )
        rows.append(
            {
                "study": run.study,
                "task": run.task,
                "seed": run.seed,
                "arm": run.arm,
                "trial_id": trial_id,
                "parent_trial_id": parent,
                "parent_available": parent in positions if parent else None,
                "branch_id": metadata.get("branch_id"),
                "score": score,
                "status": record["result"]["status"],
                "component": metadata.get("component"),
                "selection": metadata.get("selection", {}),
                "approach": metadata.get("approach", ""),
            }
        )
    axis.set_yticks([0, *lanes.values()], ["Shared baseline", *lanes.keys()])
    axis.set_xticks(range(len(run.records)), [str(i) for i in range(len(run.records))])
    axis.set(
        xlabel="Recorded trial index",
        xlim=(-0.6, max(0.6, len(run.records) - 0.4)),
        ylim=(-0.7, max(lanes.values(), default=1) + 0.8),
        title=f"{common.TITLES.get(run.task, run.task)} · {run.arm} · seed {run.seed} · actual recipe parent links",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout(rect=(0, 0.14, 1, 1))
    figure.text(
        0.02,
        0.025,
        "Arrows follow recorded parent_trial_id, not training-weight inheritance. Every candidate trains from the prescribed initial model.\nGreen: new global best; tan: below prior best; red/purple/gray: unsuccessful or baseline. Numbers are trial indices and measured validation scores.",
        fontsize=9,
        color="#596D84",
    )
    return common.save_figure(
        figure, out, f"{slug(run.study)}-tree-{run.task}-{run.arm}-seed-{run.seed}"
    ), rows


def behavior_plot(study, out):
    figure, axes = axes_for(study["tasks"], 2.8)
    for task, axis in zip(study["tasks"], axes):
        for y, arm in enumerate(ARMS):
            decisions = [
                d for r in study["runs"] if r.task == task and r.arm == arm for d in r.decisions
            ]
            counts, offset = Counter(d["outcome"] for d in decisions), 0
            for outcome, (_label, color) in common.OUTCOMES.items():
                width = 100 * counts[outcome] / len(decisions) if decisions else 0
                axis.barh(
                    y, width, left=offset, color=color, height=0.6, edgecolor="white", linewidth=0.5
                )
                offset += width
            axis.text(103, y, f"n={len(decisions)}", fontsize=8, va="center")
        axis.set(
            yticks=range(5),
            yticklabels=["A", "B", "C", "D", "Random"],
            xlim=(0, 120),
            xlabel="Recorded post-baseline attempts (%)",
            title=common.TITLES.get(task, task),
        )
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.invert_yaxis()
        axis.grid(axis="x")
    figure.legend(
        handles=[
            common.Line2D([], [], marker="s", linestyle="none", color=color, label=label)
            for label, color in common.OUTCOMES.values()
        ],
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.5, w_pad=2.5)
    return common.save_figure(figure, out, f"{slug(study['id'])}-behavior")


def cost_plot(study, out):
    """Same recorded resource accounting as V1, with the V2 design colors."""
    figure, axes = plt.subplots(
        len(study["tasks"]), 3, figsize=(13, 2.9 * len(study["tasks"])), squeeze=False
    )
    measures = (
        ("Additional charged compute (min)", lambda run: run.observed_seconds, 60),
        ("API cost (USD)", lambda run: num(run.usage.get("cost_usd")), 1),
        ("Whole job wall time (min)", lambda run: run.wall_seconds, 60),
    )
    for row, task in enumerate(study["tasks"]):
        for col, (label, getter, divisor) in enumerate(measures):
            axis = axes[row, col]
            for index, arm in enumerate(ARMS):
                values = [
                    getter(run) / divisor
                    for run in study["runs"]
                    if run.task == task
                    and run.arm == arm
                    and run.points
                    and getter(run) is not None
                ]
                if values:
                    axis.bar(index, mean(values), width=0.6, color=COLORS[arm], alpha=0.8)
                    axis.scatter(
                        [index + (i - (len(values) - 1) / 2) * 0.08 for i in range(len(values))],
                        values,
                        color="#203145",
                        s=13,
                        zorder=3,
                    )
                else:
                    axis.text(index, 0, "n/a", ha="center", va="bottom", fontsize=8)
            axis.set_xticks(range(5), ["A", "B", "C", "D", "Random"])
            axis.set_title(f"{common.TITLES.get(task, task)} · {label}", fontsize=10)
            axis.grid(axis="y")
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(common.MaxNLocator(nbins=4))
    figure.tight_layout(rect=(0, 0.035, 1, 1), h_pad=2.4)
    figure.text(
        0.02,
        0.006,
        "Bars: mean of recorded values; dots: seeds. Actual charges, not budget allowance. Compute excludes shared baseline here. Wall time and API costs are separate.",
        fontsize=8,
        color="#58697B",
    )
    return common.save_figure(figure, out, f"{slug(study['id'])}-costs")


def lesson_cases(study, lessons):
    """First observed cross-branch and within-branch citation per task, not best outcomes."""
    cases = []
    for task in study["tasks"]:
        decisions = [
            d
            for r in sorted(study["runs"], key=lambda r: (r.seed, r.arm))
            if r.task == task
            for d in r.decisions
            if d["verified_lesson_ids"]
        ]
        for cross in (True, False):
            chosen = next(
                (d for d in decisions if bool(d["cross_branch_lesson_ids"]) == cross), None
            )
            if chosen:
                ids = chosen["cross_branch_lesson_ids"] if cross else chosen["verified_lesson_ids"]
                evidence = [
                    l
                    for l in lessons
                    if l["task"] == task
                    and l["seed"] == chosen["seed"]
                    and l["arm"] == chosen["arm"]
                    and l["lesson_id"] in ids
                ]
                cases.append(
                    {
                        "selection_rule": "First observed cross-branch lesson citation"
                        if cross
                        else "First observed within-branch lesson citation",
                        "decision": chosen,
                        "lessons": evidence,
                    }
                )
    return cases


def study_html(study, summaries, contrasts, lessons, cases, pictures, mrpc):
    runs = study["runs"]
    complete = sum(r.status == "completed" for r in runs)
    text = [
        f'<section id="{slug(study["id"])}"><div class="eyebrow">V2 · Search policy × refinement workflow</div><h2>{escape(study["id"])}</h2><p class="subtle">{complete}/{study["expected"]} runs completed · {sum(bool(r.points) for r in runs)} scored baselines · {escape(DESIGN_VERSION)}</p>'
    ]
    if complete != study["expected"]:
        text.append(
            '<p class="notice">Incomplete snapshot. Missing runs contribute no result; partial runs stop at recorded compute. Available-seed means do not establish a completed design ranking.</p>'
        )
    if all(len({r.seed for r in runs if r.task == task}) == 1 for task in study["tasks"]):
        text.append(
            '<p class="notice">Single-seed pilot. These are measured outcomes of these searches, not an estimate of a reliable ranking across seeds. The focused-refinement comparison changes both component constraints and lesson memory; it does not isolate a causal memory effect.</p>'
        )
    if pictures:
        text.append(
            image(
                pictures["performance"],
                "Candidate scores are final-epoch validation measurements. Circles mark actual completed-search cost; crosses mark partial searches. Dotted extensions retain the achieved best through the remaining budget without implying additional work. The shared baseline remains charged in the protocol, but its charge is subtracted from the horizontal axis. A flat or separated curve is a result to explain, not a guaranteed design effect.",
            )
        )
        text.append(
            image(
                pictures["paired"],
                "Each seed remains visible at common available compute. Error bars are not inferred from a single seed, and different tasks or protocols are never pooled.",
            )
        )
    else:
        text.append(
            "<p>No measured V2 trajectory is available yet. No result figure or numerical performance summary has been invented.</p>"
        )
    text.append("<h3>Performance at common compute</h3>")
    text.append(
        table(
            [
                "Task",
                "Design",
                "Complete / expected",
                "Observed seeds",
                "Additional min",
                "Validation % · mean ± SD",
                "Gain · pp",
                "New best / attempts",
            ],
            [
                [
                    r["task"],
                    r["arm"],
                    f"{r['complete_runs']}/{r['expected_runs']}",
                    r["observed_runs"],
                    fmt(r["common_additional_seconds"], 1 / 60),
                    f"{fmt(r['mean_validation_score'], 100)} ± {fmt(r['score_sample_sd'], 100)}",
                    fmt(r["mean_gain_pp"]),
                    f"{r['new_best_count']}/{r['postbaseline_attempts']}",
                ]
                for r in summaries
            ],
        )
    )
    text.append(
        '<p class="subtle">The table uses the shortest available horizon across arms and seeds within a task. A finished run retains its achieved score to its budget; an unfinished run is censored at recorded work. SD is sample standard deviation, not a confidence interval. A dash means unavailable.</p>'
    )
    model_rows = []
    for run in runs:
        if not run.points:
            continue
        horizon = min(r.horizon for r in runs if r.task == run.task and r.points)
        point = next(
            p
            for p in run.points
            if p["additional_compute_seconds"] <= horizon
            and p.get("score") == run.score_at(horizon)
        )
        record = next(r for r in run.records if r["trial_id"] == point["trial_id"])
        model_rows.append(
            [
                run.task,
                run.arm,
                run.seed,
                record["trial_id"],
                record["result"].get("parameter_count"),
                record["recipe"].get("epochs"),
                fmt(record["result"]["compute_seconds"]),
                fmt(run.total_seconds),
                fmt(run.wall_seconds),
                fmt(num(run.usage.get("cost_usd")), digits=4),
            ]
        )
    text.append("<h3>The selected models and actual resources</h3>")
    text.append(
        table(
            [
                "Task",
                "Design",
                "Seed",
                "Selected trial",
                "Parameters",
                "Epochs",
                "This model · s",
                "Actual search charge · s",
                "Search wall time · s",
                "API USD",
            ],
            model_rows,
        )
    )
    text.append(
        '<p class="subtle">Models are selected at the common compute shown above. Parameter counts may differ. Actual search charge includes the shared baseline and diagnostics; it can stop below the budget. A lower compute charge does not imply less elapsed wall time or API cost.</p>'
    )
    if pictures:
        text.append(
            "<details><summary>Baseline-relative improvement</summary>"
            + image(
                pictures["gain"],
                "Gain in percentage points from the identical seed-specific starting baseline. Best-so-far curves cannot decline, although individual proposals often do.",
            )
            + "</details>"
        )
        text.append(
            "<h3>Model quality versus one candidate's execution time</h3>"
            + image(
                pictures["individual_candidates"],
                "Every completed candidate is included, including lower-scoring trials from unfinished searches. Shared baseline copies are deduplicated. The horizontal axis is this candidate's result.compute_seconds, excluding separate diagnostics, API time and all earlier experiments. This measures model execution efficiency; the primary cumulative plot measures search efficiency. No smoothing or fitted trend is used.",
            )
        )
    text.append(
        "<h3>The two design effects and their interaction</h3><p>B−A and D−C measure branching search; C−A and D−B measure the focused-refinement bundle. The interaction asks whether branching helps more with focused refinement. Parent selection and lesson use are behavioral evidence; they do not by themselves establish a causal mechanism.</p>"
    )
    text.append(
        table(
            [
                "Task",
                "Seed",
                "Contrast",
                "Difference · pp",
                "Additional min",
                "Compared runs complete",
                "Identity check",
            ],
            [
                [
                    r["task"],
                    r["seed"],
                    r["contrast"],
                    fmt(r["difference_pp"]),
                    fmt(r["additional_seconds"], 1 / 60),
                    r["all_compared_runs_completed"],
                    r["identity_check"],
                ]
                for r in contrasts
            ],
        )
    )
    text.append("<h3>Where did the experiment budget go?</h3>")
    if pictures:
        text.append(
            image(
                pictures["behavior"],
                "Outcomes compare every counted candidate with the preceding global best. A strict numerical improvement is not a significance claim. Rejected, failed and timed-out attempts remain in the denominator. A candidate without a new best can still produce useful evidence.",
            )
        )
    text.append(
        table(
            [
                "Task",
                "Design",
                "Compute without a new best %",
                "Rejected %",
                "Failed / timeout %",
                "New best from nonleading existing branch",
                "Lesson-citing attempts",
                "Cross-branch citations",
                "Repeated recipes",
            ],
            [
                [
                    r["task"],
                    r["arm"],
                    fmt(r["trial_compute_without_new_best_share"], 100),
                    fmt(r["rejected_rate"], 100),
                    fmt(r["failed_or_timeout_rate"], 100),
                    r["nonleading_existing_branch_new_bests"],
                    r["lesson_citing_attempts"],
                    r["cross_branch_lesson_citing_attempts"],
                    r["exact_recipe_repeats"],
                ]
                for r in summaries
            ],
        )
    )
    text.append(
        '<p class="subtle">Nonleading means the recorded parent scored below the current global best before the experiment. Newly created branches are counted separately from developing an existing nonleading branch. Lesson citation is observed use, not proof that the lesson caused the outcome.</p>'
    )
    branch_decisions = [d for run in runs if run.arm in {"B", "D"} for d in run.decisions]
    if branch_decisions and not any(
        d["parent_was_nonleading"] and not d["branch_creation"] for d in branch_decisions
    ):
        text.append(
            '<p class="notice">In this snapshot, no refinement returned to an existing weaker lineage. Creating two branches alone does not demonstrate a benefit from revisiting weaker ideas.</p>'
        )
    if any(run.lessons for run in runs) and not any(
        d["cross_branch_lesson_ids"] for run in runs for d in run.decisions
    ):
        text.append(
            '<p class="notice">No proposal cited a lesson from another branch. These results do not demonstrate cross-branch lesson transfer.</p>'
        )
    text.append(
        "<h3>Actual search trees</h3><p>For each task and branching design, the representative trace is the lowest-numbered seed with recorded candidates. This selection does not depend on its score. All parent links are exported in <code>tree_edges.csv</code>.</p>"
    )
    for tree in pictures.get("trees", []) if pictures else []:
        text.append(
            "<details><summary>"
            + escape(tree["title"])
            + "</summary>"
            + image(
                tree["path"],
                "Arrows show recorded recipe lineage. Models are initialized by the fixed task protocol, not by inheriting the parent's trained weights.",
            )
            + "</details>"
        )
    text.append(
        "<h3>What was learned, and where was it used?</h3><p>Cases use the first observed within-branch and cross-branch lesson citation per task. The lesson text is an agent interpretation. Parent/candidate numbers and subsequent outcomes come from execution receipts.</p>"
    )
    if not cases:
        text.append(
            '<p class="subtle">No completed, recorded lesson-use case in this snapshot.</p>'
        )
    for case in cases:
        d = case["decision"]
        text.append(
            f'<article class="case"><div class="eyebrow">{escape(case["selection_rule"])}</div><h4>{escape(d["task"])} · {d["arm"]} · seed {d["seed"]} · {escape(d["trial_id"])}</h4><p><strong>{escape(d["outcome"])} · {fmt(d["score"], 100)}% · {fmt(d["gain_over_parent_pp"])} pp vs parent · {fmt(d["gain_over_best_pp"])} pp vs prior best</strong></p>'
        )
        for lesson in case["lessons"]:
            text.append(
                f'<p><span class="label">{escape(lesson["lesson_id"])} · evidence {escape(lesson.get("parent_trial_id"))} → {escape(lesson.get("candidate_trial_id"))}</span>{escape(lesson.get("finding", ""))}</p><p class="subtle">Measured parent/candidate scores: {fmt(lesson["parent_score_from_receipt"], 100)}% → {fmt(lesson["candidate_score_from_receipt"], 100)}%. Caveat: {escape(lesson.get("caveat", ""))}</p>'
            )
        text.append(
            f'<p><span class="label">Later proposal</span>{escape(d["experiment"])}</p><p><span class="label">Changed fields</span>{escape(d["fields_changed_from_parent"] or "None recorded")}</p></article>'
        )
    text.append("<h3>Resources: execution, API and wall time</h3>")
    text.append(
        "<p>The recorded calls count is typed role decisions, not all HTTP attempts. Provider attempts equal calls plus transient retries. Token usage and cost remain unknown after an unreceipted retry.</p>"
    )
    if pictures:
        text.append(
            image(
                pictures["costs"],
                "Charged compute is the harness accounting boundary, including diagnostic overhead, not GPU utilization or provider billing. API cost and whole-job wall time are separate measured resources. Missing costs are not treated as zero.",
            )
        )
    text.append(
        table(
            [
                "Task",
                "Design",
                "Typed role decisions · mean",
                "API USD · mean",
                "Runs with known API price",
                "Recorded additional compute · min",
                "Job wall time · min",
            ],
            [
                [
                    r["task"],
                    r["arm"],
                    fmt(r["mean_api_calls"]),
                    fmt(r["mean_api_usd"], digits=3),
                    r["known_api_cost_runs"],
                    fmt(r["mean_recorded_additional_seconds"], 1 / 60),
                    fmt(r["mean_job_wall_seconds"], 1 / 60),
                ]
                for r in summaries
            ],
        )
    )
    if mrpc:
        text.append(
            "<h3>MRPC class-level check</h3><p>The selected model at common compute is evaluated offline from saved final validation logits. A high positive-class F1 can coexist with poor non-paraphrase recognition. This analysis is not additional agent feedback.</p>"
        )
        text.append(
            table(
                [
                    "Design",
                    "Seed",
                    "Selected trial",
                    "F1 %",
                    "Accuracy %",
                    "Macro-F1 %",
                    "Non-paraphrase recall %",
                    "Always-paraphrase F1 %",
                    "Status",
                ],
                [
                    [
                        r["arm"],
                        r["seed"],
                        r["trial_id"],
                        fmt(r.get("positive_f1"), 100),
                        fmt(r.get("accuracy"), 100),
                        fmt(r.get("macro_f1"), 100),
                        fmt(r.get("negative_recall"), 100),
                        fmt(r.get("always_positive_f1"), 100),
                        r["status"],
                    ]
                    for r in mrpc
                ],
            )
        )
    text.append("<details><summary>Every run and proposal</summary>")
    for run in runs:
        text.append(
            f"<details><summary>{escape(run.task)} · seed {run.seed} · {run.arm} · {escape(run.status)}</summary>"
        )
        text.append(
            table(
                [
                    "Trial",
                    "Parent",
                    "Branch",
                    "Component",
                    "Outcome",
                    "Score %",
                    "Parent delta · pp",
                    "Charged s",
                    "Lessons",
                ],
                [
                    [
                        d["trial_id"],
                        d["parent_trial_id"],
                        d["branch_id"],
                        d["component"],
                        d["outcome"],
                        fmt(d["score"], 100),
                        fmt(d["gain_over_parent_pp"]),
                        fmt(d["compute_seconds"]),
                        ", ".join(d["used_lesson_ids"]),
                    ]
                    for d in run.decisions
                ],
            )
        )
        text.append(
            f'<p class="subtle">Stop reason: {escape(run.stop_reason or "Not recorded")} · detailed proposal text, selection rationale, exact recipe differences and lessons are preserved in CSV/JSON.</p></details>'
        )
    text.append("</details></section>")
    return "".join(text)


def run_row(run):
    row = common.run_row(run)
    row.pop("repair_requests_per_planner_call", None)
    proposer_calls = run.counts.get("calls_proposer")
    row.update(
        {
            "design_version": DESIGN_VERSION,
            "completion_verified": run.completion_verified,
            "completion_issues": run.completion_issues,
            "recorded_branches": len(run.branches),
            "recorded_lessons": len(run.lessons),
            "max_api_calls": run.limits.get("max_api_calls"),
            "max_parameters": run.limits.get("max_parameters"),
            "repair_requests_per_proposer_call": run.counts["recipe_repairs"] / proposer_calls
            if proposer_calls and run.counts.get("recipe_repairs") is not None
            else None,
        }
    )
    job = run.snapshot.get("scheduler", {})
    row.update(
        {
            "scheduler_phase_id": job.get("phase_id"),
            "scheduler_phase_source": job.get("phase_source"),
            "scheduler_state": job.get("state"),
            "execution_phase_count": job.get("execution_phase_count"),
            "recorded_wall_seconds": job.get("recorded_wall_seconds"),
            "wall_time_complete": job.get("wall_time_complete"),
            "phase_consistency_issues": job.get("phase_consistency_issues", []),
            "phase_history": job.get("phase_history", []),
        }
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if any(out == p.resolve() or out == (p / "figures").resolve() for p in args.study):
        parser.error("Choose a new report directory, not an original study/figures directory.")
    if (out / "provenance.json").exists():
        old = json.loads((out / "provenance.json").read_text())
        if old.get("design_version") != DESIGN_VERSION:
            parser.error("Refusing to overwrite another design's report.")
    inputs = common.Inputs()
    studies = [load_study(path.resolve(), inputs) for path in args.study]
    if len({study["id"] for study in studies}) != len(studies):
        parser.error("Study IDs must be unique; different protocols stay separate.")
    out.mkdir(parents=True, exist_ok=True)
    common.style()
    outputs, sections, summaries, contrast_data, lesson_data, case_data = [], [], [], [], [], []
    curves, paired, trees, diagnostics, individual = [], [], [], [], []
    for study in studies:
        summary = summarize(study)
        contrast = factor_contrasts(study)
        lessons = lesson_rows(study, inputs)
        cases = lesson_cases(study, lessons)
        mrpc = common.mrpc_diagnostics(study, inputs)
        summaries += summary
        contrast_data += contrast
        lesson_data += lessons
        case_data += cases
        diagnostics += mrpc
        pictures = {}
        if any(run.points for run in study["runs"]):
            for relative in (False, True):
                files, rows = performance(study, out, relative)
                outputs += files
                curves += rows
                pictures["gain" if relative else "performance"] = files[0]
            files, rows = endpoints(study, out)
            outputs += files
            paired += rows
            pictures["paired"] = files[0]
            files, rows = individual_candidate_plot(study, out)
            outputs += files
            individual += rows
            pictures["individual_candidates"] = files[0]
            files = behavior_plot(study, out)
            outputs += files
            pictures["behavior"] = files[0]
            files = cost_plot(study, out)
            outputs += files
            pictures["costs"] = files[0]
            pictures["trees"] = []
            for task in study["tasks"]:
                for arm in ("B", "D"):
                    candidates = sorted(
                        (
                            r
                            for r in study["runs"]
                            if r.task == task and r.arm == arm and r.decisions
                        ),
                        key=lambda r: r.seed,
                    )
                    if candidates:
                        run = candidates[0]
                        files, _ = branch_tree(run, out)
                        outputs += files
                        pictures["trees"].append(
                            {"path": files[0], "title": f"{task} · {arm} · seed {run.seed}"}
                        )
        for run in study["runs"]:
            for record in run.records:
                metadata = run.trial_metadata.get(record["trial_id"], {})
                trees.append(
                    {
                        "study": run.study,
                        "task": run.task,
                        "seed": run.seed,
                        "arm": run.arm,
                        "trial_id": record["trial_id"],
                        "status": record["result"]["status"],
                        "score": record["result"].get("metrics", {}).get(run.metric)
                        if record["result"]["status"] == "completed"
                        else None,
                        **metadata,
                    }
                )
        sections.append(study_html(study, summary, contrast, lessons, cases, pictures, mrpc))
    runs = [run for study in studies for run in study["runs"]]
    tables = {
        "runs.csv": [run_row(run) for run in runs],
        "summary.csv": summaries,
        "trials.csv": [
            {"study": run.study, "task": run.task, "seed": run.seed, "arm": run.arm, **point}
            for run in runs
            for point in run.points
        ],
        "decisions.csv": [d for run in runs for d in run.decisions],
        "factor_contrasts.csv": contrast_data,
        "lessons.csv": lesson_data,
        "tree_edges.csv": trees,
        "mean_curves.csv": curves,
        "paired_seeds.csv": paired,
        "mrpc_diagnostics.csv": diagnostics,
        "individual_candidates.csv": individual,
    }
    for filename, rows in tables.items():
        common.write_csv(out / filename, rows)
    created = datetime.now(UTC).isoformat()
    analysis = {
        "created_utc": created,
        "design_version": DESIGN_VERSION,
        "claim_scope": SCOPE,
        "studies": [
            {
                "id": study["id"],
                "path": study["path"],
                "expected_runs": study["expected"],
                "protocol": study["protocol"],
                "phase_receipts": study["scheduler"].get("phases", []),
            }
            for study in studies
        ],
        "runs": tables["runs.csv"],
        "summary": summaries,
        "individual_candidates": individual,
        "factor_contrasts": contrast_data,
        "decisions": tables["decisions.csv"],
        "lessons": lesson_data,
        "lesson_use_cases": case_data,
        "tree_edges": trees,
        "mrpc_diagnostics": diagnostics,
        "warnings": inputs.warnings,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    cards = (
        '<div class="design-grid">'
        + "".join(
            f'<div class="design" style="border-color:{COLORS[arm]}"><strong>{escape(arm if arm != "random" else "Random")}</strong>{escape(label)}</div>'
            for arm, label in (
                ("A", "Develop the best recipe; direct proposals"),
                ("B", "Keep two recipe lineages; direct proposals"),
                ("C", "Develop the best recipe; focused changes and comparative lessons"),
                ("D", "Keep two lineages; focused changes and shared comparative lessons"),
                ("random", "Conventional recipe sampling; no language-model decisions"),
            )
        )
        + "</div>"
    )
    intro = (
        '<section><div class="eyebrow">The V2 experiment</div><h2>Keep competing ideas alive. Learn from focused tests.</h2>'
        + cards
        + '<p>All four agent designs receive the same metrics, curves and detailed diagnostics. C/D add a focused component constraint and explicit evidence-linked lessons; B/D add two competing recipe lineages. No passive reviewer switch remains.</p><p class="notice">'
        + escape(SCOPE)
        + "</p></section>"
    )
    notes = (
        "<section><h2>Coverage, accounting and provenance</h2>"
        + "".join(f'<p class="notice">{escape(warning)}</p>' for warning in inputs.warnings)
        + "<p>Every consumed file is SHA-256 hashed. V1 studies are rejected by version checks. Original training artifacts are read only. Candidate scores use final-epoch validation; no test score is imported.</p><p>Shared baseline compute is subtracted from the plotted x-axis, not forgiven from the original budget. Diagnostic overhead remains charged. Completed runs hold their achieved score through the budget; partial runs end at recorded work. Scores first recorded beyond the budget do not enter budget-limited curves.</p><p>Recipe-parent links are not weight inheritance. Lesson text and citation are agent behavior, not independent grading or proof of causation. Model improvements do not establish recursive improvement of the agent implementation.</p></section>"
    )
    document = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'"><title>V2 ML research agents · measured evidence</title><style>{common.CSS}</style></head><body><header><div class="eyebrow">CS329Z · V2 · {DESIGN_VERSION}</div><h1>Which research workflow<br>turns experiments into better models?</h1><p>Branching search, focused refinement, and evidence-linked lessons—measured under a fixed experiment budget.</p></header><main>{intro}{"".join(sections)}{notes}<footer>Generated {escape(created)} · no network dependencies · figures and CSV/JSON accompany this report.</footer></main></body></html>'
    (out / "report.html").write_text(document, encoding="utf-8")
    outputs += [out / filename for filename in [*tables, "analysis.json", "report.html"]]
    provenance = {
        "created_utc": created,
        "design_version": DESIGN_VERSION,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_helper_path": str(Path(common.__file__).resolve()),
        "shared_helper_sha256": hashlib.sha256(Path(common.__file__).read_bytes()).hexdigest(),
        "inputs_sha256": inputs.hashes,
        "outputs_sha256": {
            str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in outputs
        },
        "method": {
            "score_selection": "best candidate final-epoch validation score available at stated charged compute",
            "individual_candidates": "all completed candidates plotted without smoothing or fitting against their own result.compute_seconds; excludes separate diagnostic/API/prior-experiment costs; exact shared-baseline copies deduplicated per task and seed; secondary model execution efficiency analysis, not total search efficiency",
            "partial_censoring": "recorded compute only; no in-flight estimate or carryforward for an unverified/inconsistent completion",
            "completion_check": "finished V2 state, matching terminal reason/trial IDs/score/compute/API usage, hashed research completion receipt, matching branch/lesson counts, latest authoritative phase success and matching summary hash",
            "scheduler": "all phase execution receipts merged by phase start time, latest per job; earlier jobs retained; optional compatibility mirror checked for conflicting snapshots",
            "job_wall_time": "sum of recorded executed-phase durations, including failed/resumed attempts; already_done checks add no runtime; unknown durations remain unknown",
            "api_calls": "usage.calls counts typed role decisions; provider attempts equal calls + transient_retries; unreceipted retries leave token usage and cost unknown",
            "tree_links": "actual parent_trial_id metadata only",
            "lesson_case_selection": "first observed within/cross branch citation per task in seed/design/trial order",
            "spread": "individual seed trajectories and paired endpoints; sample SD in tables",
            "test_scores_used": False,
            "v1_results_used": False,
        },
        "warnings": inputs.warnings,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(out / "report.html"),
                "design_version": DESIGN_VERSION,
                "complete_runs": sum(run.status == "completed" for run in runs),
                "expected_runs": len(runs),
                "warnings": len(inputs.warnings),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
