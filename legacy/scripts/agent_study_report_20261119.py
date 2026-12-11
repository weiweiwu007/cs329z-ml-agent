"""CPU-only, source-hashed report for A-D/random studies and separate legacy MLP exports.

Example (reads snapshots; never trains, imports project code, or calls an API):
  python scripts/agent_study_report_20261119.py \
    --design-version v1-diagnostics-reviewer \
    --study artifacts/agent-study-20261119/remote/studies/cnn-text-abcd-20261119 \
    --legacy-study studies/mlp-covertype-600s --legacy-study studies/mlp-covertype \
    --out artifacts/agent-study-20261119/report

Missing studies/runs are reported as missing, never fabricated. Every protocol is
analyzed separately. The main plot is actual best validation score vs additional
charged compute; a second plot shows change from each seed's starting baseline.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import statistics
import tempfile
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs329z-agent-report-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ARMS = ("A", "B", "C", "D", "random")
DESIGN_VERSION = "v1-diagnostics-reviewer"
TITLES = {
    "cifar100": "CIFAR-100 · CNN",
    "sst2": "SST-2 · Transformer",
    "mrpc": "MRPC · Transformer",
    "covertype": "Covertype · MLP",
}
LABELS = {
    "A": "A · Agent",
    "B": "B · + diagnostics",
    "C": "C · + reviewer",
    "D": "D · Both",
    "random": "Random search",
}
COLORS = {"A": "#2765AD", "B": "#DA6935", "C": "#2765AD", "D": "#DA6935", "random": "#7C8591"}
SLIDE_COLORS = {"A": "#2765AD", "B": "#228879", "C": "#8663B0", "D": "#DA6935", "random": "#7C8591"}
LINES = {"A": "-", "B": "-", "C": (0, (5, 2)), "D": (0, (5, 2)), "random": (0, (1, 2))}
OUTCOMES = {
    "improvement": ("New best", "#277E70"),
    "tie": ("Tied best", "#AFBCBB"),
    "regression": ("Below best", "#E5B070"),
    "rejected": ("Rejected", "#9563A4"),
    "failed": ("Failed", "#BE5459"),
    "timeout": ("Time limit", "#718294"),
}
GROUPS = {
    "Architecture": {
        "hidden_sizes",
        "cnn_channels",
        "cnn_blocks",
        "activation",
        "normalization",
        "pooling",
        "freeze_encoder_layers",
        "freeze_embeddings",
    },
    "Optimization": {
        "optimizer",
        "learning_rate",
        "batch_size",
        "epochs",
        "schedule",
        "momentum",
        "warmup_fraction",
        "decay_fraction",
    },
    "Regularization": {"dropout", "weight_decay", "label_smoothing"},
    "Input / class handling": {
        "augmentation",
        "feature_preprocessing",
        "max_length",
        "class_weighting",
        "sampling",
    },
}
IDENTITY = (
    "task_hash",
    "policy_hash",
    "dataset_hash",
    "starting_model_hash",
    "backend_fingerprint",
    "execution_fingerprint",
    "memory_fingerprint",
)


def num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def boolean(value):
    return value is True or str(value).lower() == "true"


def mean(values):
    clean = [v for v in values if v is not None]
    return statistics.mean(clean) if clean else None


def sd(values):
    clean = [v for v in values if v is not None]
    return statistics.stdev(clean) if len(clean) > 1 else None


def fmt(value, scale=1, digits=2):
    return "—" if value is None else f"{value * scale:,.{digits}f}"


def escape(value):
    return html.escape(str(value))


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value)


@dataclass
class Inputs:
    hashes: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def binary(self, path: Path):
        raw = path.read_bytes()
        self.hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        return raw

    def read(self, path: Path):
        return self.binary(path).decode("utf-8")

    def json(self, path: Path, default=None):
        return json.loads(self.read(path)) if path.exists() else default

    def csv(self, path: Path):
        return list(csv.DictReader(io.StringIO(self.read(path)))) if path.exists() else []

    def events(self, path: Path):
        if not path.exists():
            return []
        lines = self.read(path).splitlines()
        result = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                self.warnings.append(
                    f"{path}: unreadable event line {index + 1}; event counts are incomplete."
                )
        return result


@dataclass
class Run:
    study: str
    task: str
    seed: int
    arm: str
    metric: str
    source: str
    status: str = "missing"
    baseline: float | None = None
    baseline_seconds: float | None = None
    total_budget: float | None = None
    total_seconds: float = 0
    wall_seconds: float | None = None
    diagnostics_seconds: float = 0
    usage: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    points: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    identity: dict = field(default_factory=dict)
    stop_reason: str = ""
    best_metrics: dict = field(default_factory=dict)
    best_parameters: int | None = None
    snapshot: dict = field(default_factory=dict)

    @property
    def additional_budget(self):
        if self.total_budget is None or self.baseline_seconds is None:
            return None
        return max(0.0, self.total_budget - self.baseline_seconds)

    @property
    def observed_seconds(self):
        return max(0.0, self.total_seconds - (self.baseline_seconds or 0))

    @property
    def horizon(self):
        if not self.points:
            return 0.0
        if self.status == "completed" and self.additional_budget is not None:
            return self.additional_budget
        return (
            min(self.observed_seconds, self.additional_budget)
            if self.additional_budget is not None
            else self.observed_seconds
        )

    def score_at(self, seconds):
        if not self.points or seconds < 0 or seconds > self.horizon + 1e-8:
            return None
        index = bisect_right([p["additional_compute_seconds"] for p in self.points], seconds) - 1
        return self.points[index]["best_score"] if index >= 0 else None


def update_points(run, raw_points, total_seconds):
    if not raw_points or raw_points[0].get("score") is None:
        return
    run.baseline = raw_points[0]["score"]
    run.baseline_seconds = raw_points[0]["cumulative_compute_seconds"]
    run.total_seconds = max(total_seconds, raw_points[-1]["cumulative_compute_seconds"])
    best = run.baseline
    previous_time = -1
    for point in raw_points:
        x = max(0.0, point["cumulative_compute_seconds"] - run.baseline_seconds)
        if x < previous_time:
            raise ValueError(f"{run.study}/{run.task}/{run.seed}/{run.arm}: compute decreases.")
        previous_time = x
        if point.get("score") is not None:
            best = max(best, point["score"])
        run.points.append(
            {
                **point,
                "additional_compute_seconds": x,
                "best_score": best,
                "gain_pp": (best - run.baseline) * 100,
            }
        )


def recipe_changes(recipe, reference):
    if not isinstance(recipe, dict) or not isinstance(reference, dict):
        return {}
    return {
        key: {"before": reference.get(key), "after": recipe[key]}
        for key in sorted(recipe)
        if recipe[key] != reference.get(key)
    }


def raw_run(study_id, directory, task, seed, arm, meta, job, inputs):
    path = directory / "runs" / task / f"seed-{seed}" / arm
    spec = inputs.json(path / "task.json", {}) or inputs.json(
        directory / "tasks" / "agents" / task / f"seed-{seed}.json", {}
    )
    summary = inputs.json(path / "summary.json", {})
    state = inputs.json(path / "state.json", {})
    manifest = inputs.json(path / "manifest.json", {})
    events = inputs.events(path / "events.jsonl")
    run = Run(
        study_id,
        task,
        seed,
        arm,
        spec.get("metric", meta.get("metric", "accuracy")),
        "raw run records",
    )
    run.status = (
        "completed" if summary else (job.get("state") or ("partial" if state else "missing"))
    )
    if run.status in {"done_before", "completed"} and not summary:
        run.status = "missing summary"
    run.total_budget = num(spec.get("limits", {}).get("total_compute_seconds"))
    run.wall_seconds = num(job.get("seconds"))
    run.usage = summary.get("usage", state.get("usage", {}))
    run.stop_reason = summary.get("stop_reason", state.get("stop_reason", ""))
    prepared = manifest.get("prepared", {})
    run.identity = {key: summary.get(key, manifest.get(key, prepared.get(key))) for key in IDENTITY}
    run.snapshot = {
        "summary": summary,
        "task_limits": spec.get("limits", {}),
        "scheduler_job": job,
        "variant_settings": manifest.get("variant_settings", {}),
    }
    records = state.get("experiments", [])
    if not records:
        records = [
            inputs.json(p) for p in sorted((path / "trials").glob("trial-*/experiment.json"))
        ]
    costs = [e["payload"] for e in events if e.get("event") == "diagnostic_cost"]
    run.diagnostics_seconds = num(
        summary.get("diagnostic_seconds", state.get("diagnostic_seconds"))
    ) or sum(float(c["seconds"]) for c in costs)
    event_counts = Counter(e.get("event") for e in events)
    planner_calls = sum(
        e.get("event") == "agent_input" and e.get("payload", {}).get("role") == "planner"
        for e in events
    )
    run.counts = {
        "planner_calls": planner_calls,
        "recipe_repairs": event_counts["recipe_repair_requested"],
        "reviews_recorded": sum(bool(r.get("review")) for r in records),
        "review_failures": event_counts["review_failed"],
        "reports_delivered": event_counts["diagnostic_report"],
        "report_failures": event_counts["diagnostics_failed"],
        "invalid_citations": sum(
            len(e.get("payload", {}).get("cited", []))
            for e in events
            if e.get("event") == "invalid_evidence_citation"
        ),
        "diagnostic_access_denied": event_counts["diagnostic_access_denied"],
    }
    if records and not (path / "events.jsonl").exists():
        inputs.warnings.append(
            f"{study_id}/{task}/{seed}/{arm}: event log missing; event-based counts unavailable."
        )
        run.counts = {
            key: value if key == "reviews_recorded" else None for key, value in run.counts.items()
        }
    if arm in {"A", "C", "random"} and run.counts["reports_delivered"]:
        inputs.warnings.append(
            f"{study_id}/{task}/{seed}/{arm}: detailed reports recorded in an arm that should not receive them."
        )
    best = None
    best_recipe = previous_recipe = None
    seen, raw_points = set(), []
    cumulative = 0.0
    for index, record in enumerate(records):
        result = record["result"]
        charge = num(result.get("compute_seconds"))
        if charge is None or charge < 0:
            raise ValueError(f"Invalid compute duration: {path}/{record.get('trial_id')}")
        cumulative += charge
        metric = (
            num(result.get("metrics", {}).get(run.metric))
            if result.get("status") == "completed"
            else None
        )
        if result.get("status") == "completed" and (metric is None or not 0 <= metric <= 1):
            raise ValueError(f"Completed trial missing a valid {run.metric}: {path}")
        before_cost = sum(float(c["seconds"]) for c in costs if c["after_attempt"] < index + 1)
        raw_points.append(
            {
                "attempt": index + 1,
                "trial_id": record["trial_id"],
                "status": result["status"],
                "score": metric,
                "compute_seconds": charge,
                "cumulative_compute_seconds": cumulative + before_cost,
            }
        )
        recipe, plan, review = (
            record.get("recipe"),
            record.get("plan") or {},
            record.get("review") or {},
        )
        key = json.dumps(recipe, sort_keys=True) if recipe else None
        if index:
            outcome = result["status"]
            if metric is not None and best is not None:
                outcome = (
                    "improvement" if metric > best else "regression" if metric < best else "tie"
                )
            changes = recipe_changes(recipe, best_recipe)
            run.decisions.append(
                {
                    "study": study_id,
                    "task": task,
                    "seed": seed,
                    "arm": arm,
                    "decision": index,
                    "trial_id": record["trial_id"],
                    "status": result["status"],
                    "outcome": outcome,
                    "score": metric,
                    "best_before": best,
                    "gain_over_best_pp": (metric - best) * 100
                    if metric is not None and best is not None
                    else None,
                    "compute_seconds": charge,
                    "cumulative_compute_seconds": cumulative + before_cost,
                    "fields_changed_from_best": ";".join(changes),
                    "number_changed_from_best": len(changes),
                    "changes_from_best": changes,
                    "changes_from_previous": recipe_changes(recipe, previous_recipe),
                    "exact_repeat": key in seen if key else False,
                    "observation": plan.get("observation", ""),
                    "hypothesis": plan.get("hypothesis", ""),
                    "predicted_effect": plan.get("predicted_effect", ""),
                    "experiment": plan.get("experiment", ""),
                    "review_prediction_supported": review.get("prediction_supported"),
                    "review_interpretation": review.get("interpretation", ""),
                    "review_next_step": review.get("next_step", ""),
                    "error": result.get("error"),
                    "metrics": result.get("metrics", {}),
                    "recipe": recipe,
                }
            )
        if key:
            seen.add(key)
            previous_recipe = recipe
        if metric is not None and (best is None or metric > best):
            best, best_recipe = metric, recipe
            run.best_metrics = result.get("metrics", {})
            run.best_parameters = result.get("parameter_count")
    total = cumulative + run.diagnostics_seconds
    supplied_total = num(summary.get("total_compute_seconds"))
    if supplied_total is not None and not math.isclose(supplied_total, total, abs_tol=0.05):
        inputs.warnings.append(
            f"{study_id}/{task}/{seed}/{arm}: summary and recorded charged time differ ({supplied_total:.3f} vs {total:.3f}s); report uses the recorded trial and diagnostic costs."
        )
    update_points(run, raw_points, total)
    if run.baseline is None and records:
        inputs.warnings.append(
            f"{study_id}/{task}/{seed}/{arm}: no completed initial baseline; excluded from performance curves."
        )
    return run


def load_study(directory, inputs):
    study = inputs.json(directory / "study.json", {})
    if not study:
        inputs.warnings.append(f"Study not copied yet: {directory}")
        return {
            "id": directory.name,
            "path": str(directory),
            "kind": "raw",
            "tasks": ["cifar100", "sst2", "mrpc"],
            "runs": [],
            "expected": None,
            "protocol": {},
        }
    protocol = inputs.json(directory / "protocol.json", {})
    declared_design = protocol.get("design_version", DESIGN_VERSION)
    if declared_design != DESIGN_VERSION:
        raise ValueError(
            f"This helper supports {DESIGN_VERSION}, not {declared_design}. Use a separate versioned report for the redesigned study."
        )
    status = inputs.json(directory / "status" / "agents.json", {})
    tasks = [t for t in ("cifar100", "sst2", "mrpc") if t in study["tasks"]]
    tasks += [t for t in study["tasks"] if t not in tasks]
    runs = []
    for task in tasks:
        for seed in study["tasks"][task]["seeds"]:
            for arm in ARMS:
                if arm in study.get("arms", ARMS):
                    runs.append(
                        raw_run(
                            study["study_id"],
                            directory,
                            task,
                            seed,
                            arm,
                            study["tasks"][task],
                            status.get("jobs", {}).get(f"{task}.seed-{seed}.{arm}", {}),
                            inputs,
                        )
                    )
    return {
        "id": study["study_id"],
        "path": str(directory),
        "kind": "raw",
        "tasks": tasks,
        "runs": runs,
        "expected": len(runs),
        "protocol": protocol,
    }


def load_legacy(directory, inputs):
    tables = directory if (directory / "quality_vs_compute.csv").exists() else directory / "figures"
    study_id = directory.parent.name if directory.name == "figures" else directory.name
    run_rows = inputs.csv(tables / "runs.csv")
    curves = inputs.csv(tables / "quality_vs_compute.csv")
    decisions = inputs.csv(tables / "decisions.csv")
    figure_meta = inputs.json(tables / "figures.json", {})
    budget = (
        inputs.json(directory / "agent_stage.derived.json", {})
        .get("agent_stage", {})
        .get("total_compute_seconds", {})
    )
    runs = []
    for row in run_rows:
        task, seed, arm = row["task"], int(row["seed"]), row["arm"]
        run = Run(
            study_id, task, seed, arm, "accuracy", "legacy exported tables", status="completed"
        )
        run.total_budget = num(budget.get(task))
        run.stop_reason = row.get("stop_reason", "")
        run.best_parameters = num(row.get("best_model_parameters"))
        run.diagnostics_seconds = num(row.get("diagnostic_seconds")) or 0
        run.usage = {
            "calls": num(row.get("api_calls")),
            "input_tokens": num(row.get("input_tokens")),
            "output_tokens": num(row.get("output_tokens")),
            "cost_usd": num(row.get("api_cost_usd")),
            "tokens_known": True,
        }
        run.counts = {
            key: num(row.get(key))
            for key in (
                "recipe_repairs",
                "reviews_recorded",
                "review_failures",
                "reports_delivered",
                "report_failures",
            )
        }
        run.snapshot = {
            "upstream_run_row": row,
            "upstream_match": figure_meta.get("matched_cases", {}).get(f"{task}.seed-{seed}"),
        }
        mine = sorted(
            (c for c in curves if c["task"] == task and int(c["seed"]) == seed and c["arm"] == arm),
            key=lambda c: int(c["attempt"]),
        )
        raw_points = [
            {
                "attempt": int(c["attempt"]),
                "trial_id": f"trial-{int(c['attempt']) - 1:04d}",
                "score": num(c.get("score")),
                "cumulative_compute_seconds": float(c["cumulative_compute_seconds"]),
                "status": "completed" if num(c.get("score")) is not None else "unscored",
            }
            for c in mine
        ]
        update_points(run, raw_points, num(row.get("compute_seconds")) or 0)
        for record in decisions:
            if record["task"] == task and int(record["seed"]) == seed and record["arm"] == arm:
                decision = {
                    **record,
                    "study": study_id,
                    "seed": seed,
                    "decision": int(record["decision"]),
                    "trial_id": record["trial"],
                    "score": num(record.get("score")),
                    "gain_over_best_pp": (
                        num(record.get("gain_over_best")) * 100
                        if num(record.get("gain_over_best")) is not None
                        else None
                    ),
                    "compute_seconds": num(record.get("compute_seconds")),
                    "number_changed_from_best": num(record.get("number_changed_from_best")),
                    "exact_repeat": boolean(record.get("exact_repeat")),
                }
                if decision["outcome"] == "budget_cut":
                    decision["outcome"] = "timeout"
                if decision["outcome"] == "failure":
                    decision["outcome"] = (
                        decision["status"]
                        if decision["status"] in {"rejected", "timeout"}
                        else "failed"
                    )
                run.decisions.append(decision)
        runs.append(run)
    if not runs:
        inputs.warnings.append(f"No exported legacy run rows: {directory}")
    return {
        "id": study_id,
        "path": str(directory),
        "kind": "legacy",
        "tasks": sorted({r.task for r in runs}) or ["covertype"],
        "runs": runs,
        "expected": len(runs) or None,
        "protocol": {},
        "note": "Earlier MLP protocol, imported from saved CSV exports. Raw run identities and event denominators cannot be independently revalidated from these tables. Not pooled with CNN/text. Covertype began with a five-epoch MLP; extending training contributed to the measured gains, so this is not evidence of improving a converged model. The earlier random-search results include the documented class-weighting/label-smoothing interaction; their weakness is not proof of agent intelligence or a clean new-protocol comparison. The new CNN study starts from a properly trained 100-epoch baseline.",
    }


def aggregate(study):
    result = []
    for task in study["tasks"]:
        valid = [r for r in study["runs"] if r.task == task and r.points]
        common = min((r.horizon for r in valid), default=0)
        for arm in ARMS:
            expected = [r for r in study["runs"] if r.task == task and r.arm == arm]
            mine = [r for r in expected if r.points]
            scores = [r.score_at(common) for r in mine]
            gains = [
                (score - r.baseline) * 100 for score, r in zip(scores, mine) if score is not None
            ]
            decisions = [d for r in mine for d in r.decisions]
            counts = Counter(d["outcome"] for d in decisions)
            result.append(
                {
                    "study": study["id"],
                    "task": task,
                    "arm": arm,
                    "expected_seeds": len(expected),
                    "observed_seeds": len(mine),
                    "completed_seeds": sum(r.status == "completed" for r in expected),
                    "common_additional_seconds": common,
                    "mean_score_at_common_time": mean(scores),
                    "sd_score_at_common_time": sd(scores),
                    "mean_gain_pp_at_common_time": mean(gains),
                    "sd_gain_pp_at_common_time": sd(gains),
                    "postbaseline_attempts": len(decisions),
                    "new_best_count": counts["improvement"],
                    "new_best_rate": counts["improvement"] / len(decisions) if decisions else None,
                    "exact_repeat_count": sum(boolean(d.get("exact_repeat")) for d in decisions),
                    "mean_fields_changed_from_best": mean(
                        [num(d.get("number_changed_from_best")) for d in decisions]
                    ),
                    **{
                        "share_changing_" + slug(group).lower(): sum(
                            bool(set(d.get("fields_changed_from_best", "").split(";")) & fields)
                            for d in decisions
                        )
                        / len(decisions)
                        if decisions
                        else None
                        for group, fields in GROUPS.items()
                    },
                    "rejected_count": counts["rejected"],
                    "rejected_rate": counts["rejected"] / len(decisions) if decisions else None,
                    "failed_or_timeout_count": counts["failed"] + counts["timeout"],
                    "failed_or_timeout_rate": (counts["failed"] + counts["timeout"])
                    / len(decisions)
                    if decisions
                    else None,
                    "mean_api_usd": mean([num(r.usage.get("cost_usd")) for r in mine]),
                    "known_api_cost_runs": sum(
                        num(r.usage.get("cost_usd")) is not None for r in mine
                    ),
                    "mean_api_calls": mean([num(r.usage.get("calls")) for r in mine]),
                    "mean_additional_charged_seconds": mean([r.observed_seconds for r in mine]),
                    "mean_job_wall_seconds": mean([r.wall_seconds for r in mine]),
                    "known_wall_time_runs": sum(r.wall_seconds is not None for r in mine),
                    "all_expected_runs_complete": len(mine) == len(expected)
                    and all(r.status == "completed" for r in expected)
                    and bool(expected),
                }
            )
    return result


def contrasts(study):
    rows = []
    names = (
        ("A", "B", "Diagnostics without reviewer"),
        ("C", "D", "Diagnostics with reviewer"),
        ("A", "C", "Reviewer without diagnostics"),
        ("B", "D", "Reviewer with diagnostics"),
    )
    for task in study["tasks"]:
        for seed in sorted({r.seed for r in study["runs"] if r.task == task}):
            cell = {
                r.arm: r for r in study["runs"] if r.task == task and r.seed == seed and r.points
            }
            for before, after, question in names:
                if before not in cell or after not in cell:
                    continue
                a, b = cell[before], cell[after]
                mismatched = [
                    k
                    for k in IDENTITY
                    if a.identity.get(k) and b.identity.get(k) and a.identity[k] != b.identity[k]
                ]
                missing = [k for k in IDENTITY if not a.identity.get(k) or not b.identity.get(k)]
                identity = (
                    "mismatch: " + ", ".join(mismatched)
                    if mismatched
                    else "unverified legacy exports"
                    if study["kind"] == "legacy"
                    else "missing: " + ", ".join(missing)
                    if missing
                    else "matched"
                )
                if a.total_budget != b.total_budget:
                    identity += "; budget mismatch"
                x = min(a.horizon, b.horizon)
                rows.append(
                    {
                        "study": study["id"],
                        "task": task,
                        "seed": seed,
                        "comparison": f"{after} − {before}",
                        "question": question,
                        "additional_seconds": x,
                        "difference_pp": (b.score_at(x) - a.score_at(x)) * 100
                        if not mismatched and a.total_budget == b.total_budget
                        else None,
                        "identity_check": identity,
                        "both_completed": a.status == b.status == "completed",
                    }
                )
    return rows


def mrpc_diagnostics(study, inputs):
    """Offline confusion metrics for the validation-selected model at common compute."""
    if study["kind"] != "raw":
        return []
    runs = [r for r in study["runs"] if r.task == "mrpc" and r.points]
    if not runs:
        return []
    import numpy as np

    horizon = min(r.horizon for r in runs)
    rows = []
    for run in runs:
        selected_score = run.score_at(horizon)
        selected = next(
            p
            for p in run.points
            if p["additional_compute_seconds"] <= horizon and p.get("score") == selected_score
        )
        path = (
            Path(study["path"])
            / "runs"
            / "mrpc"
            / f"seed-{run.seed}"
            / run.arm
            / "trials"
            / selected["trial_id"]
            / "validation_outputs.npz"
        )
        row = {
            "study": study["id"],
            "task": "mrpc",
            "seed": run.seed,
            "arm": run.arm,
            "trial_id": selected["trial_id"],
            "common_additional_seconds": horizon,
            "selection": "first candidate attaining best validation F1 available at common compute",
            "source": str(path),
            "status": "missing validation outputs",
            "method": "argmax(logits, axis=1); label 1 is paraphrase; confusion rows=true, columns=predicted; label order [0, 1]",
        }
        if path.exists():
            try:
                raw = inputs.binary(path)
                with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                    logits, labels = data["logits"], data["labels"]
                if (
                    logits.ndim != 2
                    or logits.shape[1] != 2
                    or labels.shape != (len(logits),)
                    or not len(labels)
                    or not np.isfinite(logits).all()
                    or not np.isin(labels, [0, 1]).all()
                ):
                    raise ValueError("Expected finite [N,2] logits and [N] binary labels.")
                predicted = logits.argmax(axis=1)
                matrix = np.bincount(labels.astype(np.int64) * 2 + predicted, minlength=4).reshape(
                    2, 2
                )
                tn, fp, fn, tp = (int(x) for x in matrix.ravel())
                positive_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
                if not math.isclose(positive_f1, selected_score, abs_tol=1e-9):
                    raise ValueError("Saved logits disagree with the selected trial's F1 receipt.")
                row.update(
                    {
                        "status": "measured from saved logits",
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "n": len(labels),
                        "positive_labels": tp + fn,
                        "accuracy": (tn + tp) / len(labels),
                        "positive_f1": positive_f1,
                        "macro_f1": (positive_f1 + negative_f1) / 2,
                        "negative_recall": tn / (tn + fp) if tn + fp else None,
                        "positive_recall": tp / (tp + fn) if tp + fn else None,
                        "positive_precision": tp / (tp + fp) if tp + fp else 0.0,
                        "confusion_true_by_predicted": matrix.tolist(),
                        "always_positive_f1": 2 * (tp + fn) / (len(labels) + tp + fn),
                        "logits_shape": list(logits.shape),
                        "logits_dtype": str(logits.dtype),
                    }
                )
            except (ValueError, KeyError, OSError) as exc:
                row["status"] = "unavailable: " + str(exc)
                inputs.warnings.append(f"{study['id']}/mrpc/{run.seed}/{run.arm}: {row['status']}")
        rows.append(row)
    return rows


def endpoint_plot(study, out):
    """Paired seed endpoints prevent a clean mean-only slide from hiding spread."""
    figure, axes = plt.subplots(
        1, len(study["tasks"]), figsize=(max(7, 4.7 * len(study["tasks"])), 4), squeeze=False
    )
    rows = []
    for task, axis in zip(study["tasks"], axes[0]):
        runs = [r for r in study["runs"] if r.task == task and r.points]
        horizon = min((r.horizon for r in runs), default=0)
        seeds = sorted({r.seed for r in runs})
        for seed_index, seed in enumerate(seeds):
            mine = {r.arm: r for r in runs if r.seed == seed}
            xs, ys = [], []
            for x, arm in enumerate(ARMS):
                if arm not in mine:
                    continue
                score = mine[arm].score_at(horizon) * 100
                xs.append(x)
                ys.append(score)
                axis.scatter(
                    x,
                    score,
                    color=SLIDE_COLORS[arm],
                    s=43,
                    marker=("o", "s", "^")[seed_index % 3],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
                rows.append(
                    {
                        "study": study["id"],
                        "task": task,
                        "seed": seed,
                        "arm": arm,
                        "additional_seconds": horizon,
                        "validation_score": score / 100,
                        "run_completed": mine[arm].status == "completed",
                    }
                )
            axis.plot(xs, ys, color="#9AA7B6", linewidth=0.8, alpha=0.6, zorder=1)
        for x, arm in enumerate(ARMS):
            values = [r.score_at(horizon) * 100 for r in runs if r.arm == arm]
            if values:
                axis.plot(
                    [x - 0.18, x + 0.18],
                    [mean(values)] * 2,
                    color=SLIDE_COLORS[arm],
                    linewidth=3,
                    zorder=4,
                )
        axis.set_xticks(range(5), ["A", "B", "C", "D", "Random"])
        axis.set_title(
            f"{TITLES.get(task, task)}\nAt {horizon / 60:.2f} additional minutes"
            if runs
            else f"{TITLES.get(task, task)}\nAwaiting scored runs"
        )
        axis.set_ylabel("Best validation score (%)")
        axis.grid(axis="y")
        if not runs:
            axis.set_yticks([])
        if seeds:
            axis.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color="#7C8591",
                        marker=("o", "s", "^")[i % 3],
                        linestyle="none",
                        label=f"Seed {seed}",
                    )
                    for i, seed in enumerate(seeds)
                ],
                frameon=False,
                fontsize=8,
            )
    figure.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.5)
    figure.text(
        0.02,
        0.02,
        "Symbols: individual seeds; gray lines connect the same seed. Short colored bars: mean.\nAll arms shown at common available compute within each task; partial coverage remains exploratory.",
        fontsize=9,
        color="#58697B",
    )
    return save_figure(figure, out, f"{slug(study['id'])}-paired-seeds"), rows


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD3DB",
            "axes.labelcolor": "#3E4E60",
            "text.color": "#203145",
            "xtick.color": "#58697B",
            "ytick.color": "#58697B",
            "grid.color": "#E5EAF0",
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(figure, out, stem):
    files = []
    for suffix in ("png", "pdf"):
        path = out / f"{stem}.{suffix}"
        figure.savefig(
            path,
            dpi=190,
            bbox_inches="tight",
            metadata={"Creator": "CS329Z measured agent-study report"},
        )
        files.append(path)
    plt.close(figure)
    return files


def performance_plot(study, out, relative=False, slide=False):
    tasks = study["tasks"]
    palette = SLIDE_COLORS if slide else COLORS
    figure, axes = plt.subplots(
        1, len(tasks), figsize=(max(7, 4.7 * len(tasks)), 4.5), squeeze=False
    )
    curve_rows = []
    for task, axis in zip(tasks, axes[0]):
        valid = [r for r in study["runs"] if r.task == task and r.points]
        for arm in ARMS:
            runs = [r for r in valid if r.arm == arm]
            if not runs:
                continue
            for run in runs:
                points = [p for p in run.points if p["additional_compute_seconds"] <= run.horizon]
                xs = [p["additional_compute_seconds"] / 60 for p in points] + [run.horizon / 60]
                ys = [(p["best_score"] - (run.baseline if relative else 0)) * 100 for p in points]
                ys.append((run.score_at(run.horizon) - (run.baseline if relative else 0)) * 100)
                axis.step(
                    xs,
                    ys,
                    where="post",
                    color=palette[arm],
                    linestyle=LINES[arm],
                    linewidth=0.8,
                    alpha=0.22,
                )
                axis.scatter(
                    xs[-1],
                    ys[-1],
                    s=12,
                    color=palette[arm],
                    alpha=0.4,
                    marker="o" if run.status == "completed" else "x",
                )
            horizon = min(r.horizon for r in runs)
            grid = sorted(
                {
                    0.0,
                    horizon,
                    *(
                        p["additional_compute_seconds"]
                        for r in runs
                        for p in r.points
                        if p["additional_compute_seconds"] <= horizon
                    ),
                }
            )
            values = [
                [(r.score_at(t) - (r.baseline if relative else 0)) * 100 for r in runs]
                for t in grid
            ]
            means = [mean(v) for v in values]
            deviations = [sd(v) for v in values]
            axis.step(
                [x / 60 for x in grid],
                means,
                where="post",
                color=palette[arm],
                linestyle=LINES[arm],
                linewidth=2.2,
                label=f"{arm if arm != 'random' else 'Random'} (n={len(runs)})",
            )
            if len(runs) >= 3 and not slide:
                axis.fill_between(
                    [x / 60 for x in grid],
                    [m - s for m, s in zip(means, deviations)],
                    [m + s for m, s in zip(means, deviations)],
                    step="post",
                    color=palette[arm],
                    alpha=0.07,
                )
            curve_rows.extend(
                {
                    "study": study["id"],
                    "task": task,
                    "arm": arm,
                    "additional_seconds": t,
                    "n": len(runs),
                    "mean": m,
                    "sample_sd": s,
                    "y_unit": "gain_percentage_points" if relative else "score_percent",
                }
                for t, m, s in zip(grid, means, deviations)
            )
        if valid:
            unique = {r.seed: r.baseline for r in valid}
            for baseline in unique.values():
                axis.axhline(
                    0 if relative else baseline * 100,
                    color="#A2ADBA",
                    linewidth=0.6,
                    linestyle="--",
                    alpha=0.35,
                )
            axis.axhline(
                0 if relative else mean(list(unique.values())) * 100,
                color="#4B5969",
                linewidth=1,
                linestyle="--",
                alpha=0.8,
            )
            axis.legend(fontsize=8, ncol=2, loc="best", frameon=False)
            axis.set_xlim(left=0)
        else:
            axis.text(
                0.5,
                0.5,
                "No scored agent trials yet",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="#718294",
            )
        expected = [r for r in study["runs"] if r.task == task]
        done = sum(r.status == "completed" for r in expected)
        metric = next((r.metric for r in expected), "f1" if task == "mrpc" else "accuracy")
        coverage = (
            f"{done}/{len(expected)} runs complete"
            if study["expected"] is not None
            else "Awaiting copied study records"
        )
        axis.set_title(f"{TITLES.get(task, task)}\n{coverage}", pad=12)
        if not valid:
            axis.set_xticks([])
            axis.set_yticks([])
        axis.set_xlabel("Additional charged compute (minutes)")
        axis.set_ylabel(
            "Gain from baseline (percentage points)"
            if relative
            else f"Best validation {'positive-class F1' if metric == 'f1' else metric.replace('_', ' ')} (%)"
        )
        axis.grid(alpha=0.8)
    figure.tight_layout(rect=(0, 0.1, 1, 0.99), w_pad=2.5)
    figure.text(
        0.02,
        0.025,
        "Bold: seed mean. Thin: individual seeds. Gray: starting baseline.\nSee the paired-seed panel for variation; partial runs stop at recorded compute."
        if slide
        else "Bold: available-seed mean; thin: individual seeds; shaded: ±1 sample SD when n≥3. Dashed gray: starting baseline.\nCompleted runs retain their measured best to the declared budget; partial runs stop at recorded compute. No test scores.",
        fontsize=10 if slide else 8,
        color="#58697B",
    )
    stem = f"{slug(study['id'])}-{'slide-performance' if slide else 'gain' if relative else 'performance'}"
    return save_figure(figure, out, stem), curve_rows


def behavior_plot(study, out):
    figure, axes = plt.subplots(
        1, len(study["tasks"]), figsize=(max(7, 4.7 * len(study["tasks"])), 4), squeeze=False
    )
    for task, axis in zip(study["tasks"], axes[0]):
        for y, arm in enumerate(ARMS):
            decisions = [
                d for r in study["runs"] if r.task == task and r.arm == arm for d in r.decisions
            ]
            counts = Counter(d["outcome"] for d in decisions)
            offset = 0
            for outcome, (_label, color) in OUTCOMES.items():
                width = counts[outcome] / len(decisions) * 100 if decisions else 0
                axis.barh(
                    y, width, left=offset, color=color, height=0.6, edgecolor="white", linewidth=0.5
                )
                offset += width
            axis.text(103, y, f"n={len(decisions)}", va="center", fontsize=8)
        axis.set(
            yticks=range(5),
            yticklabels=["A", "B", "C", "D", "Random"],
            xlim=(0, 120),
            xlabel="Share of recorded post-baseline attempts (%)",
            title=TITLES.get(task, task),
        )
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.invert_yaxis()
        axis.grid(axis="x")
    handles = [
        Line2D([], [], marker="s", linestyle="none", color=color, markersize=9, label=label)
        for label, color in OUTCOMES.values()
    ]
    figure.legend(handles=handles, ncol=6, loc="lower center", frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2)
    return save_figure(figure, out, f"{slug(study['id'])}-behavior")


def cost_plot(study, out):
    tasks = study["tasks"]
    figure, axes = plt.subplots(len(tasks), 3, figsize=(13, 2.9 * len(tasks)), squeeze=False)
    for row, task in enumerate(tasks):
        for col, (name, getter, divisor) in enumerate(
            (
                ("Additional charged compute (min)", lambda r: r.observed_seconds, 60),
                ("API cost (USD)", lambda r: num(r.usage.get("cost_usd")), 1),
                ("Whole job wall time (min)", lambda r: r.wall_seconds, 60),
            )
        ):
            axis = axes[row, col]
            for x, arm in enumerate(ARMS):
                runs = [r for r in study["runs"] if r.task == task and r.arm == arm and r.points]
                values = [getter(r) / divisor for r in runs if getter(r) is not None]
                if values:
                    axis.bar(
                        x,
                        mean(values),
                        width=0.6,
                        color=COLORS[arm],
                        alpha=0.75,
                        hatch="//" if arm in {"C", "D"} else None,
                    )
                    axis.scatter(
                        [x + (i - (len(values) - 1) / 2) * 0.08 for i in range(len(values))],
                        values,
                        color="#203145",
                        s=13,
                        zorder=3,
                    )
                else:
                    axis.text(x, 0, "n/a", ha="center", va="bottom", fontsize=8)
            axis.set_xticks(range(5), ["A", "B", "C", "D", "Random"])
            axis.set_title(f"{TITLES.get(task, task)} · {name}", fontsize=10)
            axis.grid(axis="y")
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    figure.tight_layout(rect=(0, 0.035, 1, 1), h_pad=2.4)
    figure.text(
        0.02,
        0.006,
        "Bars: mean of known recorded values; dots: seeds. Partial-run costs are costs so far. Charged compute is protocol accounting, not rental billing or GPU utilization.",
        fontsize=8,
        color="#58697B",
    )
    return save_figure(figure, out, f"{slug(study['id'])}-costs")


def table(headers, rows):
    return (
        '<div class="table-scroll"><table><thead><tr>'
        + "".join(f"<th>{escape(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def image(path, caption):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'


def run_row(run):
    return {
        "study": run.study,
        "task": run.task,
        "seed": run.seed,
        "arm": run.arm,
        "status": run.status,
        "source": run.source,
        "metric": run.metric,
        "baseline_score": run.baseline,
        "baseline_charged_seconds": run.baseline_seconds,
        "declared_total_budget_seconds": run.total_budget,
        "additional_budget_seconds": run.additional_budget,
        "additional_recorded_compute_seconds": run.observed_seconds,
        "recorded_compute_seconds": run.total_seconds,
        "job_wall_seconds": run.wall_seconds,
        "diagnostic_seconds": run.diagnostics_seconds,
        "curve_horizon_seconds": run.horizon,
        "best_score_at_horizon": run.score_at(run.horizon),
        "best_score_observed": run.points[-1]["best_score"] if run.points else None,
        "recorded_attempts_including_baseline": len(run.points),
        "postbaseline_attempts": len(run.decisions),
        "best_observed_model_parameters": run.best_parameters,
        "repair_requests_per_planner_call": run.counts.get("recipe_repairs")
        / run.counts["planner_calls"]
        if run.counts.get("planner_calls") and run.counts.get("recipe_repairs") is not None
        else None,
        "stop_reason": run.stop_reason,
        **{f"api_{k}": v for k, v in run.usage.items()},
        **run.counts,
        **{f"best_observed_model_{k}": v for k, v in run.best_metrics.items()},
    }


def selected_examples(study):
    cases = []
    for task in study["tasks"]:
        candidates = [
            d for r in study["runs"] if r.task == task and r.arm != "random" for d in r.decisions
        ]
        scored = [d for d in candidates if num(d.get("gain_over_best_pp")) is not None]
        chosen = []
        improvements = [d for d in scored if d["gain_over_best_pp"] > 0]
        regressions = [d for d in scored if d["gain_over_best_pp"] < 0]
        if improvements:
            chosen.append(
                (
                    "Largest measured improvement over prior best",
                    max(improvements, key=lambda d: d["gain_over_best_pp"]),
                )
            )
        if regressions:
            chosen.append(
                (
                    "Largest measured regression against prior best",
                    min(regressions, key=lambda d: d["gain_over_best_pp"]),
                )
            )
        failed = [d for d in candidates if d["status"] != "completed"]
        if failed:
            chosen.append(
                ("First recorded unsuccessful execution in task/seed/arm order", failed[0])
            )
        seen = set()
        for rule, record in chosen:
            key = record["seed"], record["arm"], record["trial_id"]
            if key not in seen:
                seen.add(key)
                cases.append({"selection_rule": rule, **record})
    return cases


def section(study, aggregate_rows, contrast_rows, pictures, mrpc_rows):
    runs = study["runs"]
    done = sum(r.status == "completed" for r in runs)
    observed = sum(bool(r.points) for r in runs)
    expected = study["expected"]
    text = [
        f'<section id="{slug(study["id"])}"><div class="eyebrow">{"Earlier MLP protocol · analyzed separately" if study["kind"] == "legacy" else "CNN and transformer study"}</div><h2>{escape(study["id"])}</h2>',
        f'<p class="subtle">{done}/{expected if expected is not None else "unknown"} runs complete · {observed} runs with a scored baseline · snapshot only</p>',
    ]
    if study.get("note"):
        text.append(f'<p class="notice">{escape(study["note"])}</p>')
    if expected is None or done != expected:
        text.append(
            '<p class="notice">Partial coverage. Missing runs contribute no score, and unfinished runs contribute only their recorded work. An available-run mean is not a completed equal-budget comparison.</p>'
        )
    text.append(
        image(
            pictures["slide"],
            "Validation performance: each candidate contributes its final-epoch score when its execution finishes. The curve retains the best completed candidate. The shared starting baseline is excluded from the x-axis, but remains charged in the run budget. API latency and process startup are reported separately where recorded.",
        )
    )
    text.append(
        "<h3>At the same observed compute</h3><p>Within each task, the table uses the shortest available trajectory horizon across arms and seeds. A completed run retains its achieved score to its declared budget; a partial run is censored at its recorded compute. Seed counts remain visible.</p>"
    )
    text.append(
        table(
            [
                "Task",
                "Arm",
                "Complete / expected",
                "Observed seeds",
                "Common min",
                "Validation % · mean ± SD",
                "Gain · pp",
                "New best / attempts",
                "API $ · known runs",
            ],
            [
                [
                    r["task"],
                    r["arm"],
                    f"{r['completed_seeds']}/{r['expected_seeds']}",
                    r["observed_seeds"],
                    fmt(r["common_additional_seconds"], 1 / 60),
                    f"{fmt(r['mean_score_at_common_time'], 100)} ± {fmt(r['sd_score_at_common_time'], 100)}",
                    fmt(r["mean_gain_pp_at_common_time"]),
                    f"{r['new_best_count']}/{r['postbaseline_attempts']}",
                    f"{fmt(r['mean_api_usd'], digits=3)} · n={r['known_api_cost_runs']}",
                ]
                for r in aggregate_rows
            ],
        )
    )
    text.append(
        '<p class="subtle">SD is descriptive sample standard deviation, not a confidence interval. A dash means unavailable; a single seed has no estimated SD. Task metrics and study protocols are never pooled.</p>'
    )
    text.append(
        "<details><summary>Baseline-relative improvement</summary>"
        + image(
            pictures["gain"],
            "Gain in percentage points relative to each run's seed-specific baseline. The curve cannot fall because it retains the best measured candidate; this does not mean each proposal improved the model.",
        )
        + "</details>"
    )
    text.append(
        image(
            pictures["paired"],
            "Individual seeds at the same available compute. Connecting lines pair the same seed; short bars show the mean. These are observed seed differences, not confidence intervals.",
        )
    )
    text.append(
        "<details><summary>Full trajectory plot with sample standard deviation</summary>"
        + image(
            pictures["performance"],
            "The scientific export includes all seed curves and ±1 sample SD when at least three seeds are available.",
        )
        + "</details>"
    )
    if mrpc_rows:
        text.append(
            "<h3>MRPC: what does the F1 score conceal?</h3><p>For each arm and seed, these metrics are recomputed from the saved final validation logits of the model selected at common compute. Label 1 means paraphrase. Non-paraphrase recall measures recognition of label 0. This is offline analysis; it does not send extra diagnostics to A or C.</p>"
        )
        text.append(
            table(
                [
                    "Arm",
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
                    for r in mrpc_rows
                ],
            )
        )
    text.append("<h3>What did the agents actually do?</h3>")
    text.append(
        image(
            pictures["behavior"],
            "Each post-baseline counted attempt is classified against the preceding best validation score. New best means a strict numerical gain, with no claim that the change exceeds training noise. Rejected means the harness did not accept the attempt; failed/time-limit attempts are retained in the denominator. Recipe repairs are separate events, not extra experiments.",
        )
    )
    text.append(
        table(
            [
                "Task",
                "Arm",
                "Rejected / attempts",
                "Failed or timed out / attempts",
                "Recipe repairs",
                "Reviewer records",
                "Reports delivered",
                "Mean fields changed",
            ],
            [
                [
                    task,
                    arm,
                    f"{sum(d['outcome'] == 'rejected' for d in ds)}/{len(ds)}",
                    f"{sum(d['outcome'] in {'failed', 'timeout'} for d in ds)}/{len(ds)}",
                    fmt(sum(r.counts.get("recipe_repairs") or 0 for r in members), digits=0),
                    fmt(sum(r.counts.get("reviews_recorded") or 0 for r in members), digits=0),
                    fmt(sum(r.counts.get("reports_delivered") or 0 for r in members), digits=0),
                    fmt(mean([num(d.get("number_changed_from_best")) for d in ds])),
                ]
                for task in study["tasks"]
                for arm in ARMS
                if (members := [r for r in runs if r.task == task and r.arm == arm and r.points])
                for ds in [[d for r in members for d in r.decisions]]
            ],
        )
    )
    text.append(
        "<h3>Diagnostics and reviewer comparisons</h3><p>B−A and D−C isolate diagnostic access; C−A and D−B isolate the separate reviewer. Positive values favor adding the component. Each pair is evaluated at its common recorded horizon. Raw identity mismatches suppress the contrast; absent identities are explicitly unverified.</p>"
    )
    text.append(
        table(
            [
                "Task",
                "Seed",
                "Comparison",
                "Question",
                "Common min",
                "Difference · pp",
                "Both complete",
                "Identity",
            ],
            [
                [
                    r["task"],
                    r["seed"],
                    r["comparison"],
                    r["question"],
                    fmt(r["additional_seconds"], 1 / 60),
                    fmt(r["difference_pp"]),
                    r["both_completed"],
                    r["identity_check"],
                ]
                for r in contrast_rows
            ],
        )
    )
    text.append(
        "<h3>Compute, API cost and elapsed time</h3>"
        + image(
            pictures["costs"],
            "These are separate resources. Charged compute includes trial work and diagnostic overhead under the harness protocol; it is not measured GPU utilization or provider billing. API prices are shown only when recorded. Wall time includes setup and API waiting when available.",
        )
    )
    text.append(
        "<h3>Concrete proposals and measured outcomes</h3><p>Examples are selected mechanically per task: largest gain, largest regression, and first failed attempt. They illustrate recorded behavior, not the prevalence or cause of a design effect. Reviewer judgments are model statements, not independent grading.</p>"
    )
    for case in selected_examples(study):
        text.append(
            f'<article class="case"><div class="eyebrow">{escape(case["selection_rule"])}</div><h4>{escape(case["task"])} · {escape(case["arm"])} · seed {case["seed"]} · {escape(case["trial_id"])}</h4><p><strong>{escape(case["outcome"])} · score {fmt(case.get("score"), 100)}% · {fmt(case.get("gain_over_best_pp"))} pp vs previous best · {fmt(case.get("compute_seconds"))} seconds</strong></p>'
        )
        text.append(
            f'<p><span class="label">Changed settings</span>{escape(case.get("fields_changed_from_best") or "No valid recipe recorded")}</p>'
        )
        for key, label in (
            ("hypothesis", "Agent hypothesis"),
            ("experiment", "Proposed experiment"),
            ("review_next_step", "Reviewer next step"),
            ("error", "Execution error"),
        ):
            if case.get(key):
                text.append(f'<p><span class="label">{label}</span>{escape(case[key])}</p>')
        if case.get("changes_from_best"):
            text.append(
                f"<details><summary>Exact recipe changes</summary><pre>{escape(json.dumps(case['changes_from_best'], indent=2))}</pre></details>"
            )
        text.append("</article>")
    text.append("<details><summary>All run statuses and per-trial trace</summary>")
    for run in runs:
        text.append(
            f'<details class="run"><summary>{escape(run.task)} · seed {run.seed} · {escape(run.arm)} · {escape(run.status)} · {len(run.decisions)} post-baseline attempts</summary>'
        )
        text.append(
            table(
                [
                    "Trial",
                    "Status",
                    "Outcome",
                    "Score %",
                    "Gain vs prior best · pp",
                    "Charged s",
                    "Changed fields",
                ],
                [
                    [
                        d["trial_id"],
                        d["status"],
                        d["outcome"],
                        fmt(d.get("score"), 100),
                        fmt(d.get("gain_over_best_pp")),
                        fmt(d.get("compute_seconds")),
                        d.get("fields_changed_from_best", ""),
                    ]
                    for d in run.decisions
                ],
            )
        )
        text.append(
            f'<p class="subtle">Stop reason: {escape(run.stop_reason or "Not recorded")} · API calls: {fmt(num(run.usage.get("calls")), digits=0)} · source: {escape(run.source)}</p></details>'
        )
    text.append("</details></section>")
    return "".join(text)


CSS = """
:root{--ink:#203145;--muted:#65758a;--line:#dfe5ed;--blue:#2765ad}*{box-sizing:border-box}body{margin:0;background:#f1f4f8;color:var(--ink);font:15px/1.65 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}header{background:#142b43;color:white;padding:60px max(24px,calc((100vw - 1350px)/2));border-bottom:6px solid #dc8451}header p{max-width:820px;color:#c9d8e7;margin-bottom:0}h1{font-size:clamp(30px,4vw,48px);line-height:1.15;font-weight:650;letter-spacing:-1.4px;margin:12px 0 20px}.eyebrow{text-transform:uppercase;font-size:11px;letter-spacing:1.7px;font-weight:700;color:#55748f}header .eyebrow{color:#91b1cf}main{max-width:1400px;margin:auto;padding:28px 24px 70px}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;margin-bottom:22px}a{color:#2765ad;text-decoration:none}a:hover{text-decoration:underline}section{background:white;border:1px solid var(--line);border-radius:14px;padding:30px;margin-bottom:28px;box-shadow:0 4px 18px #18364b06}h2{font-size:26px;line-height:1.25;margin:8px 0 10px;letter-spacing:-.5px}h3{font-size:20px;margin:34px 0 10px}h4{font-size:16px;margin:5px 0 8px}p{max-width:1120px;margin:10px 0 18px}.subtle,figcaption{color:var(--muted);font-size:13px}.notice{background:#fff4e9;border-left:3px solid #d78541;padding:14px 18px;font-size:14px;max-width:none}.table-scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px;margin:15px 0 18px}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th{text-align:left;background:#f3f6fa;white-space:nowrap;color:#41566d;font-size:11px;letter-spacing:.1px}td,th{padding:10px 12px;border-bottom:1px solid #e8edf3;vertical-align:top}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f8fafc}figure{margin:20px 0 26px}figure img{display:block;width:100%;height:auto}figcaption{padding:10px 10px 0;line-height:1.5}details{border:1px solid var(--line);border-radius:7px;padding:12px 16px;margin:12px 0}summary{cursor:pointer;font-size:14px;font-weight:600}details[open]>summary{margin-bottom:16px}.case{background:#f7f9fc;border:1px solid #e1e7ef;border-radius:9px;padding:20px 22px;margin:15px 0}.case p{font-size:13px;margin-bottom:12px}.label{display:block;color:#60758a;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.5;background:#eef2f7;padding:14px;border-radius:6px}.run{background:#fbfcfe}.design-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}.design{padding:15px;background:#f4f7fb;border-top:3px solid var(--blue);border-radius:5px;font-size:13px}.design strong{display:block;font-size:19px;margin-bottom:4px}footer{color:var(--muted);font-size:12px;padding:0 8px}@media(max-width:700px){main{padding:16px 10px}section{padding:18px 12px}header{padding:36px 22px}.design-grid{grid-template-columns:repeat(2,1fr)}}@media print{body{background:white}header{padding:24px;color:#203145;background:white}header p{color:#41566d}main{padding:0}section{break-inside:auto;box-shadow:none}details{display:none}.case,figure{break-inside:avoid}}
"""


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(
            {
                k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                if isinstance(v, (dict, list))
                else v
                for k, v in row.items()
            }
            for row in rows
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, action="append", default=[])
    parser.add_argument("--legacy-study", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--design-version",
        choices=[DESIGN_VERSION],
        required=True,
        help="Explicitly identify the old diagnostics/reviewer design; redesigned arms require a separate report implementation.",
    )
    args = parser.parse_args()
    if not args.study and not args.legacy_study:
        parser.error("Provide at least one --study or --legacy-study.")
    out = args.out.resolve()
    if any(
        out == p.resolve() or out == (p / "figures").resolve()
        for p in args.study + args.legacy_study
    ):
        parser.error(
            "Use a new report output directory, not an original study or figures directory."
        )
    inputs = Inputs()
    studies = [load_study(p.resolve(), inputs) for p in args.study] + [
        load_legacy(p.resolve(), inputs) for p in args.legacy_study
    ]
    if len({s["id"] for s in studies}) != len(studies):
        parser.error(
            "Study IDs must be unique; different protocols cannot share an output identity."
        )
    out.mkdir(parents=True, exist_ok=True)
    style()
    plots, sections, all_aggregates, all_contrasts, mean_curves = [], [], [], [], []
    paired_rows, diagnostic_rows = [], []
    for study in studies:
        aggregates, contrast_rows = aggregate(study), contrasts(study)
        all_aggregates += aggregates
        all_contrasts += contrast_rows
        pictures = {}
        for relative in (False, True):
            files, rows = performance_plot(study, out, relative)
            plots += files
            mean_curves += rows
            pictures["gain" if relative else "performance"] = files[0]
        files, _ = performance_plot(study, out, slide=True)
        plots += files
        pictures["slide"] = files[0]
        files, rows = endpoint_plot(study, out)
        plots += files
        paired_rows += rows
        pictures["paired"] = files[0]
        mrpc_rows = mrpc_diagnostics(study, inputs)
        diagnostic_rows += mrpc_rows
        files = behavior_plot(study, out)
        pictures["behavior"] = files[0]
        plots += files
        files = cost_plot(study, out)
        pictures["costs"] = files[0]
        plots += files
        sections.append(section(study, aggregates, contrast_rows, pictures, mrpc_rows))
    runs = [r for s in studies for r in s["runs"]]
    trial_rows = [
        {"study": r.study, "task": r.task, "seed": r.seed, "arm": r.arm, "metric": r.metric, **p}
        for r in runs
        for p in r.points
    ]
    decisions = [d for r in runs for d in r.decisions]
    tables = {
        "runs.csv": [run_row(r) for r in runs],
        "summary.csv": all_aggregates,
        "trials.csv": trial_rows,
        "decisions.csv": decisions,
        "ablations.csv": all_contrasts,
        "mean_curves.csv": mean_curves,
        "paired_seeds.csv": paired_rows,
        "mrpc_diagnostics.csv": diagnostic_rows,
    }
    for name, rows in tables.items():
        write_csv(out / name, rows)
    snapshot = {
        "created_utc": datetime.now(UTC).isoformat(),
        "design_version": DESIGN_VERSION,
        "interpretation": "Descriptive validation analysis; no significance, test-set, or self-improvement claim.",
        "studies": [{k: v for k, v in s.items() if k != "runs"} for s in studies],
        "runs": [run_row(r) for r in runs],
        "summaries": all_aggregates,
        "contrasts": all_contrasts,
        "decisions": decisions,
        "mrpc_diagnostics": diagnostic_rows,
        "examples": [case for s in studies for case in selected_examples(s)],
        "warnings": inputs.warnings,
    }
    (out / "analysis.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    intro = (
        '<section><div class="eyebrow">V1 diagnostics/reviewer ablation · earlier design</div><h2>One harness. Two design choices. Five comparisons.</h2><p class="notice">These labels describe the original V1 design only. They do not describe or evaluate the redesigned project.</p><div class="design-grid">'
        + "".join(
            f'<div class="design" style="border-color:{SLIDE_COLORS[a]}"><strong>{escape(a if a != "random" else "Random")}</strong>{escape(label)}</div>'
            for a, label in (
                ("A", "Planner; ordinary training and validation metrics"),
                ("B", "Same planner + detailed error reports"),
                ("C", "Planner + separate reviewer; no detailed error reports"),
                ("D", "Planner + reviewer + detailed error reports"),
                ("random", "Sampled training recipes; no LLM decisions"),
            )
        )
        + "</div><p>All plots use recorded validation results. An improvement to the ML model is not evidence that the agent rewrote or improved its own policy. This study measures the effects of fixed agent designs.</p></section>"
    )
    warnings = (
        "<section><h2>Data coverage and provenance notes</h2>"
        + (
            "".join(f'<p class="notice">{escape(w)}</p>' for w in inputs.warnings)
            if inputs.warnings
            else "<p>No input consistency warnings were recorded.</p>"
        )
        + "<p>The report reads copied files only. Every input it uses is SHA-256 hashed in <code>provenance.json</code>. Original logits, checkpoints and run records are not modified. Legacy tables are derived data and are labeled separately.</p><p>Invalid recipe repair events count model responses that required correction; rejected-attempt rates count recorded attempts. Neither is a verified rate of scientifically wrong hypotheses. Exact recipe repeats and changes are recorded in <code>decisions.csv</code>. Reviewer claims are not used to grade outcomes.</p><p>MRPC uses positive-class F1. Read accuracy and macro-F1 alongside it in the exported best-model metrics when available; a high F1 alone can conceal poor non-paraphrase recognition.</p></section>"
    )
    nav = (
        "<nav>"
        + "".join(f'<a href="#{slug(s["id"])}">{escape(s["id"])}</a>' for s in studies)
        + "</nav>"
    )
    document = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'"><title>Agent design · measured results</title><style>{CSS}</style></head><body><header><div class="eyebrow">CS329Z · Engineering AI Agents</div><h1>Which agent design makes<br>better use of the experiment budget?</h1><p>Measured model performance, resource use, and the decisions behind the curves. Completed and unfinished runs remain visible; separate protocols remain separate.</p></header><main>{nav}{intro}{"".join(sections)}{warnings}<footer>Generated {escape(snapshot["created_utc"])} · self-contained HTML, no network requests · PNG/PDF figures and CSV/JSON data accompany this file.</footer></main></body></html>'
    (out / "report.html").write_text(document, encoding="utf-8")
    outputs = [out / name for name in [*tables, "analysis.json", "report.html"]] + plots
    provenance = {
        "design_version": DESIGN_VERSION,
        "created_utc": snapshot["created_utc"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": inputs.hashes,
        "outputs_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs
        },
        "method": {
            "score": "maximum final-epoch validation score among completed candidates available at the stated compute",
            "baseline": "first completed trial; subtracted from charged time and gain plot only",
            "diagnostics": "included in cumulative time before the next scored attempt; final overhead retained",
            "completed_run_carry": "hold measured best through declared additional budget; no new score extrapolated",
            "partial_run_censoring": "end at recorded charged compute; unrecorded in-flight work excluded",
            "spread": "sample SD, shown only as a curve band when at least three observed seeds",
            "legacy": "exported tables, not raw-run revalidation",
            "test_scores_used": False,
        },
        "warnings": inputs.warnings,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(out / "report.html"),
                "studies": [s["id"] for s in studies],
                "completed_runs": sum(r.status == "completed" for r in runs),
                "expected_runs": sum(s["expected"] or 0 for s in studies),
                "studies_without_scope_metadata": sum(s["expected"] is None for s in studies),
                "warnings": len(inputs.warnings),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
