"""Frozen plans versus feedback, crossed with full runs versus checkpoint screening."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field

from .agents import BackendError, BudgetExceeded, ProviderUnavailable
from .baselines import training_identity
from .cli import load_task
from .context import public_task
from .research_agents import ResearchBackend
from .research_budget import PRICING, ResearchBudget
from .research_runner import _lock
from .schemas import Recipe, StrictModel, TrialResult, Usage, digest
from .storage import environment, now, read_json, write_json
from .study import load_api_key
from .tasks.mlp import file_hash, run_trial
from .tasks.registry import INACTIVE_FIELDS, prepare_task, validate_recipe

VERSION = "v3-plan-screen"
RULES = """Design exactly one ordered batch of ML experiments of the requested size. Each entry
gives a short hypothesis and a JSON dictionary of changes relative to base_recipe. The code
merges those changes onto base_recipe independently for each entry. Omitted values inherit
from base_recipe, NOT from the preceding candidate. Do not supply epochs: all candidates
use the fixed full horizon. Propose distinct, feasible, useful experiments within the
declared bounds. A candidate is one model with one training configuration. Consider model
capacity, data, optimization and regularization where relevant. Use the actual available
evidence and measured runtime. Keep each trial within its allowed time and parameter
budget. If the evidence is baseline only, plan from it; if later results are provided,
use them. Only the runner can train, screen or promote candidates. Never propose a
configuration already listed in previous_configurations. Return exact typed JSON."""


class StudyBudget(ResearchBudget):
    price_card: ClassVar[dict] = {
        **PRICING,
        "version": "openrouter-luna-endpoint-upper-bound-20261123",
        "input_usd_per_million_tokens": 0.20,
        "output_usd_per_million_tokens": 1.00,
    }


class Candidate(StrictModel):
    hypothesis: str = Field(min_length=1)
    changes: dict[str, Any]


class Batch(StrictModel):
    candidates: list[Candidate] = Field(min_length=1)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@contextmanager
def shared_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def frozen(path, data):
    if path.exists():
        check(digest(read_json(path)) == digest(data), f"Frozen record differs: {path}")
    else:
        write_json(path, data)


def resolve(base, value, seed):
    return (base / value.format(seed=seed)).resolve()


def normalized_candidate(entry, task, cfg, seen):
    editable = set(cfg.get("allowed_changes", Recipe.model_fields)) - (
        INACTIVE_FIELDS[task.adapter] | {"epochs"}
    )
    check(
        set(entry.changes) <= editable,
        f"Unsupported fields: {sorted(set(entry.changes) - editable)}",
    )
    data = {
        **task.initial_recipe.model_dump(mode="json"),
        "epochs": cfg["full_epochs"],
        **entry.changes,
    }
    recipe = Recipe.model_validate(data, strict=True)
    validate_recipe(task, recipe)
    for field, (lower, upper) in cfg.get("bounds", {}).items():
        value = getattr(recipe, field)
        check(
            isinstance(value, (float, int)) and lower <= value <= upper,
            f"{field} must fall inside [{lower}, {upper}].",
        )
    key = digest(recipe)
    check(key not in seen, "Configuration duplicates a previous experiment or candidate.")
    seen.add(key)
    return {
        "hypothesis": entry.hypothesis,
        "recipe": recipe.model_dump(mode="json"),
        "recipe_hash": key,
    }


def baseline_receipt(task, spec, source):
    receipt_path = source / "baseline.json"
    expected = spec["baseline_sha256"]
    if isinstance(expected, dict):
        expected = expected[str(task.seed)]
    check(file_hash(receipt_path) == expected, "Baseline receipt hash differs from protocol.")
    receipt = read_json(receipt_path)
    check(
        receipt["kind"] == "shared_baseline"
        and receipt["result"]["status"] == "completed"
        and receipt["training_identity"] == training_identity(task)
        and receipt["metric"] == task.metric
        and receipt["seed"] == task.seed,
        "Baseline training identity, metric, seed or status mismatch.",
    )
    return receipt


def verify_inputs(task, spec, source, prepared):
    receipt = baseline_receipt(task, spec, source)
    check(receipt["result"]["artifact_hashes"], "Missing baseline artifact hashes.")
    for name, expected in receipt["result"]["artifact_hashes"].items():
        relative = Path(name)
        check(
            not relative.is_absolute() and ".." not in relative.parts,
            "Unsafe baseline artifact path.",
        )
        check(
            file_hash(source / "trial-0000" / relative) == expected,
            f"Baseline artifact hash mismatch: {name}",
        )
    manifest = prepare_task(task, prepared)
    for key in ("starting_model_hash", "dataset_hash"):
        check(manifest[key] == receipt[key], f"V3 preparation differs from baseline: {key}")
    return receipt


def check_spec(task, cfg):
    check(
        task.device == "cuda"
        and task.protocol_status == "ready"
        and task.recipe_policy == "constraints",
        "V3 needs a ready CUDA constraints task.",
    )
    for name in ("round_size", "rounds", "full_epochs", "screen_epochs"):
        check(type(cfg[name]) is int and cfg[name] > 0, f"Invalid {name}.")
    check(
        cfg["round_size"] >= 2 and cfg["rounds"] >= 2,
        "Screening and adaptation require at least two candidates and two rounds.",
    )
    check(
        1 <= cfg["screen_epochs"] < cfg["full_epochs"] <= task.limits.max_epochs,
        "Screening cutoff and full horizon must fit the task's limits.",
    )
    for name in ("budget_seconds", "timeout_seconds"):
        check(math.isfinite(cfg[name]) and cfg[name] > 0, f"Invalid {name}.")
    fields = set(Recipe.model_fields) - INACTIVE_FIELDS[task.adapter] - {"epochs"}
    allowed = cfg.get("allowed_changes")
    if allowed is not None:
        check(
            isinstance(allowed, list) and allowed and set(allowed) <= fields,
            "allowed_changes must name editable fields, without numerical menus.",
        )
    check(
        set(cfg.get("bounds", {})) <= (set(allowed) if allowed else fields),
        "Bounds name an unavailable field.",
    )
    for lower, upper in cfg.get("bounds", {}).values():
        check(
            math.isfinite(lower) and math.isfinite(upper) and lower <= upper,
            "Invalid numerical bound.",
        )


def planner_context(task, cfg, baseline, round_id, previous, observations):
    public = public_task(task)
    public.pop("limits")
    public.pop("search_space", None)
    public.pop("stop_on_target", None)
    public.pop("target", None)
    return {
        "task": public,
        "metric_to_maximize": task.metric,
        "base_recipe": {
            **task.initial_recipe.model_dump(mode="json"),
            "epochs": cfg["full_epochs"],
        },
        "baseline": {
            "measured_recipe": task.initial_recipe.model_dump(mode="json"),
            **{key: baseline[key] for key in ("metrics", "compute_seconds", "curve_summary")},
        },
        "recipe_field_schema": Recipe.model_json_schema()["properties"],
        "round": round_id,
        "batch_size_requested": cfg["round_size"],
        "max_rounds": cfg["rounds"],
        "search_budget_seconds": cfg["budget_seconds"],
        "per_candidate_limit_seconds": min(task.limits.per_trial_seconds, cfg["timeout_seconds"]),
        "max_parameters": task.limits.max_parameters,
        "eligible_fields": sorted(
            set(cfg.get("allowed_changes", Recipe.model_fields))
            - INACTIVE_FIELDS[task.adapter]
            - {"epochs"}
        ),
        "numerical_bounds": cfg.get("bounds", {}),
        "previous_configurations": [
            {"number": i, "recipe_hash": p["recipe_hash"], "configuration": p["recipe"]}
            for i, p in enumerate(previous, 1)
        ],
        "measured_segments_after_baseline": observations,
    }


def request_batch(directory, context, task, cfg, backend, limits):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "accepted.json"
    frozen(directory / "context.json", context)
    if checkpoint.exists():
        return read_json(checkpoint)["candidates"]
    # A persisted request without a receipt may already have been billed.
    # Never issue it a second time during automatic recovery.
    previous_errors = []
    for attempt in range(3):
        request = directory / f"request-{attempt}.json"
        response = directory / f"response-{attempt}.json"
        context_with_feedback = {**context, "validation_feedback": previous_errors}
        if response.exists():
            saved = read_json(response)
            if saved["status"] == "accepted":
                frozen(checkpoint, {"candidates": saved["candidates"]})
                return saved["candidates"]
            check(
                saved["status"] == "invalid",
                f"Planning paused after provider/budget error. Inspect {response}",
            )
            previous_errors = [*previous_errors, saved["error"]]
            continue
        check(not request.exists(), f"Unsettled planning operation: {request}")
        write_json(
            request,
            {
                "timestamp": now(),
                "instructions": RULES,
                "context": context_with_feedback,
                "limits": limits.model_dump(),
                "model": PRICING["model"],
                "schema": Batch.model_json_schema(),
            },
        )
        backend.last_research_response_text = None
        backend.last_research_output = None
        before = backend.usage.model_dump()
        try:
            batch = backend._research_call(Batch, RULES, context_with_feedback, limits)
            check(
                len(batch.candidates) == cfg["round_size"],
                f"Exactly {cfg['round_size']} candidates required.",
            )
            seen = {record["recipe_hash"] for record in context["previous_configurations"]}
            seen.add(digest(task.initial_recipe))
            proposals = []
            for index, entry in enumerate(batch.candidates, 1):
                try:
                    proposals.append(normalized_candidate(entry, task, cfg, seen))
                except ValueError as error:
                    raise ValueError(f"Candidate {index}: {error}") from error
            result = {"status": "accepted", "candidates": proposals}
        except (BudgetExceeded, ProviderUnavailable) as exc:
            result = {"status": "paused", "error": str(exc)}
        except (BackendError, ValueError) as exc:
            result = {"status": "invalid", "error": str(exc)}
        result.update(
            timestamp=now(),
            raw_response=backend.last_research_response_text,
            parsed=backend.last_research_output,
            usage_before=before,
            usage_after=backend.usage.model_dump(),
        )
        write_json(response, result)
        if result["status"] == "paused":
            raise RuntimeError(f"Provider or budget paused this operation: {response}")
        if result["status"] == "accepted":
            frozen(checkpoint, {"candidates": result["candidates"]})
            return result["candidates"]
        previous_errors = [*previous_errors, result["error"]]
    raise ValueError(f"Three invalid proposals for one batch. Inspect {directory}")


def restore_backend(path, root, protocol):
    records = sorted(path.glob("round-*/response-*.json"))
    budget = StudyBudget(
        root / "api-budget.sqlite", max_usd=protocol["max_api_usd"], run_id=str(path)
    )
    backend = ResearchBackend(
        model=PRICING["model"],
        api_base="https://openrouter.ai/api/v1",
        timeout=protocol.get("api_timeout_seconds", 300),
        max_transient_retries=protocol.get("api_retries", 1),
        budget=budget,
    )
    if records:
        backend.restore_usage(Usage.model_validate(read_json(records[-1])["usage_after"]))
    return backend


def get_batch(plan_dir, root, protocol, cfg, task, baseline, round_id, previous, observations):
    with shared_lock(plan_dir / "planning.lock"):
        directory = plan_dir / f"round-{round_id:04d}"
        ctx = planner_context(task, cfg, baseline, round_id, previous, observations)
        accepted = directory / "accepted.json"
        if accepted.exists():
            frozen(directory / "context.json", ctx)
            return read_json(accepted)["candidates"]
        backend = restore_backend(plan_dir, root, protocol)
        limits = task.limits.model_copy(
            update={
                "max_api_calls": protocol.get("max_api_calls_per_planner", 80),
                "max_context_chars": protocol.get("max_context_chars", 200000),
                "max_output_tokens": protocol.get("max_output_tokens", 16000),
            }
        )
        return request_batch(directory, ctx, task, cfg, backend, limits)


def segment_row(tid, r, stage, result, total_before, previous_best, budget, metric):
    total = total_before + result.compute_seconds
    score = result.metrics.get(metric)
    eligible = (
        stage in {"baseline", "full", "promotion"}
        and result.status == "completed"
        and score is not None
        and total <= budget
    )
    return {
        "candidate_id": tid,
        "round": r,
        "stage": stage,
        "status": result.status,
        "charged_seconds": result.compute_seconds,
        "cumulative_seconds": total,
        "score": score,
        "full_score_eligible": eligible,
        "best_score_so_far": (max(previous_best, score) if eligible else previous_best),
        "error": result.error,
        "curve_summary": result.curve_summary,
    }


def perform_stage(task, cfg, run_dir, prepared, summary, index, round_id, candidate, stage):
    tid = f"r{round_id:04d}-c{index:03d}"
    location = run_dir / f"round-{round_id:04d}" / f"candidate-{index:03d}" / stage
    remaining = cfg["budget_seconds"] - summary["segments"][-1]["cumulative_seconds"]
    if remaining <= 0:
        return None
    recipe = Recipe.model_validate(candidate["recipe"])
    segment_spec = {
        "candidate_id": tid,
        "stage": stage,
        "recipe_hash": digest(recipe),
        "round": round_id,
        "epoch": cfg["screen_epochs"] if stage == "screen" else recipe.epochs,
        "remaining_seconds": remaining,
        "timeout_seconds": cfg["timeout_seconds"],
        "budget_policy": "promotion shares per-candidate cap with its screen",
    }
    frozen(location.parent / f"{stage}-request.json", segment_spec)
    if (location / "result.json").exists():
        check(
            digest(read_json(location / "recipe.json")) == digest(recipe),
            f"Cannot adopt a different recipe: {location}",
        )
        check(
            digest(read_json(location / "task.json")) == digest(task),
            f"Cannot adopt a different task: {location}",
        )
        result = TrialResult.model_validate(read_json(location / "result.json"))
    else:
        check(not location.exists(), f"Unsettled GPU operation; preserve artifacts at {location}")
        timeout = min(remaining, cfg["timeout_seconds"])
        screen_dir = location.parent / "screen" if stage == "promotion" else None
        if screen_dir is not None:
            screen_cost = read_json(screen_dir / "result.json")["compute_seconds"]
            timeout = min(timeout, max(0.0, cfg["timeout_seconds"] - screen_cost))
        if timeout <= 0:
            location.mkdir()
            write_json(location / "recipe.json", recipe)
            write_json(location / "task.json", task)
            result = TrialResult(
                status="timeout",
                compute_seconds=0,
                error="Screen consumed the per-candidate allowance.",
            )
            write_json(location / "result.json", result)
        else:
            result = run_trial(
                task,
                recipe,
                prepared,
                location,
                timeout,
                stop_after_epoch=segment_spec["epoch"],
                resume_from=screen_dir,
            )
    prior = summary["segments"][-1]
    row = segment_row(
        tid,
        round_id,
        stage,
        result,
        prior["cumulative_seconds"],
        prior["best_score_so_far"],
        cfg["budget_seconds"],
        task.metric,
    )
    row.update(
        recipe_hash=digest(recipe),
        artifact_dir=str(location.relative_to(run_dir)),
        hypothesis=candidate["hypothesis"],
    )
    summary["segments"].append(row)
    write_json(run_dir / "summary.json", summary)
    return row


def prime(fixed, root, protocol, cfg, task, baseline, rounds):
    previous, plans = [], []
    for r in range(1, rounds + 1):
        batch = get_batch(fixed, root, protocol, cfg, task, baseline, r, previous, [])
        plans.append(batch)
        previous.extend(batch)
    return plans


def run(args):
    protocol_path, root = args.protocol.resolve(), args.out.resolve()
    protocol = read_json(protocol_path)
    cfg = protocol["tasks"][args.task]
    check(args.seed in protocol["seeds"], "Seed outside study protocol.")
    task_file = resolve(protocol_path.parent, cfg["task_spec"], args.seed)
    source = resolve(protocol_path.parent, cfg["baseline_dir"], args.seed)
    prepared = (
        resolve(protocol_path.parent, cfg["prepared_dir"], args.seed)
        if cfg.get("prepared_dir")
        else source / "prepared"
    )
    task = load_task(task_file)
    check((task.task_id, task.seed) == (args.task, args.seed), "Task/seed mismatch.")
    check_spec(task, cfg)
    if not args.execute:
        return {
            "status": "preview",
            "task": args.task,
            "seed": args.seed,
            "arm": args.arm,
            "rounds": cfg["rounds"],
            "round_size": cfg["round_size"],
            "budget_seconds": cfg["budget_seconds"],
            "gpu": args.gpu,
        }
    check(
        sys.platform == "linux" and protocol["status"] == "approved",
        "Execution requires an approved study on the Linux GPU VM.",
    )
    check(protocol.get("design_version", VERSION) == VERSION, "Wrong study design.")
    check(protocol.get("model", PRICING["model"]) == PRICING["model"], "V3 requires Luna.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.plan_only else str(args.gpu)
    if args.env_file:
        os.environ.update(load_api_key(args.env_file))
    env = environment()
    group = Path(args.task) / f"seed-{args.seed}"
    fixed = root / "plans" / group
    run_dir = root / "runs" / group / args.arm
    with shared_lock(root / "locks" / "protocol.lock"):
        frozen(root / "protocol.json", protocol)
        frozen(
            root / "implementation.json",
            {"sources": env["source_hashes"], "packages": env["packages"], "python": env["python"]},
        )
    if args.plan_only:
        receipt = baseline_receipt(task, cfg, source)
        rounds = cfg["rounds"] if args.arm in "AC" else 1
        prime(fixed, root, protocol, cfg, task, receipt["result"], rounds)
        return {"status": "plan_ready", "rounds": rounds, "task": args.task, "seed": args.seed}
    devices = env["hardware"]["cuda_devices"]
    check(len(devices) == 1 and "L4" in devices[0]["name"], "Expose exactly one NVIDIA L4 GPU.")
    with (
        _lock(root / "locks" / f"gpu-{args.gpu}.lock"),
        _lock(root / "locks" / f"{args.task}-{args.seed}-{args.arm}.lock"),
    ):
        path = run_dir / "summary.json"
        if path.exists() and read_json(path)["completed"]:
            return read_json(path)
        receipt = verify_inputs(task, cfg, source, prepared)
        baseline = TrialResult.model_validate(receipt["result"])
        frozen(
            run_dir / "manifest.json",
            {
                "design_version": VERSION,
                "study_id": protocol["study_id"],
                "protocol_hash": digest(protocol),
                "task": args.task,
                "seed": args.seed,
                "arm": args.arm,
                "task_hash": digest(task),
                "baseline_dir": str(source),
                "prepared_dir": str(prepared),
                "baseline_receipt": file_hash(source / "baseline.json"),
                "baseline_training_fingerprint": receipt["training_fingerprint"],
                "dataset_hash": receipt["dataset_hash"],
                "starting_model_hash": receipt["starting_model_hash"],
                "environment": env,
                "physical_gpu": args.gpu,
            },
        )
        frozen(run_dir / "task.json", task.model_dump(mode="json"))
        # Restore deterministically from atomic operation receipts. The summary is a
        # projection; no partial stage is silently rerun or charged twice.
        adopted = baseline.model_copy(update={"compute_seconds": 0.0})
        row = segment_row(
            "baseline",
            0,
            "baseline",
            adopted,
            0,
            baseline.metrics[task.metric],
            cfg["budget_seconds"],
            task.metric,
        )
        row["original_baseline_seconds"] = baseline.compute_seconds
        summary = {
            "study_id": protocol["study_id"],
            "design_version": VERSION,
            "protocol_hash": digest(protocol),
            "task": args.task,
            "seed": args.seed,
            "arm": args.arm,
            "metric": task.metric,
            "budget_seconds": cfg["budget_seconds"],
            "baseline_score": baseline.metrics[task.metric],
            "segments": [row],
            "completed": False,
            "stop_reason": None,
        }
        if not path.exists():
            write_json(path, summary)
        fixed_arm = args.arm in "AC"
        screening = args.arm in "CD"
        # A/C seal every batch before running any candidate. B/D read only the same
        # first batch and cannot inspect the unexecuted fixed-plan future.
        plans = prime(
            fixed, root, protocol, cfg, task, receipt["result"], cfg["rounds"] if fixed_arm else 1
        )
        previous = []
        reason = "plan_exhausted"
        for r in range(1, cfg["rounds"] + 1):
            if summary["segments"][-1]["cumulative_seconds"] >= cfg["budget_seconds"]:
                reason = "compute_budget"
                break
            if r <= len(plans):
                batch = plans[r - 1]
            else:
                observations = [
                    {
                        k: row[k]
                        for k in (
                            "candidate_id",
                            "stage",
                            "recipe_hash",
                            "status",
                            "score",
                            "charged_seconds",
                            "cumulative_seconds",
                            "curve_summary",
                            "error",
                        )
                    }
                    for row in summary["segments"][1:]
                ]
                batch = get_batch(
                    run_dir / "planning",
                    root,
                    protocol,
                    cfg,
                    task,
                    receipt["result"],
                    r,
                    previous,
                    observations,
                )
            previous.extend(batch)
            frozen(run_dir / f"round-{r:04d}" / "plan.json", {"candidates": batch})
            screens = []
            for index, candidate in enumerate(batch, 1):
                event = perform_stage(
                    task,
                    cfg,
                    run_dir,
                    prepared,
                    summary,
                    index,
                    r,
                    candidate,
                    "screen" if screening else "full",
                )
                if event is None:
                    break
                if screening and event["status"] == "screened":
                    screens.append((event["score"], index, candidate))
            if (
                screening
                and screens
                and summary["segments"][-1]["cumulative_seconds"] < cfg["budget_seconds"]
            ):
                score, index, candidate = max(screens, key=lambda entry: (entry[0], -entry[1]))
                frozen(
                    run_dir / f"round-{r:04d}" / "promotion.json",
                    {
                        "index": index,
                        "score": score,
                        "metric": task.metric,
                        "tie_rule": "first in frozen batch",
                        "candidate_hash": candidate["recipe_hash"],
                    },
                )
                perform_stage(
                    task, cfg, run_dir, prepared, summary, index, r, candidate, "promotion"
                )
        if summary["segments"][-1]["cumulative_seconds"] >= cfg["budget_seconds"]:
            reason = "compute_budget"
        summary.update(completed=True, stop_reason=reason)
        write_json(path, summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=list("ABCD"), required=True)
    parser.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Prime the frozen baseline-only plan via Luna without GPU training.",
    )
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({key: value for key, value in result.items() if key != "segments"}))


if __name__ == "__main__":
    main()
