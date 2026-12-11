"""Inspect V3 study receipts, without writing files, acquiring locks, using a GPU, or making API calls.

python scripts/v3_audit.py --study STUDY
python scripts/v3_audit.py --study STUDY --final
python scripts/v3_audit.py --study LOCAL_BACKUP --final --map-path /home=/local/archive/home
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from verify_research_pilot_outputs_20261119 import (
    ERRORS,
    close,
    digest,
    local_path,
    metrics_from_outputs,
    prepared_labels,
    read_json,
    require,
    sha256,
)

VERSION = "v3-plan-screen"


def last_saved_operation(folder):
    """Return outstanding receipts, without inferring that a process is alive."""
    outstanding = []
    for request in sorted(folder.glob("round-*/candidate-*/*-request.json")):
        stage_dir = request.parent / request.name.removesuffix("-request.json")
        if (stage_dir / "result.json").exists():
            continue
        curve = stage_dir / "learning_curve.json"
        rows = read_json(curve) if curve.is_file() else []
        record = read_json(request)
        newest = curve if rows else request
        outstanding.append(
            {
                "candidate": record["candidate_id"],
                "stage": record["stage"],
                "epoch_saved": rows[-1]["epoch"] if rows else 0,
                "stage_end_epoch": record["epoch"],
                "updated_seconds_ago": round(max(0, time.time() - newest.stat().st_mtime)),
            }
        )
    return outstanding


def planning_progress(base):
    waiting = []
    for request in sorted(base.glob("round-*/request-*.json")):
        response = request.with_name(request.name.replace("request-", "response-"))
        if not response.exists():
            waiting.append(str(request.relative_to(base)))
        elif read_json(response).get("status") == "paused":
            waiting.append(str(response.relative_to(base)))
    return {
        "accepted_rounds": len(list(base.glob("round-*/accepted.json"))),
        "requests_awaiting_settlement_or_paused": waiting,
    }


def progress(study, proto):
    counts, ongoing, finished, pending = Counter(), [], [], []
    fixed_plans = {}
    for task in proto["tasks"]:
        for seed in proto["seeds"]:
            group = Path(task) / f"seed-{seed}"
            fixed = study / "plans" / group
            if fixed.exists():
                fixed_plans[str(group)] = planning_progress(fixed)
            for arm in proto["arms"]:
                key = str(group / arm)
                folder = study / "runs" / key
                receipt = folder / "summary.json"
                if not receipt.exists():
                    counts["no_run_summary"] += 1
                    pending.append(key)
                    continue
                rec = read_json(receipt)
                segments = rec["segments"]
                last = segments[-1]
                item = {
                    "run": key,
                    "segments_after_baseline": len(segments) - 1,
                    "charged_seconds": round(last["cumulative_seconds"], 2),
                    "best_score": last["best_score_so_far"],
                }
                if rec["completed"]:
                    counts["finished"] += 1
                    finished.append({**item, "reason": rec["stop_reason"]})
                else:
                    counts["unfinished"] += 1
                    ongoing.append(
                        {
                            **item,
                            "outstanding_stages": last_saved_operation(folder),
                            "adaptive_planning": planning_progress(folder / "planning"),
                        }
                    )
    return {
        "counts": dict(counts),
        "unfinished": ongoing,
        "fixed_planning": fixed_plans,
        "finished": finished,
        "without_summary": pending,
    }


def relocated(path, mapping):
    p = Path(path)
    for old, new in mapping:
        if p.is_relative_to(old):
            return new / p.relative_to(old)
    return p


@lru_cache(maxsize=16)
def reference(prepared, task_file):
    task = read_json(task_file)
    require(prepared.name == "prepared", "Expected a prepared data directory.")
    labels, ids, _ = prepared_labels(prepared.parent, task)
    manifest = read_json(prepared / "manifest.json")
    val = "validation.jsonl" if task["adapter"] == "text_classification" else "validation.npz"
    require(
        sha256(prepared / val) == manifest["artifact_hashes"][val],
        "Validation split hash mismatch.",
    )
    return labels, ids, task["dataset"]["num_classes"]


@lru_cache(maxsize=16)
def baseline_validation(source, prepared, task_file, baseline_hash, metric):
    require(
        sha256(source / "baseline.json") == baseline_hash, "Baseline receipt differs from protocol."
    )
    original = read_json(source / "baseline.json")
    directory = source / "trial-0000"
    horizon = read_json(directory / "recipe.json")["epochs"]
    result = original["result"]
    output = directory / "validation_outputs.npz"
    require(
        sha256(output) == result["artifact_hashes"][output.name],
        "Baseline validation logits changed.",
    )
    scores, _ = metrics_from_outputs(output, *reference(prepared, task_file), horizon)
    close(scores[metric], result["metrics"][metric], "baseline raw score")
    return scores[metric], result["compute_seconds"]


def verify_plans(study, run, group, arm, cfg, segments):
    fixed = study / "plans" / group
    plans = {}
    local = sorted(run.glob("round-*/plan.json"))
    shared = list(range(1, cfg["rounds"] + 1)) if arm in "AC" else [1]
    for idx in shared:
        directory = fixed / f"round-{idx:04d}"
        require(
            not read_json(directory / "context.json")["measured_segments_after_baseline"],
            f"Baseline-only plan received feedback in round {idx}.",
        )
        require((directory / "accepted.json").is_file(), f"Missing fixed plan round {idx}.")
    for pl in local:
        rnd = int(pl.parent.name.removeprefix("round-"))
        folder = (fixed if arm in "AC" or rnd == 1 else run / "planning") / pl.parent.name
        batch = read_json(pl)
        require(
            batch == read_json(folder / "accepted.json"),
            f"Executed plan differs from accepted {pl}.",
        )
        context = read_json(folder / "context.json")
        observed = context["measured_segments_after_baseline"]
        if arm in "BD" and rnd > 1:
            expected = [s for s in segments if 0 < s["round"] < rnd]
            require(len(observed) == len(expected), f"Wrong adaptive feedback count {folder}.")
            for a, b in zip(observed, expected, strict=True):
                require(
                    all(k in b and b[k] == v for k, v in a.items())
                    and {"candidate_id", "stage", "score", "cumulative_seconds"} <= set(a),
                    f"Adaptive feedback differs from prior measurements {folder}.",
                )
        else:
            require(observed == [], f"Unexpected feedback in frozen plan {folder}.")
        candidates = batch["candidates"]
        require(len(candidates) == cfg["round_size"], f"Wrong round size at {pl}.")
        for i, c in enumerate(candidates, 1):
            require(
                digest(c["recipe"]) == c["recipe_hash"], f"Invalid candidate recipe hash at {pl}."
            )
            plans[rnd, i] = c["recipe_hash"]
    return plans


def audit_run(study, proto, task, seed, arm, mapping):
    cfg = proto["tasks"][task]
    group = Path(task) / f"seed-{seed}"
    folder = study / "runs" / group / arm
    d, m = read_json(folder / "summary.json"), read_json(folder / "manifest.json")
    identity = {
        "design_version": VERSION,
        "study_id": proto["study_id"],
        "arm": arm,
        "seed": seed,
        "task": task,
        "protocol_hash": digest(proto),
    }
    require(all(d[k] == m[k] == v for k, v in identity.items()), "Run/manifest identity mismatch.")
    require(
        d["completed"] and d["stop_reason"] in ("plan_exhausted", "compute_budget"),
        "Run incomplete.",
    )
    task_path = folder / "task.json"
    task_def = read_json(task_path)
    require(
        digest(task_def) == m["task_hash"] and d["metric"] == task_def["metric"], "Mismatched task."
    )
    budget = d["budget_seconds"]
    require(budget == cfg["budget_seconds"], "Run budget differs from protocol.")
    devices = m["environment"]["hardware"]["cuda_devices"]
    require(len(devices) == 1 and "L4" in devices[0]["name"], "Expected exactly one visible L4.")
    orig = relocated(m["baseline_dir"], mapping)
    prepared = relocated(m["prepared_dir"], mapping)
    baseline_hash = cfg["baseline_sha256"][str(seed)]
    require(
        m["baseline_receipt"] == baseline_hash, "Manifest baseline identity differs from protocol."
    )
    metric = d["metric"]
    best, original_cost = baseline_validation(
        orig, prepared, orig / "trial-0000" / "task.json", baseline_hash, metric
    )
    close(best, d["baseline_score"], "adopted baseline")
    rows = d["segments"]
    first = rows[0]
    require(
        first["stage"] == "baseline"
        and first["round"] == 0
        and first["status"] == "completed"
        and first["charged_seconds"] == first["cumulative_seconds"] == 0
        and first["full_score_eligible"] is True,
        "Invalid initial shared baseline.",
    )
    close(best, first["score"], "initial score")
    close(best, first["best_score_so_far"], "initial incumbent")
    close(original_cost, first["original_baseline_seconds"], "adopted cost")
    plans = verify_plans(study, folder, group, arm, cfg, rows)
    source_reference = reference(prepared, orig / "trial-0000" / "task.json")
    scores, seen, by_round, promotions = {}, set(), {}, {}
    count, seconds = 0, 0.0
    allowed = ("full",) if arm in "AB" else ("screen", "promotion")
    for s in rows[1:]:
        stage = s["stage"]
        require(stage in allowed, f"{arm} cannot {stage}.")
        match = re.fullmatch(r"r([0-9]{4})-c([0-9]{3})", s["candidate_id"])
        require(match, "Malformed candidate ID.")
        rnd, idx = map(int, match.groups())
        require(
            rnd == s["round"] and plans[rnd, idx] == s["recipe_hash"],
            "Candidate differs from plan.",
        )
        path = local_path(folder, s["artifact_dir"])
        require(
            path == folder.resolve() / f"round-{rnd:04d}" / f"candidate-{idx:03d}" / stage,
            "Candidate receipt points to another stage.",
        )
        require((rnd, idx, stage) not in seen, "Duplicate charged candidate stage.")
        seen.add((rnd, idx, stage))
        receipt = read_json(path / "result.json")
        require(s["status"] == receipt["status"], "Candidate status mismatch.")
        require(
            digest(read_json(path / "recipe.json")) == s["recipe_hash"],
            "Candidate recipe mismatch.",
        )
        require(
            digest(read_json(path / "task.json")) == m["task_hash"], "Candidate task hash mismatch."
        )
        close(receipt["compute_seconds"], s["charged_seconds"], "stage compute")
        require(s["charged_seconds"] >= 0, "Negative compute.")
        seconds += s["charged_seconds"]
        close(seconds, s["cumulative_seconds"], "cumulative compute")
        valid = receipt["status"] in ("screened", "completed")
        eligible = valid and stage != "screen" and seconds <= budget
        require(eligible == s["full_score_eligible"], "Raw selection eligibility mismatch.")
        if stage == "promotion":
            require(
                rnd not in promotions and (rnd, idx, "screen") in seen,
                "Promotion lineage mismatch.",
            )
            require(idx in by_round.get(rnd, {}), "Unscreened promotion.")
            promotions[rnd] = idx
        if valid:
            require(
                (receipt["status"] == "screened") == (stage == "screen"),
                "Wrong success status for stage.",
            )
            horizon = cfg["screen_epochs" if stage == "screen" else "full_epochs"]
            output = path / "validation_outputs.npz"
            require(
                sha256(output) == receipt["artifact_hashes"][output.name],
                "Raw logits hash mismatch.",
            )
            numerical, _ = metrics_from_outputs(output, *source_reference, horizon)
            score = numerical[metric]
            close(score, s["score"], "raw stage score")
            close(score, receipt["metrics"][metric], "raw receipt score")
            curve = read_json(path / "learning_curve.json")
            require(
                len(curve) == horizon and curve[-1]["epoch"] == horizon, "Wrong reported epoch."
            )
            close(score, curve[-1][metric], "final epoch metric")
            if stage == "promotion":
                stage_data = read_json(path / "stage.json")
                screen = path.parent / "screen"
                require(
                    stage_data["start_epoch_completed"] == cfg["screen_epochs"]
                    and stage_data["screen_receipt_sha256"] == sha256(screen / "result.json"),
                    "Checkpoint promotion did not name its screen receipt.",
                )
                require(
                    curve[: cfg["screen_epochs"]] == read_json(screen / "learning_curve.json"),
                    "Promotion learning curve lost or changed its screening prefix.",
                )
            if stage == "screen":
                by_round.setdefault(rnd, {})[idx] = score
            if eligible:
                best = max(best, score)
            scores[f"{s['candidate_id']}/{stage}"] = score
            count += 1
        close(best, s["best_score_so_far"], "best eligible score at this point")
    for rnd, idx in promotions.items():
        winners = by_round[rnd]
        picked = max(winners, key=lambda k: (winners[k], -k))
        p = read_json(folder / f"round-{rnd:04d}" / "promotion.json")
        require(
            idx == picked == p["index"]
            and p["candidate_hash"] == plans[rnd, picked]
            and p["metric"] == metric,
            "Wrong promoted screen.",
        )
        close(winners[picked], p["score"], "promoted screening score")
    require(
        len(promotions) == len(list(folder.glob("round-*/promotion.json"))),
        "Incomplete promotions.",
    )
    require(
        (seconds >= budget) == (d["stop_reason"] == "compute_budget"),
        "Stop reason and budget disagree.",
    )
    return {
        "stage_scores_recomputed": count,
        "promotions_verified": len(promotions),
        "baseline_score": d["baseline_score"],
        "best_score_at_budget": best,
        "charged_seconds": seconds,
        "checked_round_plans": len({i for i, _ in plans}),
        "scores": scores,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument(
        "--final",
        action="store_true",
        help="Require all declared runs to be finished and audit raw receipts.",
    )
    p.add_argument("--run", metavar="TASK/seed-N/ARM", help="Audit one completed search.")
    p.add_argument(
        "--map-path",
        action="append",
        default=[],
        metavar="ORIGINAL=LOCAL",
        help="Lookup path for archived external baseline and prepared data directories.",
    )
    a = p.parse_args(argv)
    mapping = []
    for pair in a.map_path:
        old, sep, new = pair.partition("=")
        if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():
            p.error("--map-path expects two absolute directory paths.")
        mapping.append((Path(old), Path(new)))
    mapping.sort(key=lambda pair: len(pair[0].parts), reverse=True)
    protocol = read_json(a.study / "protocol.json")
    require(protocol["design_version"] == VERSION, "Wrong protocol design.")
    report = {
        "study": protocol["study_id"],
        "protocol_hash": digest(protocol),
        "snapshot_unix_seconds": time.time(),
    }
    if not a.run:
        report["status"] = progress(a.study, protocol)
    if a.final and a.run:
        p.error("Choose --run or --final.")
    if a.final or a.run:
        errors, checks = {}, {}
        keys = {f"{task}/seed-{seed}/{arm}" for task in protocol["tasks"]
                for seed in protocol["seeds"] for arm in protocol["arms"]}
        if a.run and a.run not in keys:
            p.error("--run must name a declared task, seed and arm.")
        for task in protocol["tasks"]:
            for seed in protocol["seeds"]:
                for arm in protocol["arms"]:
                    key = f"{task}/seed-{seed}/{arm}"
                    if a.run and key != a.run:
                        continue
                    try:
                        checks[key] = audit_run(a.study, protocol, task, seed, arm, mapping)
                    except ERRORS as e:
                        errors[key] = f"{type(e).__name__}: {e}"
        report.update(audit_passed=not errors, checks=checks, errors=errors)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return int(bool(a.final or a.run) and not report["audit_passed"])


if __name__ == "__main__":
    sys.exit(main())
