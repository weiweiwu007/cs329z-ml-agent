"""Preview by default. Only an explicit, hash-bound approval can enable two extra requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROTOCOL = "3c4b8354e93b4c29a3cdcae9e048a1c1691c4f6b5a90626014f3f6211f5e18b0"
AMENDMENT = "81e1f214fcbc2cee9e78cd18e1a4c1299c444d449efd4eccfe035ce3fad66a8d"
STUDY = "v3-plan-screen-20261123"
CONTROLLER = "6b73a5b8f98c610f1faa6fef1d445321ea7b77732b4ae290ea838624c2a21e26"


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def inspect(directory):
    original = {}
    errors = []
    context = read(directory / "context.json")
    for idx in range(3):
        request = directory / f"request-{idx}.json"
        response = directory / f"response-{idx}.json"
        data, reply = read(request), read(response)
        require(
            data["context"] == {**context, "validation_feedback": errors},
            f"Original attempt {idx + 1} did not use the expected context.",
        )
        require(
            reply["status"] == "invalid"
            and isinstance(reply.get("error"), str)
            and reply["error"].strip()
            and isinstance(reply.get("raw_response"), str)
            and reply["raw_response"].strip(),
            f"Original attempt {idx + 1} is ineligible.",
        )
        require(
            reply["usage_after"]["calls"] == 1 + reply["usage_before"]["calls"],
            f"Original attempt {idx + 1} lacks a settled logical-call receipt.",
        )
        errors.append(reply["error"])
        original.update({request.name: sha(request), response.name: sha(response)})
    original["context.json"] = sha(directory / "context.json")
    known_requests = {f"{kind}-{i}.json" for i in range(5) for kind in ("request", "response")}
    for pattern in ("request-*.json", "response-*.json"):
        require(
            all(p.name in known_requests for p in directory.glob(pattern)),
            "Unexpected planner receipt number; no request sent.",
        )
    return context, errors, original


def check_approval(args):
    require(
        args.amendment is not None and sha(args.amendment) == AMENDMENT,
        "The supplied amendment text is missing or differs from the reviewed file.",
    )
    require(
        args.approval is not None
        and args.approval_sha256
        and sha(args.approval) == args.approval_sha256,
        "Approval receipt SHA mismatch.",
    )
    approval = read(args.approval)
    expected = {
        "decision": "approve",
        "scope": "all_v3_fixed_and_adaptive_batches",
        "max_requests": 5,
        "protocol_hash": PROTOCOL,
        "amendment_sha256": AMENDMENT,
        "script_sha256": sha(Path(__file__)),
    }
    require(
        all(approval.get(k) == v for k, v in expected.items()),
        "Approval must explicitly authorize this procedure, protocol and universal scope.",
    )
    for key in ("verbatim_user_approval", "source_message", "approved_at"):
        text = approval.get(key)
        require(
            isinstance(text, str)
            and text.strip()
            and not any(
                marker in text.lower() for marker in ("<fill", "todo", "<insert", "pending")
            ),
            f"Fill the actual {key} from the explicit user approval.",
        )
    approved_at = datetime.fromisoformat(approval["approved_at"])
    require(approved_at.utcoffset() is not None, "Approval timestamp needs a timezone.")
    return approval


def inspect_context(v, root, plan_dir, args, protocol, cfg, task):
    baseline_dir = v.resolve(root, cfg["baseline_dir"], args.seed)
    receipt = v.baseline_receipt(task, cfg, baseline_dir)
    previous = []
    group = root / "runs" / args.task / f"seed-{args.seed}" / args.planner
    for r in range(1, args.round):
        path = (
            plan_dir / f"round-{r:04d}" / "accepted.json"
            if args.planner == "fixed"
            else group / f"round-{r:04d}" / "plan.json"
        )
        previous.extend(read(path)["candidates"])
    observations = []
    if args.planner != "fixed":
        state = read(group / "summary.json")
        require(
            state["protocol_hash"] == PROTOCOL and not state["completed"],
            "Adaptive arm must be nonterminal and belong to the frozen study.",
        )
        keys = (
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
        rows = state["segments"][1:]
        require(all(s["round"] < args.round for s in rows), "Adaptive round already executed.")
        observations = [{k: s[k] for k in keys} for s in rows]
    return v.planner_context(task, cfg, receipt["result"], args.round, previous, observations)


def settle(v, directory, plan_dir, root, protocol, cfg, task, context, errors, original, args):
    expected = inspect_context(v, root, plan_dir, args, protocol, cfg, task)
    require(context == expected, "Immutable planner context differs from measured provenance.")
    request0 = read(directory / "request-0.json")
    limits = task.limits.model_copy(
        update={
            "max_api_calls": protocol["max_api_calls_per_planner"],
            "max_context_chars": protocol["max_context_chars"],
            "max_output_tokens": protocol["max_output_tokens"],
        }
    )
    static = {
        "instructions": v.RULES,
        "limits": limits.model_dump(),
        "model": v.PRICING["model"],
        "schema": v.Batch.model_json_schema(),
    }
    for i in range(3):
        data = read(directory / f"request-{i}.json")
        require(
            all(data.get(k) == x for k, x in static.items()), "Original model/schema/limits differ."
        )
    ledger = root / "api-budget.sqlite"
    require(ledger.is_file(), "Missing original shared ledger.")
    with sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True) as db:
        unresolved = db.execute(
            "SELECT COUNT(*) FROM requests WHERE (run_id=? AND status IN ('pending','uncertain')) "
            "OR status='over_bound'",
            (str(plan_dir),),
        ).fetchone()[0]
        existing = db.execute(
            "SELECT COUNT(*) FROM requests WHERE run_id=?", (str(plan_dir),)
        ).fetchone()[0]
    require(
        not unresolved and existing >= 3, "Ledger unresolved or original planner ledger missing."
    )
    evidence = {
        "amendment_sha256": AMENDMENT,
        "approval_sha256": args.approval_sha256,
        "script_sha256": sha(Path(__file__)),
        "protocol_hash": PROTOCOL,
        "original": original,
    }
    v.frozen(directory / "five-request-amendment.json", evidence)
    accepted = directory / "accepted.json"
    for idx in (3, 4):
        request = directory / f"request-{idx}.json"
        response = directory / f"response-{idx}.json"
        updated = {**context, "validation_feedback": errors}
        if response.exists():
            require(
                request.exists() and read(request)["context"] == updated,
                "Extra response has a missing or mismatched request.",
            )
            saved = read(response)
        else:
            require(
                not request.exists() and not accepted.exists(),
                "Unsettled call or existing acceptance. Never issue another request.",
            )
            # The same backend and ledger restore usage from every prior immutable response.
            backend = v.restore_backend(plan_dir, root, protocol)
            v.write_json(request, {**request0, "timestamp": v.now(), "context": updated})
            before = backend.usage.model_dump()
            try:
                batch = backend._research_call(v.Batch, v.RULES, updated, limits)
                v.check(
                    len(batch.candidates) == cfg["round_size"],
                    f"Exactly {cfg['round_size']} candidates required.",
                )
                seen = {rec["recipe_hash"] for rec in context["previous_configurations"]}
                seen.add(v.digest(task.initial_recipe))
                proposals = []
                for number, entry in enumerate(batch.candidates, 1):
                    try:
                        proposals.append(v.normalized_candidate(entry, task, cfg, seen))
                    except ValueError as exc:
                        raise ValueError(f"Candidate {number}: {exc}") from exc
                saved = {"status": "accepted", "candidates": proposals}
            except (v.BudgetExceeded, v.ProviderUnavailable) as exc:
                saved = {"status": "paused", "error": str(exc)}
            except (v.BackendError, ValueError) as exc:
                saved = {"status": "invalid", "error": str(exc)}
            saved.update(
                timestamp=v.now(),
                raw_response=backend.last_research_response_text,
                parsed=backend.last_research_output,
                usage_before=before,
                usage_after=backend.usage.model_dump(),
            )
            v.write_json(response, saved)
        if saved["status"] == "accepted":
            v.frozen(accepted, {"candidates": saved["candidates"]})
            return {"status": "accepted", "attempt": idx + 1, "directory": str(directory)}
        require(
            saved["status"] == "invalid" and saved.get("raw_response"),
            f"Extra request {idx + 1} failed without a validly settled rejection. Preserve receipts.",
        )
        errors = [*errors, saved["error"]]
    return {"status": "five_invalid_halt", "directory": str(directory)}


def run(args):
    root = args.study.resolve()
    protocol = read(root / "protocol.json")
    require(
        digest(protocol) == PROTOCOL
        and protocol.get("study_id") == STUDY
        and protocol["status"] == "approved",
        "Study protocol hash or identity differs.",
    )
    require(
        args.task in protocol["tasks"] and args.seed in protocol["seeds"],
        "Task or seed outside the original scope.",
    )
    cfg = protocol["tasks"][args.task]
    require(
        (1 if args.planner == "fixed" else 2) <= args.round <= cfg["rounds"],
        "Adaptive arms share the fixed first batch.",
    )
    group = Path(args.task) / f"seed-{args.seed}"
    plan_dir = (
        root / "plans" / group
        if args.planner == "fixed"
        else root / "runs" / group / args.planner / "planning"
    )
    directory = plan_dir / f"round-{args.round:04d}"
    if not args.execute:
        context, errors, hashes = inspect(directory)
        return {
            "status": "read_only_preview",
            "directory": str(directory),
            "prior_rejections": errors,
            "original_receipt_hashes": hashes,
            "current_acceptance": (directory / "accepted.json").exists(),
            "requires_amendment_sha256": AMENDMENT,
            "script_sha256": sha(Path(__file__)),
            "remaining_request_slots": 2
            - sum((directory / f"request-{i}.json").exists() for i in (3, 4)),
        }
    require(sys.platform == "linux", "Live recovery is allowed only on the original Linux VM.")
    approval = check_approval(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from rsi_ml import v3_controller as v

    require(
        sha(Path(v.__file__)) == CONTROLLER, "Imported controller differs from reviewed V3 code."
    )
    env = v.environment()
    implementation = read(root / "implementation.json")
    require(
        implementation
        == {"sources": env["source_hashes"], "packages": env["packages"], "python": env["python"]},
        "Implementation or dependency drift.",
    )
    if args.env_file:
        os.environ.update(v.load_api_key(args.env_file))
    task = v.load_task(v.resolve(root, cfg["task_spec"], args.seed))
    require((task.task_id, task.seed) == (args.task, args.seed), "Task file mismatch.")
    with v.shared_lock(plan_dir / "planning.lock"):
        context, errors, original = inspect(directory)
        require(
            not (directory / "accepted.json").exists()
            or (directory / "five-request-amendment.json").is_file(),
            "Original accepted batch is ineligible.",
        )
        archive = root / "provenance" / "planner-amendments" / AMENDMENT
        v.frozen(archive / "decision.json", approval)
        v.frozen(
            archive / "authorization_evidence.json",
            {
                "source_sha256": args.approval_sha256,
                "amendment_sha256": AMENDMENT,
                "amendment_text": args.amendment.read_text(),
            },
        )
        if (directory / "accepted.json").exists():
            marker = read(directory / "five-request-amendment.json")
            require(
                marker["approval_sha256"] == args.approval_sha256
                and marker["original"] == original,
                "Existing amendment receipt differs.",
            )
            values = [
                read(directory / f"response-{i}.json")
                for i in (3, 4)
                if (directory / f"response-{i}.json").exists()
            ]
            require(
                any(
                    s["status"] == "accepted"
                    and {"candidates": s["candidates"]} == read(directory / "accepted.json")
                    for s in values
                ),
                "Existing acceptance lacks restored paid response.",
            )
            return {"status": "already_accepted", "directory": str(directory)}
        return settle(
            v, directory, plan_dir, root, protocol, cfg, task, context, errors, original, args
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--planner", choices=["fixed", "B", "D"], required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--amendment", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--env-file", type=Path)
    result = run(parser.parse_args())
    print(json.dumps(result, indent=2))
    sys.exit(3 if result["status"] == "five_invalid_halt" else 0)
