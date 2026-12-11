"""Verify that a stopped V3 adaptive round has an approved, settled correction."""

from pathlib import Path

import v3_planner_amendment as amendment

APPROVAL = "7866407173b326df0570ec624fb54581c2be8329d42fa6a355cdeba4f7b5c653"
HELPER = "caaf9e5c74abb17a3b471b42041b8b717b91c99345a5e6c7bcdcbf9f13dd9c39"
PREFIX = "ValueError: Three invalid proposals for one batch. Inspect "


def last_line(path):
    with path.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4096))
        lines = f.read().decode(errors="replace").strip().splitlines()
    return lines[-1] if lines else ""


def inspect(root, job, receipt, prior_sha):
    task, seed, arm = job
    name = f"{task}-seed{seed}-{arm}"
    log = root / "supervision" / receipt.get("log", name + ".log")
    if arm not in {"B", "D"} or receipt.get("exit_code") != 1 or not log.is_file():
        return None
    line = last_line(log)
    if not line.startswith(PREFIX):
        return None
    group = root / "runs" / task / f"seed-{seed}" / arm
    batch = Path(line[len(PREFIX):])
    if batch.parent != group / "planning" or not batch.name.startswith("round-"):
        return None
    r = int(batch.name.removeprefix("round-"))
    require, read, sha = amendment.require, amendment.read, amendment.sha
    require(r >= 2 and batch.name == f"round-{r:04d}", "Invalid adaptive round identity")
    require(r > receipt.get("corrected_round", 0), "Corrected round already resumed")
    acc = batch / "accepted.json"
    require(acc.is_file(), "awaiting accepted amendment batch")
    original_amendment = Path(__file__).resolve().parents[1] / "docs/V3_FIVE_PROPOSALS_AMENDMENT_20261123.md"
    proof = read(batch / "five-request-amendment.json")
    # The helper verified the operator approval before freezing its digest in this batch.
    require(sha(original_amendment) == amendment.AMENDMENT
            and sha(Path(amendment.__file__)) == HELPER, "Amendment provenance differs")
    context, errors, originals = amendment.inspect(batch)
    require((context["task"]["task_id"], context["task"]["seed"], context["round"]) == (task, seed, r),
            "Corrected planner context names a different task, seed or round")
    require(proof == {"protocol_hash": amendment.PROTOCOL, "approval_sha256": APPROVAL,
                      "amendment_sha256": amendment.AMENDMENT, "script_sha256": HELPER,
                      "original": originals}, "Original rejected requests or amendment proof changed")
    accepted = None
    for idx in (3, 4):
        request = batch / f"request-{idx}.json"
        response = batch / f"response-{idx}.json"
        if not request.exists() and not response.exists():
            continue
        require(accepted is None and response.is_file() and request.is_file(),
                "Unsettled or excess correction")
        reply = read(response)
        require(read(request)["context"] == {**context, "validation_feedback": errors},
                "Correction used different evidence")
        require(reply["usage_after"]["calls"] == reply["usage_before"]["calls"] + 1,
                "Correction lacks a settled logical-call receipt")
        if reply["status"] == "accepted":
            require(read(acc) == {"candidates": reply["candidates"]}, "Accepted candidates differ")
            accepted = idx
        else:
            require(reply["status"] == "invalid" and reply.get("raw_response"),
                    "Earlier correction was not a valid settled rejection")
            errors = [*errors, reply["error"]]
    require(accepted in (3, 4) and (batch / "request-3.json").is_file(),
            "No accepted fourth or fifth planner reply")
    manifest = read(group / "manifest.json")
    summary = read(group / "summary.json")
    identity = (task, seed, arm)
    for obj in (manifest, summary):
        require((obj["task"], obj["seed"], obj["arm"]) == identity
                and obj["protocol_hash"] == amendment.PROTOCOL, "Run identity differs")
    require(manifest["physical_gpu"] == receipt["gpu"] and not summary["completed"]
            and not (group / batch.name).exists(), "Adaptive round already started or wrong GPU")
    require(r == max(row["round"] for row in summary["segments"]) + 1,
            "Run summary no longer stops immediately before the corrected round")
    scored = {}
    for planned in group.glob("round-*/candidate-*/*-request.json"):
        result = planned.parent / planned.name.removesuffix("-request.json") / "result.json"
        require(result.is_file(), "Unsettled earlier training stage")
        request = read(planned)
        stage_id = (request["candidate_id"], request["stage"])
        require(stage_id not in scored and request["round"] < r, "Duplicate or later training stage")
        scored[stage_id] = read(result)["compute_seconds"]
    rows = summary["segments"][1:]
    fields = ("candidate_id", "stage", "recipe_hash", "status", "score", "charged_seconds",
              "cumulative_seconds", "curve_summary", "error")
    require(context["measured_segments_after_baseline"] == [
        {field: row[field] for field in fields} for row in rows
    ], "Scored observations differ from the evidence used by the corrected planner")
    require(len(rows) == len(scored) and all(
        (row["candidate_id"], row["stage"]) in scored
        and row["charged_seconds"] == scored[(row["candidate_id"], row["stage"])]
        for row in rows) and len({(row["candidate_id"], row["stage"]) for row in rows}) == len(rows),
        "Prior training journal does not reconstruct the scored rows")
    return {"kind": "planner-correction", "job": name, "round": r, "gpu": receipt["gpu"],
            "claim_sha256": prior_sha, "failed_log": log.name, "failed_log_sha256": sha(log),
            "repair_receipt": str(acc.relative_to(root)), "repair_sha256": sha(acc),
            "accepted_attempt": accepted + 1, "manifest_sha256": sha(group / "manifest.json"),
            "summary_sha256": sha(group / "summary.json"),
            "amendment_proof_sha256": sha(batch / "five-request-amendment.json"),
            "accepted_response_sha256": sha(batch / f"response-{accepted}.json")}
