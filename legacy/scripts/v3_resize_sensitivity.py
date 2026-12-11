"""Read saved CIFAR-100 receipts and vary only the two estimated resize charges."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_report(study, cfg, arm, preview):
    run = study / "runs/cifar100/seed-1" / arm
    summary = read(run / "summary.json")
    require(preview or summary["completed"], f"{arm} is unsealed. Use --preview for observed stages only.")
    budget = cfg["budget_seconds"]
    require(summary["budget_seconds"] == budget and summary["task"] == "cifar100"
            and summary["arm"] == arm and summary["seed"] == 1, "Unexpected search identity or budget.")
    case = read(study / "provenance/resize-recovery" / arm / "authorized.json")["case"]
    origin = study / case["original_path"]
    require(origin.is_relative_to(run), "Recovery directory belongs to another search.")
    record = read(origin / "resize-recovery.json")
    lower = case["elapsed_ready_to_last_persisted_write_seconds"]
    upper = case["charged_seconds_upper_bound_before_resize"]
    require(0 <= lower <= upper and all(case[key] == record[key] for key in case)
            and case["protocol_sha256"] == digest(study / "protocol.json"), "Resize case or protocol mismatch.")
    delta = upper - lower
    recovered, cumulative = False, 0.0
    completed, censored, changed_clock = [], [], {}
    baseline = summary["baseline_score"]
    best_lower = best_upper = baseline
    for row in summary["segments"][1:]:
        path = run / row["artifact_dir"]
        actual = read(path / "result.json")
        charged, prior = actual["compute_seconds"], cumulative
        cumulative += charged
        require(row["charged_seconds"] == charged and row["status"] == actual["status"]
                and math.isclose(cumulative, row["cumulative_seconds"], rel_tol=0, abs_tol=1e-8),
                f"Inconsistent stage charges at {path}.")
        starts_after = recovered
        if path == origin:
            require(not recovered and actual["status"] == "completed", "Recovery marker is inconsistent.")
            recovered = True
        key = (row["candidate_id"], row["stage"])
        if recovered:
            changed_clock[key] = cumulative
        time_low = cumulative - (delta if recovered else 0.0)
        require((actual["metrics"].get(summary["metric"]) == row["score"]), f"Score mismatch at {path}.")
        endpoint = row["stage"] in {"promotion", "full"} and row["status"] == "completed"
        eligible_upper = endpoint and cumulative <= budget
        require(eligible_upper == row["full_score_eligible"], f"Disagrees with frozen eligibility at {path}.")
        if endpoint:
            eligible_lower = time_low <= budget
            score = row["score"]
            require(score is not None, f"Completed endpoint lacks a score at {path}.")
            if eligible_upper:
                best_upper = max(best_upper, score)
            if eligible_lower:
                best_lower = max(best_lower, score)
            completed.append((key, score, time_low, cumulative, eligible_lower, eligible_upper))
        if row["status"] == "timeout":
            req = read(path.parent / f"{row['stage']}-request.json")
            screen_time = read(path.parent / "screen/result.json")["compute_seconds"] if row["stage"] == "promotion" else 0.0
            cap = min(req["timeout_seconds"], read(run / "task.json")["limits"]["per_trial_seconds"]) - screen_time
            require(math.isclose(req["remaining_seconds"], budget - prior, rel_tol=0, abs_tol=1e-8),
                    f"Budget request mismatch at {path}.")
            high_limit = max(0.0, min(budget - prior, cap))
            low_limit = max(0.0, min(budget - prior + (delta if starts_after else 0.0), cap))
            curve_file = path / "learning_curve.json"
            curve = read(curve_file) if curve_file.is_file() else []
            # A promotion can time out before saving another epoch after its screen.
            prior_epoch = cfg["screen_epochs"] if row["stage"] == "promotion" else 0
            last_epoch = curve[-1]["epoch"] if curve else prior_epoch
            target_score = curve[-1].get(summary["metric"]) if curve and last_epoch == req["epoch"] else None
            censored.append((key, last_epoch, req["epoch"], high_limit, low_limit, target_score))
        require(row["best_score_so_far"] == best_upper, f"Incumbent mismatch at {path}.")
    require(recovered, "No adopted recovery stage in the observed summary.")
    affected_rounds = []
    for accepted in run.glob("round-*/plan.json"):
        if accepted.parent.name != "round-0001":
            require((run / "planning" / accepted.parent.name / "context.json").is_file(),
                    f"Missing adaptive planner context for {accepted.parent.name}.")
    for file in sorted((run / "planning").glob("round-*/context.json")):
        context = read(file)
        observations = context["measured_segments_after_baseline"]
        if any((r["candidate_id"], r["stage"]) in changed_clock for r in observations):
            require(all(math.isclose(r["cumulative_seconds"], changed_clock[(r["candidate_id"], r["stage"])],
                                     rel_tol=0, abs_tol=1e-8)
                        for r in observations if (r["candidate_id"], r["stage"]) in changed_clock),
                    f"Planner observed a different charged clock at {file}.")
            affected_rounds.append(context["round"])
    lines = [
        f"## CIFAR-100 seed 1, arm {arm}", "",
        f"Pre-resize debit {lower:.3f}–{upper:.3f} s. Maximum shift from the recorded clock is {delta:.3f} s.",
        f"Search status: {summary['stop_reason'] if summary['completed'] else 'in progress'}. Starting validation accuracy {100*baseline:.2f}%.",
        "", "| Completed candidate | Validation accuracy | Time at lower debit (s) | Recorded time (s) | Eligible at lower / upper debit |",
        "|---|---:|---:|---:|---|",
    ]
    for (candidate, stage), score, low, high, lo, hi in completed:
        lines.append(f"| {candidate} {stage} | {100*score:.2f}% | {low:.3f} | {high:.3f} | {'yes' if lo else 'no'} / {'yes' if hi else 'no'} |")
    crossing = [f"{key[0]} {key[1]}" for key, _, _, _, lo, hi in completed if lo != hi]
    lines.extend(["", f"Observed endpoints whose eligibility changes: {', '.join(crossing) or 'none'}.",
                  f"Best observed eligible accuracy at lower / upper debit: {100*best_lower:.2f}% / {100*best_upper:.2f}%.", ""])
    if censored:
        for (candidate, stage), epoch, target, hi, lo, target_score in censored:
            score_text = ("The counterfactual target-epoch score is unknown." if target_score is None else
                          f"The saved target-epoch accuracy was {100*target_score:.2f}%. "
                          "The official timeout remains ineligible. Counterfactual worker completion is unknown.")
            lines.append(f"- {candidate} {stage} timed out. The last recorded epoch was {epoch}/{target}. "
                         f"The cutoff would move from {hi:.3f} s to {lo:.3f} s under the lower debit "
                         f"(+{lo-hi:.3f} s). {score_text}")
    else:
        lines.append("No observed stage timed out.")
    if affected_rounds:
        rounds = ", ".join(map(str, affected_rounds))
        lines += ["", f"Adaptive planning rounds {rounds} saw the affected clock. "
                  "Their choices and resulting scores under a different clock cannot be reconstructed from the recorded runs."]
    else:
        lines += ["", "No observed adaptive planning round received the affected clock."]
    if summary["completed"] and summary["stop_reason"] == "compute_budget" and cumulative - delta < budget:
        lines.append(f"Holding recorded stages fixed leaves {budget-(cumulative-delta):.3f} s at the lower debit. "
                     "How that time would be spent, and any resulting score, are unknown.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Live study root or local study-records directory.")
    parser.add_argument("--preview", action="store_true", help="Allow an unfinished arm and label the partial output.")
    args = parser.parse_args()
    study = args.study.resolve()
    protocol = read(study / "protocol.json")
    require(protocol["study_id"] == "v3-plan-screen-20261123", "Unexpected study.")
    cfg = protocol["tasks"]["cifar100"]
    reports = [arm_report(study, cfg, a, args.preview) for a in ("B", "D")]
    print("# CIFAR-100 resize timing sensitivity\n")
    print(f"The search budget is {cfg['budget_seconds']:,} charged seconds. The official clock uses the upper debit. "
          "The lower-debit check holds the observed candidates and scores fixed. "
          "Only full-horizon validation endpoints can improve the reported classifier.\n")
    print("\n\n".join("\n".join(lines) for lines in reports))


if __name__ == "__main__":
    main()
