"""Compare V3's early promotions against measured full runs of the same recipes."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def digest(value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def arm(root, protocol, task, seed, name):
    path = root / "runs" / task / f"seed-{seed}" / name
    if not (path / "summary.json").exists():
        return None
    record = read(path / "summary.json")
    identity = (record["protocol_hash"], record["task"], record["seed"], record["arm"])
    if identity != (digest(protocol), task, seed, name):
        raise ValueError(f"Summary identity mismatch: {path}")
    return record


def plan(path):
    if not path.exists():
        return None
    candidates = read(path)["candidates"]
    hashes = [c["recipe_hash"] for c in candidates]
    if hashes != [digest(c["recipe"]) for c in candidates] or len(set(hashes)) != len(hashes):
        raise ValueError(f"Invalid or duplicate recipe hashes: {path}")
    return candidates


def stage_rows(record, round_id):
    return [s for s in record["segments"] if s["round"] == round_id] if record else []


def within(row, budget):
    return row["cumulative_seconds"] <= budget


def finished(row, budget):
    return (
        within(row, budget)
        and row["full_score_eligible"]
        and row["status"] == "completed"
        and row["score"] is not None
    )


def compare(root, protocol, task, seed, screen_name, full_name, screen, full, round_id):
    folder = root / "runs" / task / f"seed-{seed}"
    rname = f"round-{round_id:04d}"
    screen_plan = plan(folder / screen_name / rname / "plan.json")
    full_plan = plan(folder / full_name / rname / "plan.json")
    if (
        screen_plan
        and full_plan
        and [x["recipe_hash"] for x in screen_plan] != [x["recipe_hash"] for x in full_plan]
    ):
        raise ValueError(f"Paired plans differ: {task}/{seed}/{screen_name}+{full_name}/{rname}")
    configs = screen_plan or full_plan or []
    hashes = [x["recipe_hash"] for x in configs]
    sc, fc = stage_rows(screen, round_id), stage_rows(full, round_id)
    budget = protocol["tasks"][task]["budget_seconds"]
    if len(hashes) != protocol["tasks"][task]["round_size"]:
        raise ValueError(f"Missing or incomplete plan for observed segments at {folder}/{rname}")
    if any(row["recipe_hash"] not in hashes for row in sc + fc):
        raise ValueError(f"Segment outside the frozen paired plan at {folder}/{rname}")
    screened = {
        s["recipe_hash"]: s
        for s in sc
        if s["stage"] == "screen"
        and s["status"] == "screened"
        and s["score"] is not None
        and within(s, budget)
    }
    promotions = [s for s in sc if s["stage"] == "promotion"]
    if len(promotions) > 1:
        raise ValueError(f"Multiple promotions at {folder}/{rname}")
    promoted = promotions[0]["recipe_hash"] if promotions else None
    peers = {s["recipe_hash"]: s for s in fc if s["stage"] == "full" and finished(s, budget)}
    winner = max(
        screened.values(), key=lambda s: (s["score"], -hashes.index(s["recipe_hash"])), default=None
    )
    if promoted and (not winner or promoted != winner["recipe_hash"]):
        raise ValueError(f"Promotion disagrees with cutoff and declared tie rule: {folder}/{rname}")
    complete_promotion = bool(promotions and finished(promotions[0], budget))
    complete = len(screened) == len(peers) == len(configs) and complete_promotion
    chosen_full = peers[promoted]["score"] if promoted in peers else None
    observed_final = promotions[0]["score"] if complete_promotion else None
    best = max(s["score"] for s in peers.values()) if complete else None
    diff = (
        100 * (observed_final - chosen_full)
        if observed_final is not None and chosen_full is not None
        else None
    )
    missing = []
    if len(screened) < len(configs):
        missing.append(f"scored screens {len(screened)}/{len(configs)}")
    if len(peers) < len(configs):
        missing.append(f"full comparators {len(peers)}/{len(configs)}")
    if not complete_promotion:
        missing.append("no eligible promoted endpoint")
    row = {
        "task": task,
        "seed": seed,
        "screen_arm": screen_name,
        "full_arm": full_name,
        "round": round_id,
        "metric": (screen or full)["metric"],
        "paired_complete": complete,
        "censor_reason": "; ".join(missing),
        "screen_candidates": len(screened),
        "full_arm_eligible_outputs": len(peers),
        "screen_arm_eligible_outputs": int(complete_promotion),
        "screen_arm_charged_seconds": sum(s["charged_seconds"] for s in sc),
        "full_arm_charged_seconds": sum(s["charged_seconds"] for s in fc),
        "promoted_id": promotions[0]["candidate_id"] if promoted else "",
        "early_tie": (
            sum(s["score"] == winner["score"] for s in screened.values()) > 1
            if len(screened) == len(configs)
            else None
        ),
        "full_tie": sum(s["score"] == best for s in peers.values()) > 1 if complete else None,
        "promoted_cutoff_score": screened[promoted]["score"] if promoted else None,
        "promoted_final_score": observed_final,
        "same_recipe_full_arm_score": chosen_full,
        "best_full_arm_score": best,
        "matched_best": chosen_full == best if complete else None,
        "selection_regret_pp": 100 * (best - chosen_full) if complete else None,
        "same_recipe_difference_pp": diff,
    }
    details = []
    for i, c in enumerate(configs, 1):
        h = c["recipe_hash"]
        details.append(
            {
                "i": i,
                "recipe": c["recipe"],
                "hash": h,
                "early": screened[h]["score"] if h in screened else None,
                "end": peers[h]["score"] if h in peers else None,
            }
        )
    return row, details


def report(study, out):
    protocol = read(study / "protocol.json")
    if protocol["design_version"] != "v3-plan-screen":
        raise ValueError("This analysis requires the V3 plan/screen study.")
    out.mkdir(parents=True, exist_ok=True)
    pairs = []
    summaries = []
    for task in protocol["tasks"]:
        for screen_name, full_name in [("C", "A"), ("D", "B")]:
            cohort = []
            sealed = 0
            for seed in protocol["seeds"]:
                sc = arm(study, protocol, task, seed, screen_name)
                fc = arm(study, protocol, task, seed, full_name)
                sealed += int(bool(sc and fc and sc["completed"] and fc["completed"]))
                seen = {s["round"] for r in (sc, fc) if r for s in r["segments"] if s["round"] > 0}
                for round_id in sorted(seen):
                    if screen_name == "D" and round_id != 1:
                        continue
                    result = compare(
                        study, protocol, task, seed, screen_name, full_name, sc, fc, round_id
                    )
                    cohort.append(result[0])
                    pairs.append(result)
            known = [r for r in cohort if r["paired_complete"]]
            differences = [
                r["same_recipe_difference_pp"]
                for r in cohort
                if r["same_recipe_difference_pp"] is not None
            ]
            summaries.append((task, screen_name, full_name, sealed, cohort, known, differences))
    if pairs:
        with (out / "screening_rounds.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0][0]))
            writer.writeheader()
            writer.writerows(r for r, _ in pairs)
    lines = [
        "# Did the early leader finish ahead?",
        "",
        (
            "C and A share the full experiment plan. D and B share only their opening round. "
            "Each row below compares the same configurations under the same task and training seed. "
            "The two comparisons overlap in round one and should be read separately."
        ),
        "",
        (
            "| Task | Arms | Finished seed pairs | Complete / observed rounds | "
            "Picked a final winner | Mean regret (pp) | Full vs screening seconds¹ | "
            "Matched endpoint scores² |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, sn, fn, sealed, allr, known, diffs in summaries:
        k = len(known)
        wins = sum(r["matched_best"] for r in known)
        regret = f"{mean(r['selection_regret_pp'] for r in known):.3f}" if known else "—"
        costs = (
            f"{sum(r['full_arm_charged_seconds'] for r in known):.1f} / "
            f"{sum(r['screen_arm_charged_seconds'] for r in known):.1f}"
            if known
            else "—"
        )
        lines.append(
            f"| {task} | {sn} vs {fn} | {sealed}/{len(protocol['seeds'])} | "
            f"{k}/{len(allr)} | {wins}/{k} | {regret} | {costs} | "
            f"{sum(d == 0 for d in diffs)}/{len(diffs)} |"
        )
    lines.extend(
        [
            "",
            (
                "¹ Total charged GPU seconds over complete rounds. Full training produces "
                "one eligible result per candidate; screening produces one per promoted model. "
                "The CSV also records costs from incomplete rounds."
            ),
            "",
            (
                "² Exact equality of validation scores for a promoted configuration when both "
                "arms finished it within budget, including available comparisons from incomplete "
                "rounds. This checks the metric only. Every mismatch is recorded in the CSV."
            ),
            "",
            (
                "A complete pair requires every candidate's cutoff score, every direct full-run "
                "score, and an in-budget promoted endpoint. Regret is the best direct full score "
                "minus the promoted configuration's *direct* full score, in percentage points. "
                "Choosing any tied final winner counts as a match. Equal cutoff scores select the "
                "first candidate in the frozen plan. Observed rounds include any round with at "
                "least one recorded segment in either arm; unstarted rounds are excluded."
            ),
        ]
    )
    incomplete = Counter(r["censor_reason"] for r, _ in pairs if not r["paired_complete"])
    if incomplete:
        lines.extend(
            [
                "",
                "Incomplete comparisons (counts by reason): "
                + "; ".join(f"{reason} ({n})" for reason, n in sorted(incomplete.items()))
                + ".",
            ]
        )
    eligible = [(r, details) for r, details in pairs if r["paired_complete"]]
    # Describe the earliest measured hit and miss if available. Otherwise show two
    # distinct task/seed/round examples, avoiding duplicate first-round candidates.
    examples = []
    for hit in (True, False, None, None):
        for r, details in eligible:
            identifier = (r["task"], r["seed"], r["round"])
            if any((q["task"], q["seed"], q["round"]) == identifier for q, _ in examples):
                continue
            if hit is None or r["matched_best"] == hit:
                examples.append((r, details))
                break
        if len(examples) == 2:
            break
    if examples:
        lines.extend(
            [
                "",
                "## Measured examples",
                "",
                (
                    "Examples show the first available match and miss, otherwise the first "
                    "two distinct complete rounds. Scores below are validation percentages."
                ),
                "",
            ]
        )
    for r, details in examples:
        base_path = study / "runs" / r["task"] / f"seed-{r['seed']}" / r["screen_arm"] / "task.json"
        initial = read(base_path)["initial_recipe"]
        lines.extend(
            [
                (
                    f"**{r['task']}, seed {r['seed']}, round {r['round']}, "
                    f"{r['screen_arm']} vs {r['full_arm']}.**"
                ),
                "",
                "| Candidate | Changes from the starting model | Cutoff | Direct full |",
                "|---|---|---:|---:|",
            ]
        )
        for d in details:
            edits = ", ".join(f"{k}={v}" for k, v in d["recipe"].items() if v != initial[k])
            lines.append(
                f"| {d['i']} | {edits or '(initial settings)'} | "
                f"{100 * d['early']:.2f}% | {100 * d['end']:.2f}% |"
            )
        lines.extend(
            [
                "",
                (
                    f"{r['screen_arm']} promoted candidate {int(r['promoted_id'].split('c')[-1])}, "
                    f"which finished at {100 * r['promoted_final_score']:.2f}%. "
                    f"Selection regret was {r['selection_regret_pp']:.3f} percentage points."
                ),
                "",
            ]
        )
    (out / "screening.md").write_text("\n".join(lines) + "\n")
    return len(eligible), len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("complete / observed:", *report(args.study, args.out))
