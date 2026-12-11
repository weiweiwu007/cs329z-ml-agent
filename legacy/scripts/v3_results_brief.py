"""Summarize the 36 audited V3 validation endpoints; print Markdown or publish RESULTS.md."""

import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from v3_link_final_report import PROTOCOL, STUDY, TASKS

ARMS = "ABCD"
SEEDS = (1, 2, 3)
CONTRASTS = ("B-A", "D-C", "C-A", "D-B")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def equivalent(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10)


def accuracy(score, count):
    value = float(score)
    require(math.isfinite(value) and 0 <= value <= 1 and count > 0, "Invalid validation accuracy")
    correct = round(value * count)
    require(abs(value * count - correct) < 1e-6, "Reported accuracy is inconsistent with validation set size")
    return Fraction(correct, count)


def digits(values):
    unique = set(values)
    for places in range(2, 9):
        if len({f"{float(v):.{places}f}" for v in unique}) == len(unique):
            return places
    raise ValueError("Displayed precision would conceal unequal values")


def load(root):
    records, report = root / "study-records", root / "reports/combined"
    proto = read(records / "protocol.json")
    raw = json.dumps(proto, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    audit = read(root / "supervision/final-audit.json")
    outcome = read(root / "supervision/outcome.json")
    prov = read(report / "provenance.json")
    keys = {(task, seed, arm) for task in TASKS for seed in SEEDS for arm in ARMS}
    ids = {f"{t}/seed-{s}/{a}" for t, s, a in keys}
    require(proto["study_id"] == audit["study"] == prov["study_id"] == STUDY
            and hashlib.sha256(raw).hexdigest() == audit["protocol_hash"] == prov["protocol_hash"] == PROTOCOL,
            "Wrong study or frozen protocol")
    require(outcome["all_complete"] is True and outcome["expected"] == outcome["completed"] == len(keys)
            and audit["audit_passed"] is True and not audit["errors"] and set(audit["checks"]) == ids,
            "A successful final raw-output audit and all 36 completed searches are required")
    require(prov["report_scope"] == "study" and set(prov["tasks"]) == set(TASKS)
            and prov["seeds"] == list(SEEDS) and set(prov["receipt_sha256"]) ==
            {f"runs/{key}/summary.json" for key in ids}, "Incomplete combined report provenance")

    results, horizons = {}, {}
    for row in rows(report / "runs.csv"):
        task, seed, arm = key = row["task"], int(row["seed"]), row["arm"]
        require(key in keys and key not in results, f"Unknown or duplicate run {key}")
        name = f"{task}/seed-{seed}/{arm}"
        rel = f"runs/{name}/summary.json"
        path = records / rel
        require(hashlib.sha256(path.read_bytes()).hexdigest() == prov["receipt_sha256"][rel],
                f"Summary hash differs from report input for {name}")
        summary, spec = read(path), read(path.parent / "task.json")
        checked = audit["checks"][name]
        cfg = proto["tasks"][task]
        horizon = spec["initial_recipe"]["epochs"], cfg["full_epochs"]
        require((task not in horizons or horizons[task] == horizon) and row["metric"] == summary["metric"] == spec["metric"] == "accuracy"
                and summary["completed"] is True and summary["protocol_hash"] == PROTOCOL
                and (summary["task"], summary["seed"], summary["arm"]) == key
                and float(row["budget_seconds"]) == summary["budget_seconds"] == cfg["budget_seconds"],
                f"Invalid task, metric, horizon, or budget at {name}")
        n = spec["dataset"]["validation_rows"]
        base = accuracy(row["baseline_score"], n)
        end = accuracy(row["best_within_budget"], n)
        require(end >= base and equivalent(base, checked["baseline_score"]) and equivalent(end, checked["best_score_at_budget"])
                and equivalent(base, summary["baseline_score"]) and equivalent(end, summary["segments"][-1]["best_score_so_far"])
                and equivalent(100*(end-base), row["gain_pp"]), f"Endpoint or gain differs from audited receipts for {name}")
        horizons[task] = horizon
        results[key] = base, end
    require(set(results) == keys, "Missing run endpoint")
    for task in TASKS:
        for seed in SEEDS:
            require(len({results[task, seed, a][0] for a in ARMS}) == 1, "Starting scores differ across arms")

    pairs = {}
    expected = {(t, s, c) for t in TASKS for s in SEEDS for c in CONTRASTS}
    for row in rows(report / "paired-seeds.csv"):
        t, s, contrast = key = row["task"], int(row["seed"]), row["contrast"]
        require(key in expected and key not in pairs, f"Unknown or duplicate paired contrast {key}")
        left, right = contrast.split("-")
        difference = 100 * (results[t,s,left][1] - results[t,s,right][1])
        require(equivalent(difference, row["endpoint_difference_pp"]), f"Misaligned paired contrast {key}")
        pairs[key] = difference
    require(set(pairs) == expected, "Missing paired seed comparisons")
    return results, pairs, horizons


def brief(results, pairs, horizons):
    improved = sum(end > base for base, end in results.values())
    lines = ["# Did the agent improve the starting model?", "",
             f"**{improved} of 36 searches found a model with higher validation accuracy than its starting model.** "
             "Each arm had the same additional training-time budget within a task. A candidate counted when it finished its full training schedule within budget.", "",
             "Each cell under A–D is the mean gain in validation accuracy, in percentage points. Each of the three matched seeds has equal weight.", "",
             "| Task | Starting accuracy | A gain | B gain | C gain | D gain | Highest mean final accuracy |",
             "|---|---:|---:|---:|---:|---:|---|"]
    leaders = []
    for task, label in TASKS.items():
        base = 100 * mean(results[task,s,"A"][0] for s in SEEDS)
        gains = {a: 100 * mean(results[task,s,a][1] - results[task,s,a][0] for s in SEEDS) for a in ARMS}
        peak = max(gains.values())
        winners = [a for a, gain in gains.items() if gain == peak]
        leaders.append(set(winners))
        places = digits([*gains.values(), 0])
        cells = [label, f"{float(base):.2f}%", *(f"{float(gains[a]):+.{places}f}" for a in ARMS),
                 f"{' and '.join(winners)} ({float(base+peak):.2f}%)"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Starting model and candidate training lengths in epochs were "
                  + ", ".join(f"{label.split(' · ')[0]} {horizons[t][0]} and {horizons[t][1]}" for t,label in TASKS.items())
                  + ". Covertype's gains can include the effect of training longer.", "",
                  "## Which design worked best?", ""])
    common = sorted(set.intersection(*leaders))
    if not common:
        lines.append("Different designs led on different tasks.")
    elif len(common) == 1 and all(len(w)==1 for w in leaders):
        lines.append(f"Design {common[0]} had the highest mean final validation accuracy on all three tasks.")
    else:
        lines.append(f"Design{'s' if len(common)>1 else ''} {' and '.join(common)} attained or tied for the highest mean final accuracy on all three tasks. The table shows the exact ties.")
    lines.extend(["", "A and C choose their experiments up front. B and D use each pair’s results to choose the next pair. "
                  "A and B train candidates in order until the budget expires. C and D train both candidates halfway and use their validation scores to choose which one to finish.", "",
                  "The differences below compare the two designs on the same seed before taking the mean. Positive values favor the first design, in percentage points.", "",
                  "| Task | Update plan with full training (B − A) | Update plan with screening (D − C) | Screen with fixed plan (C − A) | Screen with updated plan (D − B) |",
                  "|---|---:|---:|---:|---:|"])
    for task, label in TASKS.items():
        changes = [mean(pairs[task,s,c] for s in SEEDS) for c in CONTRASTS]
        places = digits([*changes, 0])
        lines.append("| " + " | ".join([label, *(f"{float(x):+.{places}f}" for x in changes)]) + " |")
    lines.extend(["", "These results describe validation accuracy on three seeds per task. "
                  "[Validation accuracy versus GPU time](all-tasks.pdf) · [Per-seed endpoints](runs.csv) · [Paired design differences](paired-seeds.csv)",
                  "", "One CIFAR-100 plan needed a fourth planner response under the approved correction rule. "
                  "Two CIFAR-100 searches spanned the VM resize. Their best completed scores were the same at both bounds of the interrupted training time. "
                  "[Planner record](../../study-records/provenance/amendment-watch/accounting.json) · "
                  "[Timing check](../../provenance/resize-recovery/clock-sensitivity.md)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="Atomically write reports/combined/RESULTS.md after validation.")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    try:
        markdown = brief(*load(root))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Final results unavailable: {exc}\n")
    if args.write:
        dest = root / "reports/combined/RESULTS.md"
        with NamedTemporaryFile(mode="w", dir=dest.parent, prefix=".RESULTS-", delete=False) as stream:
            stream.write(markdown)
            temp = Path(stream.name)
        try:
            temp.chmod(0o644)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
        print(dest)
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
