"""Draw the four matched design comparisons from the completed V3 combined report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from v3_report import ARMS, TASKS, metric_name, plt, require, write_csv
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

TASK_ORDER = ("covertype", "cifar100", "sst2")
SEEDS = (1, 2, 3)
CONTRASTS = (
    ("B-A", "Update the plan\nTrain every candidate  (B − A)"),
    ("D-C", "Update the plan\nScreen candidates first  (D − C)"),
    ("C-A", "Screen candidates first\nUse a fixed plan  (C − A)"),
    ("D-B", "Screen candidates first\nUpdate the plan  (D − B)"),
)
COLORS = ("#0072B2", "#008569", "#8357A0")
MARKERS = ("o", "s", "^")
PROTOCOL = "3c4b8354e93b4c29a3cdcae9e048a1c1691c4f6b5a90626014f3f6211f5e18b0"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def collect(report):
    provenance = json.loads((report / "provenance.json").read_text())
    expected = {(task, seed, arm) for task in TASK_ORDER for seed in SEEDS for arm in ARMS}
    source_names = {f"runs/{t}/seed-{s}/{a}/summary.json" for t, s, a in expected}
    require(provenance["report_scope"] == "study" and provenance["protocol_hash"] == PROTOCOL
            and set(provenance["tasks"]) == set(TASK_ORDER)
            and set(provenance["seeds"]) == set(SEEDS)
            and set(provenance["receipt_sha256"]) == source_names,
            "A complete V3 combined report with all 36 source receipts is required.")
    runs = {}
    for row in rows(report / "runs.csv"):
        key = row["task"], int(row["seed"]), row["arm"]
        require(key in expected and key not in runs, f"Unknown or duplicate run {key}.")
        score, base = float(row["best_within_budget"]), float(row["baseline_score"])
        require(0 <= base <= score <= 1, f"Invalid endpoint for {key}.")
        runs[key] = row
    require(set(runs) == expected, "Missing run endpoint.")
    metrics = {}
    for task in TASK_ORDER:
        cohort = [row for (t, _, _), row in runs.items() if t == task]
        names = {row["metric"] for row in cohort}
        require(len(names) == 1 and len({float(row["budget_seconds"]) for row in cohort}) == 1,
                f"Mixed metrics or budgets in {task}.")
        metrics[task] = metric_name(names.pop())
        for seed in SEEDS:
            require(len({float(runs[task, seed, a]["baseline_score"]) for a in ARMS}) == 1,
                    f"Starting models differ in {task} seed {seed}.")
    paired = {}
    for row in rows(report / "paired-seeds.csv"):
        task, seed, contrast = row["task"], int(row["seed"]), row["contrast"]
        key = task, seed, contrast
        require(key not in paired and contrast in dict(CONTRASTS), f"Invalid contrast {key}.")
        left, right = contrast.split("-")
        value = float(row["endpoint_difference_pp"])
        check = 100 * (float(runs[task, seed, left]["best_within_budget"])
                       - float(runs[task, seed, right]["best_within_budget"]))
        require(math.isclose(value, check, abs_tol=1e-9), f"Paired difference disagrees for {key}.")
        paired[key] = value
    require(len(paired) == len(expected), "Missing paired-seed contrasts.")
    return runs, metrics, paired


def later_gains(report, runs):
    segments = defaultdict(list)
    for row in rows(report / "segments.csv"):
        key = row["task"], int(row["seed"]), row["arm"]
        require(key in runs, f"Unknown run in segment table: {key}.")
        segments[key].append(row)
    require(set(segments) == set(runs), "Missing run segments.")
    gains = defaultdict(list)
    for key, run in runs.items():
        baseline = float(run["baseline_score"])
        opening, final, later = baseline, baseline, False
        observed = sorted(segments[key], key=lambda row: int(row["segment"]))
        require([int(r["segment"]) for r in observed] == list(range(len(observed)))
                and observed[0]["stage"] == "baseline", f"Broken segment journal for {key}.")
        for row in observed[1:]:
            if row["full_score_eligible"] == "True" and row["within_budget"] == "True":
                require(row["stage"] in {"full", "promotion"} and row["status"] == "completed"
                        and int(row["round"]) >= 1, f"Invalid eligible segment for {key}.")
                score = float(row["score"])
                final = max(final, score)
                if int(row["round"]) == 1:
                    opening = max(opening, score)
                else:
                    later = True
        require(math.isclose(final, float(run["best_within_budget"]), abs_tol=1e-12),
                f"Segments disagree with endpoint for {key}.")
        gains[key[0], key[2]].append((100 * (opening - baseline), 100 * (final - opening), later))
    return [
        {"task": task, "arm": arm, "matched_seeds": len(values),
         "seeds_with_eligible_later_candidate": sum(later for _, _, later in values),
         "seeds_improving_after_round_1": sum(g > 0 for _, g, _ in values),
         "mean_gain_through_round_1_pp": mean(opening for opening, _, _ in values),
         "mean_additional_gain_after_round_1_pp": mean(g for _, g, _ in values)}
        for task in TASK_ORDER for arm in ARMS
        for values in [gains[task, arm]]
    ]


def draw(paired, metrics, dest):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.1), sharey=True)
    fig.subplots_adjust(left=.209, right=.97, top=.75, bottom=.23, wspace=.19)
    fig.text(.027, .955, "Which design choice improved the final model?",
             ha="left", va="top", fontsize=20, weight="bold", color="#202E34")
    fig.text(.028, .87, "Each comparison changes one feature. Positive values favor the workflow with that feature.",
             fontsize=10.5, color="#45575F")
    y = (3.2, 2.2, .95, -.05)
    for ax, task in zip(axes, TASK_ORDER, strict=True):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E7EA", lw=.65)
        ax.axvline(0, color="#57666D", lw=1.15)
        ax.axhline(1.575, color="#DDE2E5", lw=.85)
        limit = 0
        for (contrast, _), center in zip(CONTRASTS, y, strict=True):
            v = [paired[task, s, contrast] for s in SEEDS]
            limit = max(limit, *(abs(p) for p in v))
            for n, value in enumerate(v):
                ax.scatter(value, center + (.25, .095, -.07)[n], marker=MARKERS[n],
                           s=35, facecolor="white", edgecolor=COLORS[n], linewidths=1.4, zorder=4)
            ax.scatter(mean(v), center-.235, marker="D", s=41, color="#223139", zorder=5)
        if limit > 0:
            step = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, limit)[1]
            count = math.ceil(limit / step - 1e-12)
        else:
            step, count = .1, 1
        ax.set_xlim(-step*count*1.12, step*count*1.12)
        ax.set_xticks([i*step for i in range(-count, count+1)])
        ax.set_ylim(-.64, 3.76)
        ax.set_title(TASKS[task], loc="left", fontweight="bold", fontsize=12, pad=13)
        ax.set_xlabel(f"Change in validation {metrics[task]} (pp)", fontsize=9, labelpad=7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#AAB5BB")
        ax.tick_params(axis="x", length=3, colors="#425158", labelsize=8)
        ax.tick_params(axis="y", length=0, pad=10, labelsize=9)
    axes[0].set_yticks(y, [label for _, label in CONTRASTS], linespacing=1.4)
    handles = [Line2D([], [], marker=m, ms=6, linestyle="", markerfacecolor="white",
                      markeredgewidth=1.4, markeredgecolor=c, label=f"Seed {s}")
               for m, c, s in zip(MARKERS, COLORS, SEEDS, strict=True)]
    handles.append(Line2D([], [], marker="D", ms=6, color="#223139", linestyle="", label="Mean of 3 seeds"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.022,.076),
               ncol=4, frameon=False, fontsize=9, handletextpad=.35, columnspacing=1.5)
    fig.text(.028, .045, "Each point compares the same seed at the task’s training budget. Axes are scaled separately. pp = percentage points.",
             fontsize=9, color="#506069")
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"design-contrasts.{ext}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Completed combined report directory")
    parser.add_argument("--out", type=Path, help="Defaults to the input report directory")
    args = parser.parse_args()
    runs, metrics, paired = collect(args.report)
    gains = later_gains(args.report, runs)
    out = args.out or args.report
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp)
        draw(paired, metrics, dest)
        write_csv(dest / "later-round-gains.csv", gains)
        for path in dest.iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    main()
