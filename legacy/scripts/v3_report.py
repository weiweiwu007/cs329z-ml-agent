"""Report a complete, hash-matched V3 study using saved numerical receipts only.

python scripts/v3_report.py --study PATH/TO/STUDY --out PATH/TO/REPORT
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

VERSION = "v3-plan-screen"
ARMS = {
    "A": ("Plan once · train fully", "#0072B2", "-"),
    "B": ("Adapt · train fully", "#D55E00", "--"),
    "C": ("Plan once · screen", "#008569", "-."),
    "D": ("Adapt · screen", "#8357A0", ":"),
}
TASKS = {
    "covertype": "Covertype · MLP",
    "cifar100": "CIFAR-100 · CNN",
    "sst2": "SST-2 · Transformer",
    "mrpc": "MRPC · Transformer",
}


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Run:
    source: Path
    task: str
    seed: int
    arm: str
    metric: str
    budget: float
    steps: list
    rows: list
    stop: str

    @property
    def score(self):
        return self.steps[-1][1]

    def curve_at(self, grid):
        # All matched seeds have an adopted starting score at zero additional compute.
        x, y = np.asarray(self.steps).T
        i = np.searchsorted(x, grid, side="right") - 1
        require((i >= 0).all(), "A comparison begins before a baseline is available")
        return y[i]


def read_run(path, study_id, protocol_hash, task, seed, arm, *, allow_partial=False):
    data = json.loads(path.read_text())
    expected = {
        "design_version": VERSION,
        "study_id": study_id,
        "protocol_hash": protocol_hash,
        "task": task,
        "seed": seed,
        "arm": arm,
    }
    for key, value in expected.items():
        require(data[key] == value, f"{path}: unexpected {key} ({data[key]!r})")
    require((data["completed"] is True and data["stop_reason"]) or
            (allow_partial and data["completed"] is False and data["stop_reason"] is None),
            f"{path}: run is incomplete")
    budget = float(data["budget_seconds"])
    require(math.isfinite(budget) and budget > 0, f"{path}: bad budget")
    steps, rows = [], []
    total = 0.0
    seen_full = set()
    for index, segment in enumerate(data["segments"]):
        stage, status = segment["stage"], segment["status"]
        require(stage in {"baseline", "full", "screen", "promotion"}, f"{path}: unknown stage")
        require((index == 0) == (stage == "baseline"), f"{path}: expected one initial baseline")
        charge = float(segment["charged_seconds"])
        require(math.isfinite(charge) and charge >= 0, f"{path}: bad segment charge")
        total += charge
        require(
            math.isclose(total, segment["cumulative_seconds"], abs_tol=1e-5),
            f"{path}: inconsistent cumulative cost at segment {index}",
        )
        eligible = segment["full_score_eligible"]
        require(isinstance(eligible, bool), f"{path}: malformed eligibility flag")
        if stage == "baseline":
            require(charge == 0, f"{path}: expected shared starting model at time zero")
        if arm in ("A", "B"):
            require(stage in {"baseline", "full"}, f"{path}: full-training arm contains screening")
        else:
            require(
                stage in {"baseline", "screen", "promotion"},
                f"{path}: screening arm contains a direct full run",
            )
        if stage == "screen":
            require(not eligible, f"{path}: unfinished candidate eligible as a full run")
        if eligible:
            require(status == "completed", f"{path}: incomplete candidate eligible as a full run")
            score = float(segment["score"])
            require(math.isfinite(score) and 0 <= score <= 1, f"{path}: invalid score")
            candidate_id = segment["candidate_id"]
            require(candidate_id not in seen_full, f"{path}: double-counted completed model")
            seen_full.add(candidate_id)
            if stage == "baseline":
                require(
                    score == data["baseline_score"] and total <= budget, f"{path}: bad baseline"
                )
            if total <= budget and (not steps or score > steps[-1][1]):
                steps.append((total, score))
        else:
            require(stage != "baseline", f"{path}: baseline must be eligible")
        require(steps, f"{path}: no eligible baseline")
        rows.append(
            {
                "task": task,
                "seed": seed,
                "arm": arm,
                "segment": index,
                **{
                    k: segment[k]
                    for k in (
                        "candidate_id",
                        "round",
                        "stage",
                        "status",
                        "score",
                        "full_score_eligible",
                        "charged_seconds",
                        "cumulative_seconds",
                    )
                },
                "within_budget": total <= budget,
                "best_within_budget": steps[-1][1],
            }
        )
    require(rows, f"{path}: missing all segment receipts")
    return Run(path, task, seed, arm, data["metric"], budget, steps, rows, data["stop_reason"])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_name(metric):
    return {"accuracy": "accuracy", "f1": "positive-class F1", "macro_f1": "macro-F1"}[metric]


def style_axis(ax):
    ax.grid(axis="y", color="#DDE2E5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B9C1C6")
    ax.tick_params(length=3, colors="#3E4950")
    ax.set_xlabel("GPU minutes spent after the starting model")


def mean_curves(ax, by_arm):
    seeds = len(by_arm["A"])
    all_runs = [r for runs in by_arm.values() for r in runs]
    ref = all_runs[0]
    start = max(r.steps[0][0] for r in all_runs)
    times = sorted({start, ref.budget, *(t for r in all_runs for t, _ in r.steps if t >= start)})
    baseline = 100 * np.mean([r.steps[0][1] for r in by_arm["A"]])
    ax.axhline(baseline, color="#888888", linestyle=(0, (2, 3)), lw=1, label="Starting model")
    grid = np.array(times)
    for arm, (name, color, line) in ARMS.items():
        scores = np.array([r.curve_at(grid) for r in by_arm[arm]]) * 100
        if seeds > 1:
            ax.fill_between(
                grid / 60,
                scores.min(0),
                scores.max(0),
                step="post",
                color=color,
                alpha=0.085,
                edgecolor="none",
            )
        ax.step(
            grid / 60,
            scores.mean(0),
            where="post",
            color=color,
            ls=line,
            lw=2.4,
            label=f"{arm}   {name}",
        )
    ax.set_xlim(0, ref.budget / 60)
    style_axis(ax)


def draw(task, by_arm, out):
    seeds = len(by_arm["A"])
    ref = by_arm["A"][0]
    title = TASKS.get(task, task)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=19)
    label = f"Best completed validation {metric_name(ref.metric)} (%)"
    ax.set_ylabel(label)
    ax.set_title(
        f"{seeds} matched seed{'s' if seeds != 1 else ''}"
        + ("   |   Bands show the observed seed range" if seeds > 1 else ""),
        fontsize=10,
        loc="left",
        color="#506069",
    )
    mean_curves(ax, by_arm)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        loc="upper left",
        bbox_to_anchor=(0, -0.20),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{task}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)

    # Each panel shows exactly when an actual arm stopped spending compute.
    fig, axes = plt.subplots(
        seeds,
        1,
        figsize=(7, 2.35 * seeds + 1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(f"{title} · individual runs", weight="bold")
    for idx, ax in enumerate(axes[:, 0]):
        for arm, (_, color, line) in ARMS.items():
            r = by_arm[arm][idx]
            end = min(r.budget, r.rows[-1]["cumulative_seconds"])
            xy = np.array([*r.steps, (end, r.score)])
            ax.step(xy[:, 0] / 60, 100 * xy[:, 1], where="post", color=color, ls=line, lw=1.8)
            ax.plot(end / 60, 100 * r.score, marker="o", markersize=3, color=color)
        ax.set_title(f"Seed {by_arm['A'][idx].seed}", loc="left", fontsize=10)
        style_axis(ax)
        if idx < seeds - 1:
            ax.set_xlabel("")
        ax.set_xlim(0, ref.budget / 60)
    axes[0, 0].legend(
        handles=[Line2D([], [], color=c, ls=l, label=a) for a, (_, c, l) in ARMS.items()],
        ncol=4,
        frameon=False,
        loc="lower right",
    )
    fig.supylabel(label)
    fig.savefig(out / f"{task}-seeds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def overview(groups, out):
    jobs = sorted(groups, key=lambda k: list(TASKS).index(k))
    fig, axes = plt.subplots(1, len(jobs), figsize=(4.2 * len(jobs), 4.6), squeeze=False)
    fig.subplots_adjust(left=0.067, right=0.985, bottom=0.30, top=0.76, wspace=0.34)
    fig.text(
        0.067,
        0.96,
        "How far does each workflow get with the same compute?",
        fontsize=17,
        ha="left",
        va="top",
        weight="bold",
    )
    n = len(groups[jobs[0]]["A"])
    fig.text(
        0.067,
        0.87,
        f"Mean across {n} matched seed{'s' if n != 1 else ''}"
        + ("  ·  Shading spans the observed seed range" if n > 1 else ""),
        fontsize=10,
        ha="left",
        va="top",
        color="#506069",
    )
    for ax, task in zip(axes[0], jobs, strict=True):
        rs = groups[task]
        mean_curves(ax, rs)
        ax.set_title(TASKS[task], loc="left", weight="bold", fontsize=12)
        ax.set_ylabel(f"Best validation {metric_name(rs['A'][0].metric)} (%)", fontsize=9.5)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("GPU minutes after starting model", fontsize=9.5)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        names[1:] + names[:1],
        bbox_to_anchor=(0.52, 0.075),
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"all-tasks.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def report(study, out, selected_task=None):
    protocol_path = study / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    study_id = protocol["study_id"]
    phash = fingerprint(protocol)
    targets, seeds = list(protocol["tasks"]), list(protocol["seeds"])
    require(targets and len(set(targets)) == len(targets), "Missing or duplicate tasks")
    require(seeds and len(set(seeds)) == len(seeds), "Missing or duplicate seeds")
    if selected_task is not None:
        require(selected_task in targets, f"Task {selected_task} is outside the protocol.")
        targets = [selected_task]
    scope = "study" if selected_task is None else f"task:{selected_task}"
    prior = out / "provenance.json"
    if prior.is_file():
        previous = json.loads(prior.read_text())
        require(
            previous.get("report_scope", "study") == scope and previous["protocol_hash"] == phash,
            "This output directory belongs to a different report. Use a separate --out.",
        )
    elif out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty report output directory or a matching existing report.")
    all_runs = {}
    for task in targets:
        require(task in TASKS, f"Unsupported task: {task}")
        grouped = {
            arm: [
                read_run(
                    study / "runs" / task / f"seed-{seed}" / arm / "summary.json",
                    study_id,
                    phash,
                    task,
                    seed,
                    arm,
                )
                for seed in seeds
            ]
            for arm in ARMS
        }
        budgets = {r.budget for rs in grouped.values() for r in rs}
        metrics = {r.metric for rs in grouped.values() for r in rs}
        require(len(budgets) == len(metrics) == 1, f"{task}: unequal budgets or metrics")
        for i, seed in enumerate(seeds):
            require(
                len({rs[i].steps[0] for rs in grouped.values()}) == 1,
                f"{task} seed {seed}: arms have different starting baseline or charge",
            )
        all_runs[task] = grouped

    out.mkdir(parents=True, exist_ok=True)
    html_parts = [
        (
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>ML experiment design comparison</title>'
            "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:950px;margin:32px auto;"
            "padding:0 22px;color:#233238}h1,h2{line-height:1.2}img{max-width:100%;height:auto}"
            "a{color:#005998}li{margin:6px 0}table{border-collapse:collapse}td,th{padding:5px 12px;"
            "text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}"
            "</style><main><h1>Which workflow uses training compute best?</h1>"
        ),
        (
            f"<p>Study {escape(study_id)}. The four workflows start with the same trained model "
            "within each seed. Zero minutes marks the shared starting model. Curves average matched seeds. The metric "
            "uses the final validation score of each fully trained candidate. Screening, promotion, "
            "and unsuccessful training all consume the plotted budget. A stopped arm retains its last "
            "eligible score through the common budget. Individual curves end at actual spend.</p>"
        ),
        (
            "<ul><li>A commits its plan up front and trains every candidate fully.</li>"
            "<li>B can change its next round after seeing results and trains every candidate fully.</li>"
            "<li>C commits its plan up front and promotes candidates by their screening score.</li>"
            "<li>D can change its next round after seeing results and promotes candidates by their "
            "screening score.</li></ul>"
        ),
    ]
    if selected_task is not None:
        html_parts.insert(
            1, f"<p><strong>Task report · {escape(TASKS[selected_task])}</strong></p>"
        )
    elif len(all_runs) > 1:
        overview(all_runs, out)
        html_parts.append(
            '<img alt="Mean validation curves for all tasks" src="all-tasks.png"><p><a href="all-tasks.pdf">All tasks on one slide (PDF)</a></p>'
        )
    rows, runs, paired = [], [], []
    sources = {}
    for task, grouped in all_runs.items():
        draw(task, grouped, out)
        html_parts += [
            (
                f'<h2>{escape(TASKS[task])}</h2><img src="{task}.png" alt="{task} step curves">'
                f'<p><a href="{task}.pdf">Vector PDF</a> · <a href="{task}-seeds.png">Individual seeds</a></p>'
                "<table><tr><th>Workflow</th><th>Final mean (%)</th><th>Gain over starting model (pp)</th>"
                "<th>Full candidates per seed</th></tr>"
            )
        ]
        for arm, rs in grouped.items():
            for r in rs:
                rows.extend(r.rows)
                with r.source.open("rb") as receipt:
                    sources[str(r.source.relative_to(study))] = hashlib.file_digest(
                        receipt, "sha256"
                    ).hexdigest()
                n = sum(
                    x["full_score_eligible"] and x["stage"] != "baseline" and x["within_budget"]
                    for x in r.rows
                )
                runs.append(
                    {
                        "task": task,
                        "seed": r.seed,
                        "arm": arm,
                        "metric": r.metric,
                        "budget_seconds": r.budget,
                        "spent_seconds": r.rows[-1]["cumulative_seconds"],
                        "baseline_score": r.steps[0][1],
                        "best_within_budget": r.score,
                        "gain_pp": 100 * (r.score - r.steps[0][1]),
                        "completed_candidates_in_budget": n,
                        "stop_reason": r.stop,
                        "receipt": os.path.relpath(r.source, out),
                    }
                )
            summary = runs[-len(rs) :]
            html_parts += [
                (
                    f"<tr><td>{arm}</td><td>{100 * np.mean([r.score for r in rs]):.2f}</td>"
                    f"<td>{np.mean([r['gain_pp'] for r in summary]):+.2f}</td>"
                    f"<td>{', '.join(str(r['completed_candidates_in_budget']) for r in summary)}</td></tr>"
                )
            ]
        html_parts += ["</table>"]
        for left, right in (("B", "A"), ("C", "A"), ("D", "B"), ("D", "C")):
            for a, b in zip(grouped[left], grouped[right], strict=True):
                paired.append(
                    {
                        "task": task,
                        "seed": a.seed,
                        "contrast": f"{left}-{right}",
                        "endpoint_difference_pp": 100 * (a.score - b.score),
                    }
                )
    for name, table in (("runs", runs), ("segments", rows), ("paired-seeds", paired)):
        write_csv(out / f"{name}.csv", table)
    html_parts += [
        (
            '<p><a href="runs.csv">Run summaries and source paths</a> · '
            '<a href="segments.csv">All charged training segments</a> · '
            '<a href="paired-seeds.csv">Within-seed differences</a></p></main></html>'
        )
    ]
    (out / "index.html").write_text("\n".join(html_parts))
    provenance = {
        "study_id": study_id,
        "report_scope": scope,
        "design_version": VERSION,
        "protocol_hash": phash,
        "receipt_sha256": sources,
        "seeds": seeds,
        "tasks": targets,
        "score": "best in-budget final validation score",
        "uncertainty": "observed min to max across the same seeds for every arm",
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--task",
        choices=sorted(TASKS),
        help="Only this task, with all seeds and arms. Use its own --out directory.",
    )
    args = parser.parse_args()
    report(args.study, args.out, args.task)
