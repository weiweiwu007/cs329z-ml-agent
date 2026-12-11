"""Screening report: one row per training run, one table row and one plot panel per task."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from rsi_ml.storage import read_json

from .tasks import RUNS_PER_ROLLOUT, TASKS


def _rollouts(out: Path, arm: str = "barebone") -> dict[str, dict[int, dict]]:
    found: dict[str, dict[int, dict]] = {}
    for name in TASKS:
        for path in sorted((out / "rollouts" / name).glob(f"seed-*/{arm}/status.json")):
            status = read_json(path)
            found.setdefault(name, {})[status["seed"]] = status
    return found


def _curve(status: dict) -> list[float | None]:
    """Best validation score so far, at run 0 (starting model) through the last finished run."""
    return [status["starting_score"], *[row["best_score_so_far"] for row in status["runs"]]]


def table(out: Path) -> list[dict]:
    rows = []
    for name, seeds in _rollouts(out).items():
        complete = [s for s in seeds.values() if s["runs_done"] == RUNS_PER_ROLLOUT]
        if not complete:
            rows.append({"task": name, "seeds_done": 0})
            continue
        curves = [_curve(status) for status in complete]
        start = curves[0][0]
        mean = [statistics.mean(c[k] for c in curves) for k in range(RUNS_PER_ROLLOUT + 1)]
        finals = [c[-1] for c in curves]
        gain = mean[-1] - start
        reach = [
            next((k for k in range(1, RUNS_PER_ROLLOUT + 1) if c[k] - start >= 0.9 * (c[-1] - start)), None)
            if c[-1] > start
            else None
            for c in curves
        ]
        seconds = [status["runs"][-1]["cumulative_gpu_seconds"] for status in complete]
        failed = sum(row["status"] != "completed" for status in complete for row in status["runs"])
        rows.append(
            {
                "task": name,
                "seeds_done": len(complete),
                "start": 100 * start,
                "after_run_1": 100 * mean[1],
                "after_run_2": 100 * mean[2],
                "after_run_3": 100 * mean[3],
                "after_run_6": 100 * mean[6],
                "gain_points": 100 * gain,
                "gain_after_run_3_points": 100 * (mean[6] - mean[3]),
                "share_of_gain_by_run_1": (mean[1] - start) / gain if gain > 0 else None,
                "share_of_gain_by_run_3": (mean[3] - start) / gain if gain > 0 else None,
                "seed_spread_points": 100 * (max(finals) - min(finals)),
                "seed_std_points": 100 * statistics.pstdev(finals) if len(finals) > 1 else None,
                "run_reaching_90pct_of_gain": reach,
                "mean_rollout_gpu_minutes": statistics.mean(seconds) / 60,
                "runs_not_completed": failed,
            }
        )
    return rows


def write_contrast(out: Path, names: list[str], label: str) -> Path:
    """The contrast plot for a chosen group of tasks only (copied settings from inside the group)."""
    out = Path(out)
    path = out / "reports" / f"contrast-{label}.png"
    _contrast(out, _rollouts(out), path, names)
    return path


def write_report(out: Path) -> str:
    out = Path(out)
    reports = out / "reports"
    reports.mkdir(exist_ok=True)
    found = _rollouts(out)
    with (reports / "runs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["task", "seed", "run", "status", "score", "best_epoch_score", "best_score_so_far",
             "epochs_completed", "gpu_seconds", "cumulative_gpu_seconds", "parameter_count",
             "check_errors"]
        )
        for name, seeds in found.items():
            for seed, status in sorted(seeds.items()):
                writer.writerow([name, seed, 0, "start", status["starting_score"], "", status["starting_score"], "", "", 0, "", ""])
                for row in status["runs"]:
                    writer.writerow(
                        [name, seed, row["run"].split(".")[1], row["status"], row["score"],
                         row["best_epoch_score"], row["best_score_so_far"], row["epochs_completed"],
                         row["gpu_seconds"], row["cumulative_gpu_seconds"], row["parameter_count"],
                         row["check_errors"]]
                    )
    rows = table(out)
    (reports / "table.json").write_text(json.dumps(rows, indent=1) + "\n")

    def cell(value, digits=2):
        if value is None:
            return ""
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    lines = [
        "# Barebone screening",
        "",
        "Validation accuracy in percent. Best so far, mean over finished seeds.",
        "",
        "| Task | Seeds | Start | Run 1 | Run 2 | Run 3 | Run 6 | Gain | Gain after run 3 | "
        "Seed spread | Run reaching 90% of gain | GPU min per rollout | Runs not completed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if not row["seeds_done"]:
            lines.append(f"| {row['task']} | 0 |" + " |" * 11)
            continue
        lines.append(
            "| " + " | ".join(
                [row["task"], str(row["seeds_done"]), cell(row["start"]), cell(row["after_run_1"]),
                 cell(row["after_run_2"]), cell(row["after_run_3"]), cell(row["after_run_6"]),
                 cell(row["gain_points"]), cell(row["gain_after_run_3_points"]),
                 cell(row["seed_spread_points"]), str(row["run_reaching_90pct_of_gain"]),
                 cell(row["mean_rollout_gpu_minutes"], 1), str(row["runs_not_completed"])]
            ) + " |"
        )
    (reports / "SCREEN.md").write_text("\n".join(lines) + "\n")
    _plot(found, reports / "screen.png")
    _contrast(out, found, reports / "contrast.png")
    return "\n".join(lines)


def _plot(found: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in TASKS if name in found]
    if not names:
        return
    columns = 3
    rows = -(-len(names) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.2 * rows), squeeze=False)
    shades = ["#1f4e79", "#5b9bd5", "#9aa5b1"]
    for axis, name in zip(axes.flat, names):
        for (seed, status), shade in zip(sorted(found[name].items()), shades):
            curve = [100 * value for value in _curve(status)]
            axis.plot(range(len(curve)), curve, marker="o", color=shade, label=f"seed {seed}")
            own = [row["score"] for row in status["runs"]]
            axis.scatter(
                [i + 1 for i, value in enumerate(own) if value is not None],
                [100 * value for value in own if value is not None],
                marker="x", color=shade, alpha=0.6,
            )
        kind = TASKS[name]["adapter"].split("_")[0].replace("cifar100", "cnn")
        axis.set_title(f"{name} ({kind})", fontsize=10)
        axis.set_xlabel("Training run (0 = starting model)")
        axis.set_ylabel("Best validation accuracy so far (%)")
        axis.set_xticks(range(RUNS_PER_ROLLOUT + 1))
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    for axis in list(axes.flat)[len(names):]:
        axis.axis("off")
    figure.suptitle("Barebone agent: lines = best so far, crosses = each run's own score", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _contrast(out: Path, found: dict, path: Path, only: list[str] | None = None) -> None:
    """Barebone best-so-far per seed, against one run that uses another task's best settings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    copied: dict[str, list[tuple[str, float]]] = {}
    for file in sorted((out / "transfer").glob("*/from-*/results.json")):
        result = read_json(file)
        if only and not (result["donor"] in only and result["recipient"] in only):
            continue
        if result["donor"] != result["recipient"] and result.get("score") is not None:
            copied.setdefault(result["recipient"], []).append((result["donor"], 100 * result["score"]))
    names = [name for name in (only or TASKS) if name in found and name in copied]
    if not names:
        return
    columns = min(3, len(names))
    rows = -(-len(names) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 3.3 * rows), squeeze=False)
    shades = ["#1f4e79", "#5b9bd5", "#9aa5b1"]
    for axis, name in zip(axes.flat, names):
        for (seed, status), shade in zip(sorted(found[name].items()), shades):
            curve = [100 * value for value in _curve(status)]
            axis.plot(range(len(curve)), curve, marker="o", color=shade, label=f"barebone, seed {seed}")
        if only:  # zoom on the climb: the starting model is far below everything else
            low = min(min(_curve(s)[1:]) for s in found[name].values())
            low = min(100 * low, *(score for _, score in copied[name]))
            high = max(100 * max(_curve(s)) for s in found[name].values())
            high = max(high, *(score for _, score in copied[name]))
            axis.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
        for position, (donor, score) in enumerate(copied[name]):
            axis.axhline(
                score, color="#c0504d", linestyle="--", linewidth=1.3,
                label="one run with another task's best settings" if position == 0 else None,
            )
            axis.annotate(
                f"from {donor}", (RUNS_PER_ROLLOUT, score), fontsize=6, color="#c0504d",
                ha="right", va="bottom",
            )
        axis.set_title(name, fontsize=10)
        axis.set_xlabel("Training run (0 = starting model)")
        axis.set_ylabel("Best validation accuracy so far (%)")
        axis.set_xticks(range(RUNS_PER_ROLLOUT + 1))
        if only:
            axis.set_xlim(0.7, RUNS_PER_ROLLOUT + 0.3)
        axis.grid(alpha=0.3)
    for axis in list(axes.flat)[len(names):]:
        axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.tight_layout(rect=(0, 0.07 / rows, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)
