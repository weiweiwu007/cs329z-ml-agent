"""Figures and tables for the study (practice) and the exam (before and after the study)."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from rsi_ml.storage import read_json

from .tasks import TASKS

GREY, BLUE, LIGHT, RED = "#8c8c8c", "#2f5d8a", "#9db8d2", "#c0504d"


def _first_run_scores(directory: Path) -> list[float | None]:
    """One number per repeat: the best score of the exam rollout (one run, so that run's score)."""
    scores = []
    for path in sorted(directory.glob("seed-*/status.json"), key=lambda p: int(p.parent.name[5:])):
        status = read_json(path)
        if not status["finished"]:
            continue
        values = [row["score"] for row in status["runs"] if row["score"] is not None]
        scores.append(max(values) if values else None)
    return scores


def _mean(values: list[float | None]) -> float | None:
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def collect(out: Path) -> dict:
    studies = {}
    for path in sorted((out / "study").glob("*/playbook.json")):
        saved = read_json(path)
        runs = []
        for log in sorted(path.parent.glob("rollout-*/log.jsonl"), key=lambda p: int(p.parent.name[8:])):
            for line in log.read_text().splitlines():
                entry = json.loads(line)
                runs.append({"run": entry["run"], "score": entry["results"].get("score"),
                             "bullets": len((entry.get("playbook_after") or {}).get("bullets", [])),
                             "edits": len(entry.get("playbook_edits", []))})
        studies[saved["label"]] = {**saved, "runs": runs}
    exams = {}
    for task_dir in sorted((out / "exam").glob("*")):
        arms = {arm.name: _first_run_scores(arm) for arm in sorted(task_dir.iterdir()) if arm.is_dir()}
        start = out / "start" / task_dir.name / "results.json"
        exams[task_dir.name] = {
            "arms": arms, "start": read_json(start)["score"] if start.exists() else None,
        }
    return {"studies": studies, "exams": exams}


def _label_of(task: str, exams: dict, studies: dict) -> str | None:
    return next((label for label in studies if label in exams[task]["arms"]), None)


def _bars(axis, names, groups, colors):
    for position, (values, color) in enumerate(zip(groups, colors)):
        shown = [100 * value for value in values if value is not None]
        if shown:
            axis.bar(position, statistics.mean(shown), color=color, width=0.62, zorder=2)
            axis.scatter([position] * len(shown), shown, color="black", s=14, zorder=3)
            axis.annotate(f"{statistics.mean(shown):.1f}", (position, statistics.mean(shown)),
                          xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        failed = len(values) - len(shown)
        if failed:
            axis.annotate(f"{failed} failed", (position, axis.get_ylim()[0]), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=7, color=RED)
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.grid(axis="y", alpha=0.3, zorder=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _zoom(axis, groups, floor=None):
    values = [100 * value for group in groups for value in group if value is not None]
    if floor is not None:
        values.append(100 * floor)
    if values:
        low, high = min(values), max(values)
        pad = max(1.0, 0.15 * (high - low))
        axis.set_ylim(max(0, low - pad), min(100, high + 1.6 * pad))


def write_figures(out: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    found = collect(out)
    studies, exams = found["studies"], found["exams"]
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    rows, lines = [], ["# Exam: first training run on unseen tasks", "",
                       "| Task | Practice task | Before the study | After the study | Gain | Repeats (before; after) |",
                       "|---|---|---|---|---|---|"]
    pairs = [(task, _label_of(task, exams, studies)) for task in exams]
    pairs = [(task, label) for task, label in pairs if label and "barebone" in exams[task]["arms"]]
    if pairs:
        figure, axes = plt.subplots(1, len(pairs), figsize=(2.6 * len(pairs) + 0.6, 3.4), squeeze=False)
        for axis, (task, label) in zip(axes[0], pairs):
            before, after = exams[task]["arms"]["barebone"], exams[task]["arms"][label]
            _zoom(axis, [before, after])
            _bars(axis, ["Before\nthe study", "After\nthe study"], [before, after], [GREY, BLUE])
            axis.set_title(TASKS[task].get("title", task), fontsize=10)
            mean_before, mean_after = _mean(before), _mean(after)
            gain = None if None in (mean_before, mean_after) else 100 * (mean_after - mean_before)
            show = lambda values: " ".join("fail" if v is None else f"{100 * v:.1f}" for v in values)
            lines.append(
                f"| {task} | {studies[label]['task']} | "
                + " | ".join("-" if v is None else f"{100 * v:.2f}" for v in (mean_before, mean_after))
                + f" | {'-' if gain is None else f'{gain:+.2f}'} | {show(before)}; {show(after)} |"
            )
            for arm, values in exams[task]["arms"].items():
                for repeat, value in enumerate(values, 1):
                    rows.append({"task": task, "practice_task": studies[label]["task"], "arm": arm,
                                 "repeat": repeat, "score": value})
        axes[0][0].set_ylabel("Validation accuracy of the first training run (%)", fontsize=8)
        figure.suptitle("Exam on unseen tasks: one training run, before and after the study", fontsize=10)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        figure.savefig(reports / "exam.png", dpi=180)
        plt.close(figure)
    (reports / "EXAM.md").write_text("\n".join(lines) + "\n")
    with (reports / "exam.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["task", "practice_task", "arm", "repeat", "score"])
        writer.writeheader()
        writer.writerows(rows)

    if studies:
        figure, axes = plt.subplots(1, len(studies), figsize=(3.6 * len(studies) + 0.4, 3.2), squeeze=False)
        for axis, (label, saved) in zip(axes[0], studies.items()):
            scores = [None if run["score"] is None else 100 * run["score"] for run in saved["runs"]]
            xs = [x for x, score in enumerate(scores, 1) if score is not None]
            axis.plot(xs, [scores[x - 1] for x in xs], color=BLUE, marker="o", markersize=4)
            per = saved["runs_per_rollout"]
            for edge in range(per, len(scores), per):
                axis.axvline(edge + 0.5, color=GREY, linestyle="--", linewidth=0.8)
            axis.set_xticks(range(1, len(scores) + 1))
            axis.set_xlabel("Practice training run (dashed lines separate rollouts)", fontsize=8)
            axis.set_title(f"Study on {TASKS[saved['task']].get('title', saved['task'])}", fontsize=10)
            axis.grid(alpha=0.3)
        axes[0][0].set_ylabel("Validation accuracy of that run (%)", fontsize=8)
        figure.tight_layout()
        figure.savefig(reports / "study.png", dpi=180)
        plt.close(figure)

    # Inside the exam run: validation accuracy and loss after each epoch, before and after the study.
    def epoch_curves(task: str, arm: str, key: str) -> list[list[float]]:
        curves = []
        for log in sorted((out / "exam" / task / arm).glob("seed-*/log.jsonl")):
            lines = log.read_text().splitlines()
            if lines:
                curve = json.loads(lines[0])["results"].get("curve") or []
                curves.append([point[key] for point in curve if point.get(key) is not None])
        return [curve for curve in curves if curve]

    for key, name, label_y, scale in (("accuracy", "epochs.png", "Validation accuracy (%)", 100.0),
                                      ("validation_loss", "epochs-loss.png", "Validation loss", 1.0)):
        if not pairs:
            break
        figure, axes = plt.subplots(1, len(pairs), figsize=(2.9 * len(pairs) + 0.6, 3.3), squeeze=False)
        for axis, (task, label) in zip(axes[0], pairs):
            for arm, color, shown in (("barebone", GREY, "Before the study"), (label, BLUE, "After the study")):
                curves = epoch_curves(task, arm, key)
                for curve in curves:
                    axis.plot(range(1, len(curve) + 1), [scale * v for v in curve], color=color,
                              linewidth=0.7, alpha=0.45)
                longest = min((len(curve) for curve in curves), default=0)  # epochs every repeat reached
                mean = [statistics.mean(scale * c[i] for c in curves if len(c) > i) for i in range(longest)]
                if mean:
                    axis.plot(range(1, longest + 1), mean, color=color, linewidth=2.2, marker="o",
                              markersize=3.5, label=shown)
            axis.set_title(TASKS[task].get("title", task), fontsize=10)
            axis.set_xlabel("Epoch inside the exam run", fontsize=8)
            axis.xaxis.get_major_locator().set_params(integer=True)
            axis.grid(alpha=0.3)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        axes[0][0].set_ylabel(label_y, fontsize=8)
        axes[0][0].legend(fontsize=7, frameon=False)
        figure.suptitle("Exam run, epoch by epoch (thin lines: repeats; thick: mean)", fontsize=10)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        figure.savefig(reports / name, dpi=180)
        plt.close(figure)

    ablated = [(task, label) for task, label in pairs
               if any(arm.startswith(f"{label}-minus-") for arm in exams[task]["arms"])]
    if ablated:
        figure, axes = plt.subplots(1, len(ablated), figsize=(3.4 * len(ablated) + 0.6, 3.8), squeeze=False)
        table = ["# Ablations: the exam with one bullet removed", ""]
        for axis, (task, label) in zip(axes[0], ablated):
            arms = exams[task]["arms"]
            bullets = {bullet["id"]: bullet["text"] for bullet in studies[label]["bullets"]}
            names, groups, colors = ["Before"], [arms["barebone"]], [GREY]
            for number, bullet in enumerate(bullets, 1):
                arm = f"{label}-minus-{bullet}"
                if arm in arms:
                    names.append(f"No {number}"), groups.append(arms[arm]), colors.append(LIGHT)
            names.append("All"), groups.append(arms[label]), colors.append(BLUE)
            _zoom(axis, groups)
            _bars(axis, names, groups, colors)
            axis.set_title(TASKS[task].get("title", task), fontsize=10)
            full = _mean(arms[label])
            table += [f"## {task} (playbook `{label}`)", "", "| Removed bullet | Mean score | Change | Text |",
                      "|---|---|---|---|"]
            for number, (bullet, text) in enumerate(bullets.items(), 1):
                mean = _mean(arms.get(f"{label}-minus-{bullet}", []))
                if mean is not None and full is not None:
                    table.append(f"| {number} | {100 * mean:.2f} | {100 * (mean - full):+.2f} | {text} |")
            table.append("")
        axes[0][0].set_ylabel("Validation accuracy of the first training run (%)", fontsize=8)
        figure.suptitle("Exam with one playbook bullet removed", fontsize=10)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        figure.savefig(reports / "ablation.png", dpi=180)
        plt.close(figure)
        (reports / "ABLATION.md").write_text("\n".join(table) + "\n")
    return "\n".join(lines)
