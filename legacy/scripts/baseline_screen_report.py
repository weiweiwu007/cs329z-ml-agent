"""Report saved baseline runs without training, model imports, or API calls.

python scripts/baseline_screen_report.py --study studies/NAME --out output/NAME
Only final-epoch validation scores are summarized. Original receipts, scheduler
records, and every available learning-curve field are preserved in the exports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PRIMARY = {"cifar100": "accuracy", "sst2": "accuracy", "mrpc": "f1"}
TITLES = {"cifar100": "CIFAR-100 / CNN", "sst2": "SST-2 / BERT-Tiny", "mrpc": "MRPC / BERT-Tiny"}
METRIC_LABELS = {"accuracy": "Validation accuracy", "f1": "Validation positive-class F1"}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def cell(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "" if value is None else value


def csv_file(path: Path, rows: list[dict], first: list[str]) -> None:
    fields = list(dict.fromkeys([*first, *(key for row in rows for key in row)]))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)


def collect(study: Path):
    sources = {}

    def read(path: Path, default):
        if not path.exists():
            return default
        raw = path.read_bytes()
        sources[str(path.relative_to(study))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    study_record = read(study / "study.json", {})
    scheduler_record = read(study / "status" / "baselines.json", {})
    jobs = scheduler_record.get("jobs", {})
    cases = {
        (task, int(seed))
        for task, spec in study_record.get("tasks", {}).items()
        for seed in spec.get("seeds", [])
    }
    for job_id in jobs:
        match = re.fullmatch(r"(.+)\.seed-(\d+)\.baseline", job_id)
        if match:
            cases.add((match[1], int(match[2])))
    for directory in (study / "runs").glob("*/seed-*/baseline"):
        match = re.fullmatch(r"seed-(\d+)", directory.parent.name)
        if match:
            cases.add((directory.parent.parent.name, int(match[1])))
    if not cases:
        raise ValueError("No baseline cases found in study.json, scheduler status, or runs/.")

    summaries, curves, originals, warnings = [], [], [], []
    for task, seed in sorted(cases):
        directory = study / "runs" / task / f"seed-{seed}" / "baseline"
        receipt = read(directory / "baseline.json", {})
        trace = read(directory / "trial-0000" / "learning_curve.json", [])
        job = jobs.get(f"{task}.seed-{seed}.baseline", {})
        result = receipt.get("result", {})
        metrics = result.get("metrics", {})
        metric = receipt.get("metric", PRIMARY.get(task))
        if not metric:
            raise ValueError(f"No primary metric declared for {task}; no metric will be guessed.")
        state = result.get("status") or job.get("state", "pending")
        if not receipt and state in {"completed", "done_before"}:
            state = "missing_receipt"
        score = metrics.get(metric)
        if state == "completed" and not number(score):
            warnings.append(f"{task} seed {seed}: completed receipt lacks a finite {metric} score.")
            state = "invalid_score"
        if state == "completed" and not trace:
            warnings.append(f"{task} seed {seed}: completed receipt has no learning curve.")
        epochs = (
            trace[-1].get("epoch")
            if trace
            else result.get("diagnostics", {}).get("epochs_completed")
        )
        row = {
            "task": task,
            "seed": seed,
            "status": state,
            "metric": metric,
            "final_validation_score": score,
            "accuracy": metrics.get("accuracy"),
            "f1": metrics.get("f1"),
            "macro_f1": metrics.get("macro_f1"),
            "validation_loss": metrics.get("validation_loss"),
            "compute_seconds": result.get("compute_seconds"),
            "wall_seconds": job.get("seconds"),
            "training_seconds": result.get("training_seconds"),
            "startup_seconds": result.get("startup_seconds"),
            "epochs": epochs,
            "parameters": result.get("parameter_count"),
            "scheduler_state": job.get("state"),
            "error": result.get("error") or job.get("error"),
            "receipt_path": str((directory / "baseline.json").relative_to(study)),
            **{f"metric.{key}": value for key, value in metrics.items()},
            **{f"diagnostic.{key}": value for key, value in result.get("diagnostics", {}).items()},
        }
        summaries.append(row)
        for index, point in enumerate(trace):
            curves.append(
                {
                    "task": task,
                    "seed": seed,
                    "run_status": state,
                    "primary_metric": metric,
                    "point_index": index,
                    **point,
                }
            )
        originals.append(
            {"task": task, "seed": seed, "receipt": receipt, "scheduler": job, "curve": trace}
        )
        if (
            trace
            and state == "completed"
            and number(trace[-1].get(metric))
            and not math.isclose(score, trace[-1][metric], rel_tol=1e-9, abs_tol=1e-12)
        ):
            warnings.append(
                f"{task} seed {seed}: receipt and final curve score differ; report uses receipt."
            )
    return summaries, curves, originals, sources, warnings, study_record, scheduler_record


def draw_task(task: str, rows: list[dict], curves: list[dict], path: Path) -> None:
    metrics = {row["metric"] for row in rows}
    if len(metrics) != 1:
        raise ValueError(f"{task} has inconsistent primary metrics: {sorted(metrics)}")
    metric = metrics.pop()
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = plt.get_cmap("tab10")
    for index, row in enumerate(rows):
        color = colors(index % 10)
        label = f"Seed {row['seed']}" + (
            "" if row["status"] == "completed" else f" ({row['status']})"
        )
        points = [
            point for point in curves if point["task"] == task and point["seed"] == row["seed"]
        ]
        for field, style, suffix in (
            ("train_loss", "-", "train"),
            ("validation_loss", "--", "validation"),
        ):
            valid = [
                point for point in points if number(point.get("epoch")) and number(point.get(field))
            ]
            if valid:
                axes[0].plot(
                    [p["epoch"] for p in valid],
                    [p[field] for p in valid],
                    color=color,
                    linestyle=style,
                    linewidth=1.6,
                    label=f"{label}: {suffix}",
                )
        for ax, xfield in ((axes[1], "epoch"), (axes[2], "training_seconds")):
            valid = [
                point for point in points if number(point.get(xfield)) and number(point.get(metric))
            ]
            if valid:
                ax.plot(
                    [p[xfield] for p in valid],
                    [p[metric] for p in valid],
                    color=color,
                    linewidth=1.8,
                    label=label,
                )
                ax.plot(
                    valid[-1][xfield],
                    valid[-1][metric],
                    color=color,
                    marker="o" if row["status"] == "completed" else "x",
                    markersize=5,
                )
    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(
        title="Validation score by epoch", xlabel="Epoch", ylabel=METRIC_LABELS.get(metric, metric)
    )
    axes[2].set(
        title="Validation score by elapsed training time",
        xlabel="Cumulative training_seconds (s)",
        ylabel=METRIC_LABELS.get(metric, metric),
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        handles, _labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, frameon=False)
        else:
            ax.text(
                0.5, 0.5, "No recorded epochs yet", ha="center", va="center", transform=ax.transAxes
            )
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.suptitle(TITLES.get(task, task) + " — baseline screening", fontsize=15)
    figure.text(
        0.5,
        0.015,
        "Train loss is running train-mode loss; validation loss is eval-mode. "
        "Dots mark final epochs, not best-epoch selection. Crosses mark partial runs.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.055, 1, 0.95))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def format_value(value, *, percent=False):
    if not number(value):
        return "—"
    return f"{value * 100:.2f}%" if percent else f"{value:,.2f}"


def average(rows, field, *, percent=False):
    values = [row[field] for row in rows if number(row.get(field))]
    if not values:
        return "—"
    mean = format_value(statistics.mean(values), percent=percent)
    if len(values) == 1:
        return f"{mean} (n=1; SD undefined)"
    sd = statistics.stdev(values) * (100 if percent else 1)
    return f"{mean} ± {sd:.2f}{' pp' if percent else ''} (n={len(values)})"


def report(rows, tasks, warnings):
    done = [row for row in rows if row["status"] == "completed"]
    text = [
        "# CNN and transformer baseline screening",
        "",
        f"Completed: **{len(done)}/{len(rows)} baselines**. Scores are final-epoch validation results; no test scores are used.",
        "",
        "| Task | Seed | Status | Primary metric | Final score | Accuracy | F1 | Compute (s) | Wall (s) | Epochs | Parameters |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        text.append(
            "| "
            + " | ".join(
                [
                    row["task"],
                    str(row["seed"]),
                    row["status"],
                    row["metric"],
                    format_value(row["final_validation_score"], percent=True),
                    format_value(row["accuracy"], percent=True),
                    format_value(row["f1"], percent=True),
                    format_value(row["compute_seconds"]),
                    format_value(row["wall_seconds"]),
                    str(int(row["epochs"])) if number(row["epochs"]) else "—",
                    f"{row['parameters']:,}" if number(row["parameters"]) else "—",
                ]
            )
            + " |"
        )
    text.extend(
        [
            "",
            "## Across seeds (completed baselines only)",
            "",
            "Sample standard deviations describe these seeds; they are not confidence intervals.",
            "",
            "| Task | Completed / expected | Final validation score, mean ± SD | Accuracy, mean ± SD | F1, mean ± SD | Compute seconds, mean ± SD | Wall seconds, mean ± SD |",
            "|---|---:|---|---|---|---|---|",
        ]
    )
    for task in tasks:
        mine = [row for row in done if row["task"] == task]
        expected = sum(row["task"] == task for row in rows)
        text.append(
            f"| {task} | {len(mine)}/{expected} | "
            + " | ".join(
                [
                    average(mine, "final_validation_score", percent=True),
                    average(mine, "accuracy", percent=True),
                    average(mine, "f1", percent=True),
                    average(mine, "compute_seconds"),
                    average(mine, "wall_seconds"),
                ]
            )
            + " |"
        )
    text.extend(["", "## Learning curves", ""])
    for task in tasks:
        text.extend(
            [f"![{TITLES.get(task, task)} learning curves]({task}_learning_curves.png)", ""]
        )
    text.extend(
        [
            "## Reading the measurements",
            "",
            "- Each baseline uses its fixed recipe. No agent optimization, best-epoch selection, or test evaluation is performed by this report.",
            "- Train loss and accuracy are running measurements in training mode. Validation metrics are computed in evaluation mode after each epoch.",
            "- `compute_seconds` is the charged worker interval after startup; it includes recipe preparation, training, validation and checkpoint work. `wall_seconds` is the scheduler's full job duration, including setup and startup.",
            "- The curve's `training_seconds` begins immediately before the epoch loop, includes validation and preceding checkpoint work, and is not identical to total charged compute.",
            "- Failed, pending or partial runs remain visible but are excluded from completed-run means. Missing measurements stay missing.",
            "- `summary.csv` retains all reported metrics and diagnostics; `curves.csv` retains every available epoch field. `source_records.json` preserves full receipts, scheduler records and curves. `provenance.json` records input/output hashes.",
        ]
    )
    if warnings:
        text.extend(["", "## Data warnings", "", *(f"- {warning}" for warning in warnings)])
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study, output = args.study.resolve(), args.out.resolve()
    if output == study or output == study / "runs" or (study / "runs") in output.parents:
        parser.error("Use a derived-output directory outside the raw runs/ tree.")
    rows, curves, originals, sources, warnings, study_record, scheduler = collect(study)
    output.mkdir(parents=True, exist_ok=True)
    tasks = sorted({row["task"] for row in rows})
    csv_file(
        output / "summary.csv", rows, ["task", "seed", "status", "metric", "final_validation_score"]
    )
    csv_file(
        output / "curves.csv",
        curves,
        ["task", "seed", "run_status", "primary_metric", "point_index", "epoch"],
    )
    (output / "source_records.json").write_text(
        json.dumps(
            {
                "study": study_record,
                "scheduler": scheduler,
                "runs": originals,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    for task in tasks:
        draw_task(
            task,
            [row for row in rows if row["task"] == task],
            curves,
            output / f"{task}_learning_curves.png",
        )
    (output / "report.md").write_text(report(rows, tasks, warnings))
    names = [
        "summary.csv",
        "curves.csv",
        "source_records.json",
        "report.md",
        *(f"{task}_learning_curves.png" for task in tasks),
    ]
    provenance = {
        "created_utc": datetime.now(UTC).isoformat(),
        "study": str(study),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "input_sha256": sources,
        "output_sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in names
        },
        "score_selection": "receipt final epoch; completed runs only for aggregate statistics",
        "sample_standard_deviation": True,
        "test_data_used": False,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(output / "report.md"),
                "runs": len(rows),
                "completed": sum(row["status"] == "completed" for row in rows),
                "warnings": warnings,
            }
        )
    )


if __name__ == "__main__":
    main()
