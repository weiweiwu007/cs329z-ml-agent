"""Trainer and dry run: thin wrappers over the existing trusted training worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from rsi_ml.schemas import Recipe, TaskSpec
from rsi_ml.storage import write_json
from rsi_ml.tasks.base import INFRASTRUCTURE_EXIT_CODE, InfrastructureFault

DRY_RUN_SECONDS = 240
# Derived files that are exactly recomputable from the data, seed and settings. Their hashes stay
# in the trial's result.json; the bytes are dropped to keep the disk for logits and checkpoints.
DERIVED = ("train_tokens.npz", "validation_tokens.npz", "initial_state.pt")
MAX_CHECKPOINT_BYTES = 2 * 1024**3


def worker_env() -> dict:
    """The same credential-free environment the training worker gets."""
    keep = (
        "PATH",
        "TMPDIR",
        "CUDA_VISIBLE_DEVICES",
        "PYTHONPATH",
        "HOME",
        "LD_LIBRARY_PATH",
        "CUDA_DEVICE_ORDER",
        "NVIDIA_VISIBLE_DEVICES",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    return env


def dry_run(task: TaskSpec, recipe: Recipe, directory: Path) -> dict:
    """One batch forward and backward in a separate process. Returns {"ok": ..., ...}."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "task.json", task.model_dump(mode="json"))
    write_json(directory / "recipe.json", recipe.model_dump(mode="json"))
    command = [sys.executable, "-m", "rsi_ml.rsi.dryrun"]
    for name in ("task", "recipe"):
        command += [f"--{name}", str(directory / f"{name}.json")]
    command += ["--out", str(directory / "report.json")]
    with (directory / "stderr.log").open("wb") as stderr:
        try:
            code = subprocess.run(
                command,
                env=worker_env(),
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                timeout=DRY_RUN_SECONDS,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            report = {
                "ok": False,
                "error": f"One batch did not finish within {DRY_RUN_SECONDS} seconds.",
            }
            write_json(directory / "report.json", report)
            return report
    if code == INFRASTRUCTURE_EXIT_CODE or code < 0:
        raise InfrastructureFault(f"Dry-run worker stopped by the machine; see {directory}.")
    try:
        return json.loads((directory / "report.json").read_text())
    except (OSError, ValueError):
        raise InfrastructureFault(f"Dry run left no report; see {directory}/stderr.log.") from None


def _facts(curve: list[dict], metric: str, results: dict, time_limit: float) -> dict:
    if not curve:
        return {}
    last = curve[-1]
    losses = [row["validation_loss"] for row in curve]
    lowest = min(range(len(losses)), key=losses.__getitem__)
    facts = {
        "validation_score_final": last[metric],
        "train_accuracy_final": last["train_accuracy"],
        "validation_accuracy_final": last["accuracy"],
        "train_minus_validation_accuracy_final": last["train_accuracy"] - last["accuracy"],
        "train_loss_first_epoch": curve[0]["train_loss"],
        "train_loss_final": last["train_loss"],
        "validation_loss_lowest": losses[lowest],
        "validation_loss_lowest_epoch": curve[lowest]["epoch"],
        "validation_loss_final": losses[-1],
        "fraction_of_time_limit_used": results["gpu_seconds"] / time_limit,
    }
    if len(curve) > 1:
        facts["score_change_in_last_epoch"] = last[metric] - curve[-2][metric]
    return {key: float(f"{value:.5g}") for key, value in facts.items()}


def train(
    task: TaskSpec, recipe: Recipe, prepared: Path, trial_dir: Path, time_limit: float
) -> dict:
    """Train one model once. Returns everything the loop records about the run."""
    from rsi_ml.tasks.mlp import run_trial

    result = run_trial(task, recipe, prepared, trial_dir, time_limit)
    try:
        curve = json.loads((trial_dir / "learning_curve.json").read_text())
    except (OSError, ValueError):
        curve = []
    metric = task.metric
    scores = [row[metric] for row in curve]
    best = max(range(len(scores)), key=scores.__getitem__) if scores else None
    results = {
        "status": result.status,
        "error": result.error,
        "epochs_requested": recipe.epochs,
        "epochs_completed": len(curve),
        "cut_by_time_limit": result.status == "timeout",
        "gpu_seconds": round(result.compute_seconds, 3),
        "training_seconds": round(curve[-1]["training_seconds"], 3) if curve else 0.0,
        "seconds_per_epoch": round(curve[-1]["training_seconds"] / len(curve), 3) if curve else None,
        "parameter_count": result.parameter_count,
        "metric": metric,
        # Score: the metric at the last completed epoch, which is the checkpoint kept on disk.
        "score": scores[-1] if scores else None,
        "best_epoch_score": scores[best] if scores else None,
        "best_epoch": curve[best]["epoch"] if scores else None,
        "curve": curve,
    }
    results["facts"] = _facts(curve, metric, results, time_limit)
    removed = []
    for name in DERIVED:
        path = trial_dir / name
        if path.exists():
            path.unlink()
            removed.append(name)
    checkpoint = trial_dir / "checkpoint.pt"
    if checkpoint.exists() and checkpoint.stat().st_size > MAX_CHECKPOINT_BYTES:
        checkpoint.unlink()
        removed.append("checkpoint.pt")
    results["artifacts_removed"] = removed
    return results
