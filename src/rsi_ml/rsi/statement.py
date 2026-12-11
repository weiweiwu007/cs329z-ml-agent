"""What the agent is told about a task, and how results are shown to it."""

from __future__ import annotations

from rsi_ml.schemas import Recipe, TaskSpec
from rsi_ml.tasks.registry import _FAMILY_NOTES, INACTIVE_FIELDS

KIND = {
    "mlp_classification": "MLP",
    "cifar100_classification": "CNN (residual network)",
    "text_classification": "Transformer (pretrained BERT encoder, fine-tuned)",
    "text_lora_classification": (
        "Transformer (pretrained BERT encoder, frozen; only LoRA add-ons and the classifier "
        "are trained)"
    ),
}
CURVE_KEYS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "accuracy",
    "macro_f1",
    "f1",
    "last_learning_rate",
    "training_seconds",
)
# The trainer logs validation metrics under bare names; the agent sees explicit ones.
RENAME = {
    "accuracy": "validation_accuracy",
    "macro_f1": "validation_macro_f1",
    "f1": "validation_f1",
}
FULL_CURVE_EPOCHS = 25


def editable_fields(task: TaskSpec) -> list[str]:
    return sorted(set(Recipe.model_fields) - INACTIVE_FIELDS[task.adapter])


def settings_of(task: TaskSpec, recipe: Recipe) -> dict:
    data = recipe.model_dump(mode="json")
    return {name: data[name] for name in editable_fields(task)}


def recipe_from(task: TaskSpec, settings: dict) -> Recipe:
    """Inactive fields keep the starting model's value; the agent supplies every other field."""
    base = task.initial_recipe.model_dump(mode="json")
    inactive = {name: base[name] for name in INACTIVE_FIELDS[task.adapter]}
    return Recipe.model_validate({**inactive, **settings}, strict=True)


def shown_curve(curve: list[dict]) -> list[dict]:
    """Every epoch for short runs; ten evenly spaced epochs (first and last kept) otherwise."""
    if len(curve) > FULL_CURVE_EPOCHS:
        step = (len(curve) - 1) / 9
        curve = [curve[round(i * step)] for i in range(10)]
    return [
        {
            RENAME.get(key, key): (row[key] if key == "epoch" else float(f"{row[key]:.5g}"))
            for key in CURVE_KEYS
            if key in row
        }
        for row in curve
    ]


def shown_results(results: dict) -> dict:
    keys = (
        "status",
        "error",
        "epochs_requested",
        "epochs_completed",
        "cut_by_time_limit",
        "gpu_seconds",
        "seconds_per_epoch",
        "parameter_count",
        "score",
        "best_epoch_score",
        "best_epoch",
    )
    shown = {key: results.get(key) for key in keys}
    shown["curve"] = shown_curve(results.get("curve", []))
    return shown


def task_statement(task: TaskSpec, info: dict, start_results: dict, runs: int) -> dict:
    schema = Recipe.model_json_schema()["properties"]
    notes = [
        _FAMILY_NOTES[task.adapter],
        *info.get("notes", []),
        "epochs is the number of epochs for this run; it cannot exceed max_epochs_per_run.",
        "momentum applies only to sgd; keep it 0 with adamw.",
        "warmup_fraction applies to every schedule; decay_fraction applies only to schedule wsd "
        "(warmup, stable, decay), where warmup_fraction plus decay_fraction cannot exceed 1.",
        "Schema limits: at most 16 hidden layers, each width 1 to 8192; CNN 1 to 6 stages, "
        "widths up to 2048, at most 64 blocks per stage.",
        "If hidden_sizes is empty, keep activation at the starting model's value"
        + (
            ", and also dropout and normalization: they have no effect in a linear model."
            if task.adapter == "mlp_classification"
            else ": it affects only classifier layers."
        ),
    ]
    return {
        "name": task.task_id,
        "description": info["description"],
        "model_kind": KIND[task.adapter],
        "data": {
            "train_rows": task.dataset.train_rows,
            "validation_rows": task.dataset.validation_rows,
            "input": info["input"],
            "classes": task.dataset.num_classes,
        },
        "metric": f"{task.metric} on the validation split; higher is better",
        "limits": {
            "training_runs_per_rollout": runs,
            "max_epochs_per_run": task.limits.max_epochs,
            "time_limit_seconds_per_run": task.limits.per_trial_seconds,
            "model_size": "no limit; GPU memory and the time limit are the only ceilings",
            "hardware": "one GPU, one model at a time",
        },
        "settings_fields": {name: schema[name] for name in editable_fields(task)},
        "settings_notes": notes,
        "starting_model": {
            "settings": settings_of(task, task.initial_recipe),
            "results": shown_results(start_results),
        },
    }
