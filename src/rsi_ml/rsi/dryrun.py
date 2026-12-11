"""Dry-run worker: build the proposed model and push one batch through it, forward and backward.

Runs in its own process on the GPU so an out-of-memory error cannot hurt the loop. Uses random
inputs of the real shape and the proposed batch size; it reads no dataset and trains nothing.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rsi_ml.schemas import Recipe, TaskSpec
from rsi_ml.tasks.base import INFRASTRUCTURE_EXIT_CODE


def one_batch(task: TaskSpec, recipe: Recipe) -> dict:
    import torch

    from rsi_ml.tasks.registry import build_model, counted_parameters, image_side

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(task.seed)
    device = task.device
    model = build_model(task, recipe).to(device)
    batch = min(recipe.batch_size, task.dataset.train_rows)
    if task.adapter == "mlp_classification":
        x = torch.randn(batch, task.dataset.input_dim, device=device)
    elif task.adapter == "cifar100_classification":
        side = image_side(task)
        x = torch.randn(batch, 3, side, side, device=device)
    else:
        ids = torch.randint(0, 1000, (batch, recipe.max_length), device=device)
        x = {
            "input_ids": ids,
            "token_type_ids": torch.zeros_like(ids),
            "attention_mask": torch.ones_like(ids),
        }
    y = torch.randint(0, task.dataset.num_classes, (batch,), device=device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters: every layer is frozen and there is no head.")
    kwargs = {"lr": recipe.learning_rate, "weight_decay": recipe.weight_decay}
    optimizer = (
        torch.optim.AdamW(parameters, **kwargs)
        if recipe.optimizer == "adamw"
        else torch.optim.SGD(parameters, momentum=recipe.momentum, **kwargs)
    )
    started = time.monotonic()
    model.train()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(
            model(x), y, label_smoothing=recipe.label_smoothing
        )
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = (time.monotonic() - started) / 2
    steps = -(-task.dataset.train_rows // batch)
    return {
        "ok": True,
        "seconds_per_step": seconds,
        "steps_per_epoch": steps,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "parameter_count": counted_parameters(task, model),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("task", "recipe", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    from rsi_ml.worker import is_infrastructure_fault

    try:
        report = one_batch(
            TaskSpec.model_validate_json(args.task.read_text()),
            Recipe.model_validate_json(args.recipe.read_text()),
        )
    except Exception as error:  # noqa: BLE001 - every model failure is reported to the agent.
        if is_infrastructure_fault(error):
            raise SystemExit(INFRASTRUCTURE_EXIT_CODE) from None
        text = str(error).strip().split("\n")[0][:400]
        report = {"ok": False, "error": f"{type(error).__name__}: {text}"}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
