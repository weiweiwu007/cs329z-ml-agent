"""A screened and promoted model must match an uninterrupted run bit-for-bit."""

import json
import os

import numpy as np
import pytest
import torch
from test_adapters import cnn_task, text_task
from test_training import tiny_task

from rsi_ml.schemas import ArtifactPolicy
from rsi_ml.tasks.base import InfrastructureFault
from rsi_ml.tasks.mlp import file_hash
from rsi_ml.tasks.registry import prepare_task, run_trial


def assert_same_state(actual, expected):
    if isinstance(actual, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_same_state(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        for left, right in zip(actual, expected, strict=True):
            assert_same_state(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("family", ["mlp", "cnn", "text"])
def test_full_horizon_equals_screen_then_promotion(tmp_path, family):
    task = (
        tiny_task()
        if family == "mlp"
        else cnn_task(tmp_path)
        if family == "cnn"
        else text_task(tmp_path)
    )
    if os.environ.get("RSI_STAGE_TEST_CUDA") == "1":
        task.device = "cuda"
    if family == "mlp" and task.device == "cuda":
        # The demo adapter intentionally rejects synthetic_fixture on CUDA.
        # Exercise the real, hashed CSV path with a dedicated synthetic CSV instead.
        fields = {"kind": "local_csv"}
        rng = np.random.default_rng(73)
        for split in ("train", "validation", "test"):
            count = getattr(task.dataset, f"{split}_rows")
            features = rng.normal(size=(count, 4))
            labels = np.arange(count) % 2
            path = tmp_path / f"{split}.csv"
            np.savetxt(
                path,
                np.column_stack((features, labels)),
                delimiter=",",
                header="f1,f2,f3,f4,label",
                comments="",
                fmt=["%.9g"] * 4 + ["%d"],
            )
            fields[f"{split}_csv"], fields[f"{split}_sha256"] = str(path), file_hash(path)
        task.dataset = task.dataset.model_copy(update=fields)
    task.recipe_policy = "constraints"
    task.artifact_policy = ArtifactPolicy(retain_epoch_checkpoints=False, retain_epoch_logits=True)
    recipe = task.initial_recipe.model_copy(
        update={
            "epochs": 4,
            "dropout": 0.17,
            "sampling": "balanced",
            "schedule": "cosine",
        }
    )
    prepared, direct, screen, promotion = (
        tmp_path / name
        for name in (
            "prepared",
            "direct",
            "screen",
            "promotion",
        )
    )
    task.limits.per_trial_seconds = 90
    prepare_task(task, prepared)
    reference = run_trial(task, recipe, prepared, direct, 90, stop_after_epoch=4)
    first = run_trial(task, recipe, prepared, screen, 90, stop_after_epoch=2)
    assert reference.status == "completed", (direct / "stderr.log").read_text()
    assert first.status == "screened", (screen / "stderr.log").read_text()
    assert (
        first.metrics[task.metric]
        == json.loads((screen / "learning_curve.json").read_text())[-1][task.metric]
    )
    last = run_trial(task, recipe, prepared, promotion, 90, stop_after_epoch=4, resume_from=screen)
    assert last.status == "completed", (promotion / "stderr.log").read_text()
    for epoch in range(1, 5):
        epoch_file = f"epochs/epoch-{epoch:04d}.outputs.npz"
        source = screen if epoch <= 2 else promotion
        with np.load(direct / epoch_file) as expected, np.load(source / epoch_file) as actual:
            for key in expected.files:
                np.testing.assert_array_equal(expected[key], actual[key])
    assert last.metrics == reference.metrics
    first_curve = json.loads((direct / "learning_curve.json").read_text())
    resumed_curve = json.loads((promotion / "learning_curve.json").read_text())
    for row in first_curve + resumed_curve:
        row.pop("training_seconds")
    assert first_curve == resumed_curve

    def checkpoint(path):
        return torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)

    split, full = checkpoint(promotion), checkpoint(direct)
    assert_same_state(split, full)
    if family == "mlp":
        with (screen / "checkpoint.pt").open("ab") as stream:
            stream.write(b"tampered")
        with pytest.raises(InfrastructureFault):
            run_trial(
                task,
                recipe,
                prepared,
                tmp_path / "invalid",
                90,
                stop_after_epoch=4,
                resume_from=screen,
            )
