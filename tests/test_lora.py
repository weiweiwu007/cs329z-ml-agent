"""LoRA-only text adaptation on the tiny local BERT fixture: no project data, hub, API or GPU."""

import json
import math
from pathlib import Path
from typing import get_args

import pytest
import torch
from test_adapters import text_task
from torch import nn

from rsi_ml.schemas import LORA_FIELDS, LoraTarget, Recipe, digest
from rsi_ml.tasks.lora import TARGET_PATHS, LoraLinear
from rsi_ml.tasks.registry import (
    INACTIVE_FIELDS,
    build_model,
    parameter_count,
    prepare_task,
    run_trial,
    score_test,
    validate_recipe,
)

LORA = {
    "lora_rank": 4,
    "lora_alpha": 8.0,
    "lora_dropout": 0.0,
    "lora_targets": ["query", "value"],
    "lora_layers": [0, 1],
}
LAYER = "encoder.encoder.layer."
# Fixture encoder: 2 layers, hidden width 8, feed-forward width 16, 2 classes.
# Four wrapped 8x8 matrices at rank 4 are 4 * 4 * (8 + 8) = 256 weights; the head is 8 * 2 + 2.
TRAINED = 256 + 18


def lora_task(tmp_path, **settings):
    task = text_task(tmp_path).model_copy(
        update={"adapter": "text_lora_classification", "recipe_policy": "constraints"}
    )
    task.initial_recipe = task.initial_recipe.model_copy(update={**LORA, **settings})
    return task


def full_finetuning(task):
    """The same task under the existing adapter, which has no LoRA settings."""
    plain = task.model_copy(update={"adapter": "text_classification"})
    plain.initial_recipe = task.initial_recipe.model_copy(update=dict.fromkeys(LORA_FIELDS))
    return plain


def wrapped(model) -> set[str]:
    return {name for name, module in model.named_modules() if isinstance(module, LoraLinear)}


def batch(rows=3, length=8):
    ids = torch.randint(0, 8, (rows, length), generator=torch.Generator().manual_seed(0))
    return {
        "input_ids": ids,
        "token_type_ids": torch.zeros_like(ids),
        "attention_mask": torch.ones_like(ids),
    }


def without_add_ons(state: dict) -> dict:
    """Encoder weights under their pretrained names: add-ons and head dropped, wrappers undone."""
    return {
        name.replace(".base.", "."): value
        for name, value in state.items()
        if "lora_" not in name and not name.startswith("classifier.")
    }


def test_lora_linear_follows_the_formula():
    torch.manual_seed(0)
    base = nn.Linear(6, 5)
    layer = LoraLinear(base, rank=3, alpha=7.5, dropout=0.0)
    assert layer.lora_A.weight.shape == (3, 6) and layer.lora_B.weight.shape == (5, 3)
    assert layer.lora_A.bias is None and layer.lora_B.bias is None
    # Kaiming-uniform with a = sqrt(5) draws from [-1/sqrt(fan_in), 1/sqrt(fan_in)].
    assert 0 < layer.lora_A.weight.abs().max() <= 1 / math.sqrt(6)
    assert torch.count_nonzero(layer.lora_B.weight) == 0
    x = torch.randn(4, 6)
    assert torch.equal(layer(x), base(x))
    nn.init.normal_(layer.lora_B.weight)
    expected = base(x) + (7.5 / 3) * (x @ layer.lora_A.weight.T @ layer.lora_B.weight.T)
    torch.testing.assert_close(layer(x), expected)
    # Dropout sits on the add-on's input: evaluation is exact, the frozen path is never dropped.
    noisy = LoraLinear(nn.Linear(6, 5), rank=3, alpha=7.5, dropout=0.5)
    assert isinstance(noisy.lora_dropout, nn.Dropout) and noisy.lora_dropout.p == 0.5
    assert torch.equal(noisy.train()(x), noisy.base(x))  # B is zero, so nothing is added yet.
    LoraLinear(nn.Linear(6, 5), rank=5, alpha=1.0, dropout=0.0)
    with pytest.raises(ValueError, match="layer width 5"):
        LoraLinear(nn.Linear(6, 5), rank=6, alpha=1.0, dropout=0.0)


def test_only_lora_and_classifier_parameters_require_grad(tmp_path):
    task = lora_task(tmp_path)
    model = build_model(task, task.initial_recipe, pretrained=True)
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    add_ons = {f"{name}.lora_{side}.weight" for name in wrapped(model) for side in "AB"}
    head = {f"classifier.{name}" for name, _ in model.classifier.named_parameters()}
    assert len(add_ons) == 8 and head
    assert trained == add_ons | head
    # Frozen: embeddings, LayerNorms, biases, unwrapped matrices and the wrapped base weights.
    bases = {f"{name}.base.{part}" for name in wrapped(model) for part in ("weight", "bias")}
    assert bases < frozen
    assert any("embeddings" in name for name in frozen)
    assert any("LayerNorm" in name for name in frozen)
    assert LAYER + "0.attention.self.key.weight" in frozen
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == TRAINED
    assert parameter_count(task, task.initial_recipe) == TRAINED
    # The existing adapter still counts every parameter and still trains its encoder.
    plain = full_finetuning(task)
    everything = build_model(plain, plain.initial_recipe)
    assert all(p.requires_grad for p in everything.parameters())
    assert parameter_count(plain, plain.initial_recipe) == sum(
        p.numel() for p in everything.parameters()
    )


def test_base_weights_are_bit_identical_after_optimizer_steps(tmp_path):
    from transformers import BertModel

    task = lora_task(tmp_path, lora_targets=sorted(TARGET_PATHS), lora_dropout=0.1)
    torch.manual_seed(0)
    model = build_model(task, task.initial_recipe, pretrained=True)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    parameters = [p for p in model.parameters() if p.requires_grad]
    # Weight decay too: it must not reach a frozen weight either.
    optimizer = torch.optim.AdamW(parameters, lr=0.05, weight_decay=0.1)
    x, y = batch(), torch.tensor([0, 1, 0])
    model.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert not torch.equal(p, before[name]), name
        else:
            assert p.grad is None and torch.equal(p, before[name]), name
    # And they are the checkpoint's weights, not merely unchanged ones.
    pretrained = BertModel.from_pretrained(
        task.text_model.local_path, local_files_only=True, add_pooling_layer=False
    ).state_dict()
    kept = without_add_ons({f"encoder.{k}": v for k, v in model.encoder.state_dict().items()})
    assert kept.keys() == {f"encoder.{name}" for name in pretrained}
    for name, value in pretrained.items():
        assert torch.equal(kept[f"encoder.{name}"], value), name


def test_with_b_at_zero_the_output_equals_the_base_model(tmp_path):
    task = lora_task(tmp_path, lora_targets=sorted(TARGET_PATHS))
    plain = full_finetuning(task)
    torch.manual_seed(5)
    base = build_model(plain, plain.initial_recipe, pretrained=True)
    torch.manual_seed(5)
    lora = build_model(task, task.initial_recipe, pretrained=True)
    assert len(wrapped(lora)) == 12
    # Same seed, same classifier: the add-ons are created after it.
    for ours, theirs in zip(lora.classifier.parameters(), base.classifier.parameters()):
        assert torch.equal(ours, theirs)
    x = batch()
    base.eval()
    lora.eval()
    with torch.no_grad():
        assert torch.equal(lora(x), base(x))
        for module in lora.modules():
            if isinstance(module, LoraLinear):
                nn.init.normal_(module.lora_B.weight)
        assert not torch.allclose(lora(x), base(x))


def test_layers_and_targets_choose_the_wrapped_modules(tmp_path):
    assert set(TARGET_PATHS) == set(get_args(LoraTarget))
    task = lora_task(tmp_path)

    def placed(**settings):
        model = build_model(task, task.initial_recipe.model_copy(update=settings))
        assert {f"encoder.{name}" for name in model.lora_modules} == wrapped(model)
        return wrapped(model)

    attention = "{}.attention.self.{}"
    assert placed() == {LAYER + attention.format(i, m) for i in (0, 1) for m in ("query", "value")}
    assert placed(lora_layers=[1]) == {LAYER + attention.format(1, m) for m in ("query", "value")}
    assert placed(lora_layers=[0], lora_targets=["key"]) == {LAYER + attention.format(0, "key")}
    assert placed(lora_layers=[1], lora_targets=["attention_output", "feedforward_output"]) == {
        LAYER + "1.attention.output.dense",
        LAYER + "1.output.dense",
    }
    assert placed(lora_layers=[0], lora_targets=sorted(TARGET_PATHS)) == {
        LAYER + "0." + path for path in TARGET_PATHS.values()
    }
    # The feed-forward matrices are 8 -> 16 and 16 -> 8; the add-on takes each one's shape.
    model = build_model(
        task, task.initial_recipe.model_copy(update={"lora_targets": ["feedforward_intermediate"]})
    )
    add_on = model.encoder.encoder.layer[0].intermediate.dense
    assert add_on.lora_A.weight.shape == (4, 8) and add_on.lora_B.weight.shape == (16, 4)


def test_recipe_schema_for_lora_fields():
    plain = {
        "hidden_sizes": [],
        "activation": "gelu",
        "normalization": "none",
        "dropout": 0.1,
        "optimizer": "adamw",
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "batch_size": 32,
        "epochs": 2,
        "schedule": "cosine",
        "warmup_fraction": 0.1,
        "decay_fraction": 0.2,
    }
    # Every existing recipe keeps its meaning: the LoRA fields default to "not used".
    assert {name: getattr(Recipe(**plain), name) for name in LORA_FIELDS} == dict.fromkeys(
        LORA_FIELDS
    )
    for bad in (
        {"lora_rank": 0},
        {"lora_rank": 2.5},
        {"lora_alpha": 0},
        {"lora_alpha": float("inf")},
        {"lora_dropout": 1.0},
        {"lora_targets": []},
        {"lora_targets": ["dense"]},
        {"lora_targets": ["query", "query"]},
        {"lora_layers": []},
        {"lora_layers": [0, 0]},
        {"lora_layers": [-1]},
    ):
        with pytest.raises(ValueError):
            Recipe.model_validate({**plain, **LORA, **bad}, strict=True)
    # Rank and alpha are not menus: any integer rank, any positive alpha.
    free = Recipe.model_validate({**plain, **LORA, "lora_rank": 37, "lora_alpha": 0.3}, strict=True)
    assert (free.lora_rank, free.lora_alpha) == (37, 0.3)
    # Placement is a set: one stored order, so the same choice is recognised as a repeat.
    one = Recipe.model_validate(
        {**plain, **LORA, "lora_targets": ["value", "key"], "lora_layers": [1, 0]}, strict=True
    )
    two = Recipe.model_validate(
        {**plain, **LORA, "lora_targets": ["key", "value"], "lora_layers": [0, 1]}, strict=True
    )
    assert one.lora_layers == [0, 1] and digest(one) == digest(two)
    descriptions = Recipe.model_json_schema()["properties"]
    assert all(descriptions[name]["description"] for name in LORA_FIELDS)


def test_validation_rules_for_lora_settings(tmp_path):
    task = lora_task(tmp_path)
    start = task.initial_recipe
    assert validate_recipe(task, start) == TRAINED
    assert validate_recipe(task, start.model_copy(update={"lora_rank": 8})) == 2 * 256 + 18
    for change, message in (
        ({"lora_rank": 9}, "layer width 8"),
        ({"lora_layers": [0, 2]}, "do not exist"),
        ({"lora_alpha": None}, "null"),
        ({"lora_targets": None}, "null"),
        ({"freeze_encoder_layers": 1}, "not an editable field"),
        ({"freeze_embeddings": True}, "not an editable field"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_recipe(task, start.model_copy(update=change))
    # No other adapter accepts a LoRA setting, whether proposed or declared by the task.
    plain = full_finetuning(task)
    with pytest.raises(ValueError, match="not an editable field"):
        validate_recipe(plain, start)
    plain.initial_recipe = start
    with pytest.raises(ValueError, match="ignored"):
        validate_recipe(plain, start)
    for adapter in ("mlp_classification", "cifar100_classification", "text_classification"):
        assert set(LORA_FIELDS) <= INACTIVE_FIELDS[adapter]
    lora_inactive = INACTIVE_FIELDS["text_lora_classification"]
    assert not set(LORA_FIELDS) & lora_inactive
    assert {"freeze_encoder_layers", "freeze_embeddings"} <= lora_inactive


def test_statement_and_checker_offer_lora_fields_only_to_lora_tasks(tmp_path):
    from rsi_ml.rsi.checker import CheckFailure, check_proposal
    from rsi_ml.rsi.statement import editable_fields, settings_of, task_statement

    task = lora_task(tmp_path)
    fields = set(editable_fields(task))
    assert set(LORA_FIELDS) <= fields
    assert not {"freeze_encoder_layers", "freeze_embeddings"} & fields
    plain = full_finetuning(task)
    assert not set(LORA_FIELDS) & set(editable_fields(plain))
    assert set(editable_fields(plain)) - fields == {"freeze_encoder_layers", "freeze_embeddings"}

    start = {"status": "completed", "score": 0.5, "curve": []}
    statement = task_statement(task, {"description": "Toy.", "input": "two texts"}, start, 6)
    assert "frozen" in statement["model_kind"]
    assert statement["settings_notes"][0].startswith(
        "Every pretrained weight is frozen. Only the LoRA add-ons and the classifier are trained."
    )
    assert set(statement["settings_fields"]) == fields
    assert "rank" in statement["settings_fields"]["lora_rank"]["description"]
    shown = statement["starting_model"]["settings"]
    assert {name: shown[name] for name in LORA_FIELDS} == LORA
    old = task_statement(plain, {"description": "Toy.", "input": "two texts"}, start, 6)
    assert "lora" not in json.dumps(old).lower()

    def reply(**changes):
        settings = {**settings_of(task, task.initial_recipe), **changes}
        return json.dumps({"reason": "Try it.", "settings": settings})

    def passes(recipe):
        return {"ok": True}

    accepted = check_proposal(
        reply(lora_rank=2, lora_alpha=3, lora_layers=[1], lora_targets=["value", "key"]),
        task, {}, passes,
    )
    assert accepted.recipe.lora_targets == ["key", "value"] and accepted.recipe.lora_alpha == 3.0
    assert accepted.parameter_count == 2 * 2 * (8 + 8) + 18
    for changes, stage in (
        ({"lora_rank": 9}, "limits"),
        ({"lora_layers": [2]}, "limits"),
        ({"lora_rank": None}, "limits"),
        ({"lora_targets": ["dense"]}, "fields"),
        ({"lora_alpha": -1}, "fields"),
        ({"freeze_embeddings": True}, "fields"),
    ):
        with pytest.raises(CheckFailure) as failure:
            check_proposal(reply(**changes), task, {}, passes)
        assert failure.value.stage == stage, changes
    old_settings = {**settings_of(plain, plain.initial_recipe), "lora_rank": 4}
    with pytest.raises(CheckFailure) as failure:
        check_proposal(json.dumps({"reason": "r", "settings": old_settings}), plain, {}, passes)
    assert failure.value.stage == "fields"


def test_lora_worker_trains_only_add_ons_and_head(tmp_path, monkeypatch):
    task = lora_task(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    prepared, trial = tmp_path / "prepared", tmp_path / "trial"
    manifest = prepare_task(task, prepared)
    assert manifest["parameter_count"] == TRAINED and manifest["frozen_parameter_count"] > TRAINED
    result = run_trial(task, task.initial_recipe, prepared, trial, timeout=30)
    assert result.status == "completed", (trial / "stderr.log").read_text()
    assert result.parameter_count == TRAINED and "f1" in result.metrics
    worker = json.loads((trial / "worker_result.json").read_text())
    assert worker["parameter_count"] == worker["trainable_parameter_count"] == TRAINED
    assert worker["total_parameter_count"] == TRAINED + manifest["frozen_parameter_count"]
    source = json.loads((trial / "initialization.json").read_text())["source"]
    assert source == "saved_initial_weights"
    start = torch.load(trial / "initial_state.pt", weights_only=True)
    end = torch.load(trial / "checkpoint.pt", weights_only=True)["model"]
    assert start.keys() == end.keys()
    changed = {name for name in start if not torch.equal(start[name], end[name])}
    assert any(".lora_B." in name for name in changed)
    assert any(name.startswith("classifier.") for name in changed)
    assert all("lora_" in name or name.startswith("classifier.") for name in changed)

    # A different placement and rank: new add-ons on the same frozen pretrained encoder.
    moved = task.initial_recipe.model_copy(
        update={"lora_rank": 2, "lora_layers": [1], "lora_targets": ["attention_output"]}
    )
    second = tmp_path / "trial-2"
    result = run_trial(task, moved, prepared, second, timeout=30)
    assert result.status == "completed", (second / "stderr.log").read_text()
    assert result.parameter_count == 2 * (8 + 8) + 18
    source = json.loads((second / "initialization.json").read_text())["source"]
    assert source == "pinned_pretrained_frozen_encoder_new_seeded_lora_and_head"
    encoder, other = without_add_ons(start), without_add_ons(
        torch.load(second / "checkpoint.pt", weights_only=True)["model"]
    )
    assert encoder.keys() == other.keys()
    assert all(torch.equal(encoder[name], other[name]) for name in encoder)

    receipt = score_test(task, prepared, trial, tmp_path / "final.json")
    assert "f1" in receipt["metrics"]


def test_dry_run_builds_the_lora_model(tmp_path):
    from rsi_ml.rsi.dryrun import one_batch

    task = lora_task(tmp_path)
    # The dry run draws token ids below 1000 and builds the model from config.json alone.
    config = json.loads((Path(task.text_model.local_path) / "config.json").read_text())
    (tmp_path / "wide").mkdir()
    (tmp_path / "wide" / "config.json").write_text(json.dumps({**config, "vocab_size": 1000}))
    task.text_model.local_path = str(tmp_path / "wide")
    try:
        report = one_batch(task, task.initial_recipe)
    finally:
        torch.use_deterministic_algorithms(False)
    assert report["ok"] and report["parameter_count"] == TRAINED


def test_lora_tasks_start_from_the_peft_defaults(tmp_path):
    from rsi_ml.rsi.tasks import _TEXT_START, TASKS, build_task, task_info

    fixture = text_task(tmp_path)
    root = tmp_path / "data"
    (root / "models").mkdir(parents=True)
    (root / "models" / "bert-tiny.pin.json").write_text(fixture.text_model.model_dump_json())
    splits = {
        split: {
            "path": getattr(fixture.dataset, f"{split}_file"),
            "sha256": getattr(fixture.dataset, f"{split}_sha256"),
            "rows": getattr(fixture.dataset, f"{split}_rows"),
        }
        for split in ("train", "validation", "test")
    }
    manifest = {
        "revision": "fixture",
        "selection_seed": 0,
        "splits": splits,
        "num_classes": 2,
        "text_columns": ["sentence1", "sentence2"],
    }
    peft_defaults = {
        "lora_rank": 8,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "lora_targets": ["query", "value"],
        "lora_layers": [0, 1],
    }
    for dataset in ("sst2", "qnli", "mnli100k"):
        name = f"{dataset}-lora"
        config = TASKS[name]
        assert config["adapter"] == "text_lora_classification" and config["dataset"] == dataset
        assert {key: config["start"][key] for key in LORA_FIELDS} == peft_defaults
        # One starting epoch, so the starting model finishes inside the time limit.
        assert {k: v for k, v in config["start"].items() if k not in LORA_FIELDS} == {**_TEXT_START, "epochs": 1}
        assert "BERT-Tiny" in task_info(name)["notes"][0]
        (root / "selected" / dataset).mkdir(parents=True)
        (root / "selected" / dataset / "manifest.json").write_text(json.dumps(manifest))
        task = build_task(root, name, seed=1)
        assert task.adapter == "text_lora_classification" and task.text_model is not None
        # The fixture encoder is 8 wide with 2 layers and 16 positions: the starting rank 8 just
        # fits, and only max_length has to shrink.
        short = task.initial_recipe.model_copy(update={"max_length": 8})
        assert validate_recipe(task, short) == 2 * 256 + 18
    # Existing text tasks are untouched: no LoRA setting, same adapter.
    for name in ("qnli-60s", "mnli100k-90s", "qnli", "qqp", "mnli"):
        assert TASKS[name]["adapter"] == "text_classification"
        assert not set(LORA_FIELDS) & set(TASKS[name]["start"])


def test_sst2_uses_the_glue_files_already_pinned():
    from rsi_ml.prepare import SOURCES
    from rsi_ml.rsi.datasets import GLUE_FILES, sources

    pinned = {source.name: source for source in SOURCES}
    listed = sources("sst2")
    assert [source.name for source in listed] == [
        "glue-sst2-train.parquet",
        "glue-sst2-validation.parquet",
    ]
    for source in listed:
        assert source == pinned[source.name]
    assert GLUE_FILES["sst2"][1:] == (["sentence"], ["negative", "positive"])
