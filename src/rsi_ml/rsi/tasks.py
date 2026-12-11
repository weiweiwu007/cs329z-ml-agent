"""Candidate tasks for the self-improvement study and their screening limits.

The agent is given limits, never a menu: an epoch limit and a time limit per training run, and
no model-size limit. MAX_PARAMETERS is a number no model can reach, so the old parameter check
never binds. Starting models are deliberately plain: small, default-looking settings.
"""

from __future__ import annotations

from pathlib import Path

from rsi_ml.schemas import TaskSpec
from rsi_ml.storage import read_json

MAX_PARAMETERS = 10**13
RUNS_PER_ROLLOUT = 6

_MLP_START = {
    "hidden_sizes": [128, 64],
    "activation": "relu",
    "normalization": "none",
    "dropout": 0.1,
    "optimizer": "adamw",
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 128,
    "epochs": 5,
    "schedule": "cosine",
    "warmup_fraction": 0.0,
    "decay_fraction": 0.2,
    "feature_preprocessing": "standard",
}
_CNN_START = {
    "hidden_sizes": [],
    "activation": "relu",
    "normalization": "none",
    "dropout": 0.0,
    "optimizer": "sgd",
    "learning_rate": 0.05,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "batch_size": 128,
    "epochs": 5,
    "schedule": "cosine",
    "warmup_fraction": 0.0,
    "decay_fraction": 0.2,
    "cnn_channels": [32, 64, 128],
    "cnn_blocks": [1, 1, 1],
    "augmentation": "none",
}
_TEXT_START = {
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
    "pooling": "cls",
    "max_length": 128,
}
# LoRA-only text tasks start from the text values above plus the defaults of Hugging Face PEFT's
# LoraConfig: r=8, lora_alpha=8, lora_dropout=0.0, and for BERT the query and value matrices of
# every layer (https://github.com/huggingface/peft, src/peft/tuners/lora/config.py and
# TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING in src/peft/utils/constants.py).
_LORA_START = {
    **_TEXT_START,
    "lora_rank": 8,
    "lora_alpha": 8.0,
    "lora_dropout": 0.0,
    "lora_targets": ["query", "value"],
    "lora_layers": [0, 1],
}
_LORA_NOTE = (
    "The encoder is BERT-Tiny: 2 layers (lora_layers 0 and 1), hidden width 128, feed-forward "
    "width 512, 2 attention heads, at most 512 positions."
)
_STEM_NOTE = (
    "Images are 64x64. The first convolution halves them once, so stage 1 works on 32x32 maps."
)

# name: adapter, start settings, epoch limit, time limit in seconds, one-line description, input.
TASKS: dict[str, dict] = {
    "helena": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Helena: classify each row of a table of 27 numeric features into one of "
        "100 classes.",
        "input": "27 numeric features per row",
    },
    "jannis": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Jannis: classify each row of a table of 54 numeric features into one of "
        "4 classes.",
        "input": "54 numeric features per row",
    },
    "covertype": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Covertype: predict which of 7 forest cover types grows on a 30 m by 30 m "
        "plot of land from 54 map features such as elevation, slope and soil type.",
        "input": "54 numeric features per row",
    },
    "poker": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Poker Hand: given five playing cards (suit and rank of each), name the "
        "poker hand they make: nothing, one pair, two pairs, three of a kind, straight, flush, "
        "full house, four of a kind, straight flush or royal flush.",
        "input": "10 numbers per hand: suit (1-4) and rank (1-13) of each of five cards",
    },
    "poker200k": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Poker Hand: given five playing cards (suit and rank of each), name the "
        "poker hand they make: nothing, one pair, two pairs, three of a kind, straight, flush, "
        "full house, four of a kind, straight flush or royal flush.",
        "input": "10 numbers per hand: suit (1-4) and rank (1-13) of each of five cards",
    },
    "chess": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Chess endgame: White has a king and a rook, Black has only a king, and "
        "Black is to move. From the squares of the three pieces, predict how many moves White "
        "needs to force checkmate (0 to 16), or that the game is a draw.",
        "input": "6 numbers per position: file (1-8) and rank (1-8) of each of three pieces",
    },
    "connect4": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Connect Four: from a board position after eight moves, predict whether "
        "the first player wins, loses or draws when both sides play perfectly.",
        "input": "42 numbers per board: each cell is 1 (first player), -1 (second player) or 0",
    },
    "letter": {
        "adapter": "mlp_classification",
        "start": _MLP_START,
        "max_epochs": 20,
        "time_limit": 120,
        "description": "Letter recognition: tell which capital letter (A to Z) an image shows, "
        "from 16 numeric measurements of the letter's shape.",
        "input": "16 integer measurements per letter image",
    },
    "cifar10": {
        "adapter": "cifar100_classification",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 360,
        "description": "CIFAR-10: classify 32x32 color photos into 10 object classes.",
        "input": "32x32 RGB images",
    },
    "cifar100": {
        "adapter": "cifar100_classification",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 360,
        "description": "CIFAR-100: classify 32x32 color photos into 100 object classes.",
        "input": "32x32 RGB images",
    },
    "tinyimagenet": {
        "adapter": "cifar100_classification",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 720,
        "description": "Tiny ImageNet: classify 64x64 color photos into 200 object classes.",
        "input": "64x64 RGB images",
        "notes": [_STEM_NOTE],
    },
    # Short-time variants: same data and starting model, a time limit the usual recipe cannot fit.
    "cifar10-60s": {
        "adapter": "cifar100_classification",
        "dataset": "cifar10",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 60,
        "description": "CIFAR-10: classify 32x32 color photos into 10 object classes.",
        "input": "32x32 RGB images",
    },
    "cifar100-60s": {
        "adapter": "cifar100_classification",
        "dataset": "cifar100",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 60,
        "description": "CIFAR-100: classify 32x32 color photos into 100 object classes.",
        "input": "32x32 RGB images",
    },
    "tinyimagenet-120s": {
        "adapter": "cifar100_classification",
        "dataset": "tinyimagenet",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 120,
        "description": "Tiny ImageNet: classify 64x64 color photos into 200 object classes.",
        "input": "64x64 RGB images",
        "notes": [_STEM_NOTE],
    },
    "tinyimagenet32-90s": {
        "adapter": "cifar100_classification",
        "dataset": "tinyimagenet32",
        "start": _CNN_START,
        "max_epochs": 15,
        "time_limit": 90,
        "description": "Tiny ImageNet at 32x32: classify small color photos into 200 object "
        "classes.",
        "input": "32x32 RGB images",
    },
    "qnli-60s": {
        "adapter": "text_classification",
        "dataset": "qnli",
        "start": {**_TEXT_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 60,
        "description": "QNLI: given a question and a sentence, decide whether the sentence "
        "contains the answer to the question.",
        "input": "a pair of English texts (question, sentence)",
    },
    "qqp-150s": {
        "adapter": "text_classification",
        "dataset": "qqp",
        "start": {**_TEXT_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 150,
        "description": "QQP: given two questions, decide whether they ask the same thing.",
        "input": "a pair of English texts (question1, question2)",
    },
    "mnli-150s": {
        "adapter": "text_classification",
        "dataset": "mnli",
        "start": {**_TEXT_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 150,
        "description": "MNLI: given a premise and a hypothesis, decide whether the premise "
        "entails, contradicts, or is neutral toward the hypothesis.",
        "input": "a pair of English texts (premise, hypothesis)",
    },
    "mnli100k-90s": {
        "adapter": "text_classification",
        "dataset": "mnli100k",
        "start": {**_TEXT_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 90,
        "description": "MNLI: given a premise and a hypothesis, decide whether the premise "
        "entails, contradicts, or is neutral toward the hypothesis.",
        "input": "a pair of English texts (premise, hypothesis)",
    },
    "qnli": {
        "adapter": "text_classification",
        "start": _TEXT_START,
        "max_epochs": 5,
        "time_limit": 240,
        "description": "QNLI: given a question and a sentence, decide whether the sentence "
        "contains the answer to the question.",
        "input": "a pair of English texts (question, sentence)",
    },
    "qqp": {
        "adapter": "text_classification",
        "start": _TEXT_START,
        "max_epochs": 5,
        "time_limit": 600,
        "description": "QQP: given two questions, decide whether they ask the same thing.",
        "input": "a pair of English texts (question1, question2)",
    },
    "mnli": {
        "adapter": "text_classification",
        "start": _TEXT_START,
        "max_epochs": 5,
        "time_limit": 600,
        "description": "MNLI: given a premise and a hypothesis, decide whether the premise "
        "entails, contradicts, or is neutral toward the hypothesis.",
        "input": "a pair of English texts (premise, hypothesis)",
    },
    # LoRA-only: the pretrained encoder is frozen; LoRA add-ons and the classifier are trained.
    # The epoch and time limits are placeholders until they are calibrated on the study's GPUs.
    "sst2-lora": {
        "adapter": "text_lora_classification",
        "dataset": "sst2",
        "start": {**_LORA_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 90,
        "description": "SST-2: Is this movie-review sentence positive or negative?",
        "input": "one English sentence",
        "notes": [_LORA_NOTE],
    },
    "qnli-lora": {
        "adapter": "text_lora_classification",
        "dataset": "qnli",
        "start": {**_LORA_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 90,
        "description": "QNLI: Does this sentence answer this question?",
        "input": "a pair of English texts (question, sentence)",
        "notes": [_LORA_NOTE],
    },
    "mnli100k-lora": {
        "adapter": "text_lora_classification",
        "dataset": "mnli100k",
        "start": {**_LORA_START, "epochs": 1},
        "max_epochs": 5,
        "time_limit": 90,
        "description": "MNLI: Does the second statement follow from the first, contradict it, "
        "or neither?",
        "input": "a pair of English texts (premise, hypothesis)",
        "notes": [_LORA_NOTE],
    },
}
# Cheapest first, so curves arrive early.
ORDER = [
    "helena",
    "jannis",
    "covertype",
    "qnli",
    "cifar10",
    "cifar100",
    "qqp",
    "mnli",
    "tinyimagenet",
]


# Variants of the tasks above under other limits (round 3 candidates, 2026-12-05).
for _name, _base, _changes in [
    ("cifar10-120s", "cifar10-60s", {"time_limit": 120}),
    ("cifar100-120s", "cifar100-60s", {"time_limit": 120}),
    ("sst2-lora-75s", "sst2-lora", {"time_limit": 75}),
    ("qnli-lora-75s", "qnli-lora", {"time_limit": 75}),
    ("mnli100k-lora-75s", "mnli100k-lora", {"time_limit": 75}),
    # Few-epoch regime: the epoch limit binds, the time limit is only a guard.
    ("covertype-e5", "covertype", {"max_epochs": 5, "time_limit": 120}),
    ("covertype15k-e5", "covertype", {"max_epochs": 5, "time_limit": 120, "dataset": "covertype15k"}),
    ("letter-e5", "letter", {"max_epochs": 5, "time_limit": 120}),
    ("chess-e5", "chess", {"max_epochs": 5, "time_limit": 120}),
    ("cifar10-e5", "cifar10-60s", {"max_epochs": 5, "time_limit": 120}),
    ("cifar100-e5", "cifar100-60s", {"max_epochs": 5, "time_limit": 120}),
    ("sst2-lora-e1", "sst2-lora", {"max_epochs": 1, "time_limit": 120}),
    ("qnli-lora-e1", "qnli-lora", {"max_epochs": 1, "time_limit": 120}),
    ("mnli100k-lora-e1", "mnli100k-lora", {"max_epochs": 1, "time_limit": 120}),
]:
    TASKS[_name] = {**TASKS[_base], "dataset": TASKS[_base].get("dataset", _base), **_changes}


def task_info(name: str) -> dict:
    config = TASKS[name]
    return {key: config[key] for key in ("description", "input", "notes") if key in config}


def build_task(data_root: Path, name: str, seed: int, overrides: dict | None = None) -> TaskSpec:
    config = {**TASKS[name], **(overrides or {})}
    data_root = Path(data_root).resolve()
    source = config.get("dataset", name)
    manifest = read_json(data_root / "selected" / source / "manifest.json")
    splits = manifest["splits"]
    adapter = config["adapter"]
    dataset = {
        "identity": source,
        "revision": manifest["revision"],
        "standardize": adapter == "mlp_classification",
        "seed": manifest["selection_seed"],
        "label_column": "label",
        **{f"{split}_rows": splits[split]["rows"] for split in splits},
        **{f"{split}_sha256": splits[split]["sha256"] for split in splits},
    }
    text_model = None
    if adapter == "mlp_classification":
        dataset.update(
            kind="local_csv",
            input_dim=manifest.get("input_dim", 54),
            num_classes=manifest.get("num_classes", 7),
            **{f"{split}_csv": splits[split]["path"] for split in splits},
        )
    elif adapter == "cifar100_classification":
        dataset.update(
            kind="cifar100_npz",
            input_dim=manifest.get("input_dim", 3072),
            num_classes=manifest.get("num_classes", 100),
            image_mean=manifest["image_mean"],
            image_std=manifest["image_std"],
            **{f"{split}_file": splits[split]["path"] for split in splits},
        )
    else:
        dataset.update(
            kind="text_jsonl",
            input_dim=1,
            num_classes=manifest["num_classes"],
            text_columns=manifest["text_columns"],
            **{f"{split}_file": splits[split]["path"] for split in splits},
        )
        text_model = read_json(data_root / "models" / "bert-tiny.pin.json")
    return TaskSpec.model_validate(
        {
            "task_id": name,
            "adapter": adapter,
            "purpose": "evaluation",
            "protocol_status": "ready",
            "dataset": dataset,
            "initial_recipe": config["start"],
            "metric": "accuracy",
            "target": 0.999,
            "seed": seed,
            "device": "cuda",
            "limits": {
                "max_trials": RUNS_PER_ROLLOUT,
                "max_parameters": MAX_PARAMETERS,
                "max_epochs": config["max_epochs"],
                "per_trial_seconds": config["time_limit"],
                "total_compute_seconds": RUNS_PER_ROLLOUT * config["time_limit"],
                "max_api_calls": 200,
                "max_context_chars": 400000,
                "max_output_tokens": 8000,
            },
            "recipe_policy": "constraints",
            "artifact_policy": {"retain_epoch_checkpoints": False, "retain_epoch_logits": True},
            "text_model": text_model,
            "stop_on_target": False,
        }
    )
