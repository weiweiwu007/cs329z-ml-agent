"""LoRA add-ons for a frozen BERT encoder, written out here; no adapter library is used.

Reference: Hu et al. 2021, "LoRA: Low-Rank Adaptation of Large Language Models", with the
conventions of Hugging Face PEFT's default LoraConfig: scale alpha / r, A Kaiming-uniform,
B zero, dropout on the add-on's input only, no trained biases.
"""

from __future__ import annotations

import math

from torch import nn

from rsi_ml.schemas import LORA_FIELDS, Recipe

# Our name for each weight matrix of one BERT encoder layer, and the nn.Linear that holds it.
TARGET_PATHS = {
    "query": "attention.self.query",
    "key": "attention.self.key",
    "value": "attention.self.value",
    "attention_output": "attention.output.dense",
    "feedforward_intermediate": "intermediate.dense",
    "feedforward_output": "output.dense",
}


class LoraLinear(nn.Module):
    """A frozen nn.Linear plus a trained low-rank update.

    output = W x + b + (alpha / r) * B(A(dropout(x))), with W and b frozen. B starts at zero, so
    the layer starts exactly equal to the pretrained one.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        width = min(base.in_features, base.out_features)
        if not 1 <= rank <= width:
            raise ValueError(f"lora_rank {rank} must be between 1 and the layer width {width}.")
        self.base = base.requires_grad_(False)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scaling = alpha / rank

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling


def apply_lora(encoder: nn.Module, recipe: Recipe) -> list[str]:
    """Freeze every weight of a BertModel, then wrap the chosen matrices of the chosen layers.

    Returns the wrapped modules' names inside the encoder, in layer order.
    """
    missing = [name for name in LORA_FIELDS if getattr(recipe, name) is None]
    if missing:
        raise ValueError(f"A LoRA task needs a value for {', '.join(missing)}; null is not one.")
    layers = encoder.encoder.layer
    beyond = [index for index in recipe.lora_layers if index >= len(layers)]
    if beyond:
        raise ValueError(
            f"lora_layers {beyond} do not exist: the encoder has layers 0 to {len(layers) - 1}."
        )
    encoder.requires_grad_(False)
    wrapped = []
    for index in recipe.lora_layers:
        for target in recipe.lora_targets:
            *parents, leaf = TARGET_PATHS[target].split(".")
            holder = layers[index]
            for name in parents:
                holder = getattr(holder, name)
            setattr(
                holder,
                leaf,
                LoraLinear(
                    getattr(holder, leaf), recipe.lora_rank, recipe.lora_alpha, recipe.lora_dropout
                ),
            )
            wrapped.append(f"encoder.layer.{index}.{TARGET_PATHS[target]}")
    return wrapped
