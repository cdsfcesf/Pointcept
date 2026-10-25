"""LoRA projections that preserve the original backbone checkpoint keys."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """Frozen linear projection plus ``(alpha / r) * B @ A``.

    Keep ``weight`` and ``bias`` at their original paths so plain PTv3 and
    TTTKD backbone checkpoints need no key rewriting. Adapters are never merged
    into the base weight, including when switching between train and eval.
    """

    def __init__(self, linear, r=16, alpha=64.0, dropout=0.0):
        if not isinstance(r, int) or isinstance(r, bool) or r <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be positive and finite")
        if not 0 <= dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1)")
        super().__init__(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        self.weight = linear.weight
        self.bias = linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(linear.weight.new_empty(r, linear.in_features))
        self.lora_B = nn.Parameter(linear.weight.new_zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.train(linear.training)

    def forward(self, input):
        base = F.linear(input, self.weight, self.bias)
        update = F.linear(F.linear(self.lora_dropout(input), self.lora_A), self.lora_B)
        return base + update * self.scaling


def is_lora_parameter(name):
    return name.rsplit(".", 1)[-1] in ("lora_A", "lora_B")


def inject_lora(
    module,
    r=16,
    alpha=64.0,
    dropout=0.0,
    target_modules=("attn.qkv", "mlp.0.fc1", "mlp.0.fc2"),
):
    """Replace matching linear suffixes in both PTv3 encoder and decoder."""
    if isinstance(target_modules, str) or not target_modules:
        raise ValueError("lora_target_modules must be a non-empty sequence of suffixes")
    matched = []
    for name, child in list(module.named_modules()):
        if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
            if any(name == key or name.endswith("." + key) for key in target_modules):
                parent_name, _, child_name = name.rpartition(".")
                parent = module.get_submodule(parent_name) if parent_name else module
                setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
                matched.append(name)
    if not matched:
        raise ValueError(f"No linear layers match LoRA targets: {target_modules}")
    return tuple(matched)
