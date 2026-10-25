"""Backbone initialization for the separate TTTKD LoRA joint-training stage."""

import os

import torch

from .builder import HOOKS
from .misc import CheckpointLoader


@HOOKS.register_module()
class TTTKDLoRACheckpointLoader(CheckpointLoader):
    def __init__(self, backbone_only=True):
        super().__init__(strict=True)
        self.backbone_only = backbone_only

    def before_train(self):
        cfg = self.trainer.cfg
        if not cfg.weight or not os.path.isfile(cfg.weight):
            raise FileNotFoundError(f"TTTKD LoRA requires a checkpoint: {cfg.weight}")
        if cfg.resume or not self.backbone_only:
            # Resume restores both heads, trained adapters and optimizer state.
            return super().before_train()
        checkpoint = torch.load(cfg.weight, map_location="cpu", weights_only=False)
        model = self.trainer.model
        if hasattr(model, "module"):
            model = model.module
        count = model.load_pretrained_backbone(checkpoint)
        self.trainer.logger.info(
            "Loaded %d pretrained backbone tensors from %s; "
            "joint training updates LoRA and both newly initialized heads.",
            count,
            cfg.weight,
        )
