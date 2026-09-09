import math

import torch
import torch.nn as nn

from .builder import MODELS
from .default import DefaultSegmentorV2
from .utils.structure import Point


@MODELS.register_module()
class RejectionSegmentorV2(DefaultSegmentorV2):
    """Train an other/keep head while preserving a pretrained CBIMS segmentor.

    Load a full DefaultSegmentorV2 checkpoint, including its segmentation head.
    The original parameter names are retained for CheckpointLoader compatibility.
    Rejection is applied per forward pass, before the tester's probability voting.
    """

    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        freeze_backbone=True,
        other_index=17,
        rejection_threshold=0.9,
        ignore_index=-1,
    ):
        if not freeze_backbone:
            raise ValueError("RejectionSegmentorV2 requires a frozen backbone")
        if not 0 <= other_index < num_classes:
            raise ValueError("other_index must be a valid segmentation class")
        if not 0 < rejection_threshold < 1:
            raise ValueError("rejection_threshold must be between zero and one")
        super().__init__(
            num_classes, backbone_out_channels, backbone, criteria, freeze_backbone
        )
        self.seg_head.requires_grad_(False)
        self.other_index = other_index
        self.rejection_threshold = rejection_threshold
        self.ignore_index = ignore_index
        self.rejection_head = nn.Sequential(
            nn.Linear(backbone_out_channels, backbone_out_channels),
            nn.GELU(),
            nn.Linear(backbone_out_channels, 2),
        )
        # Start conservatively: P(other) = 0.01 before any rejection training.
        nn.init.zeros_(self.rejection_head[-1].weight)
        with torch.no_grad():
            self.rejection_head[-1].bias.copy_(
                torch.tensor([0.0, math.log(0.01 / 0.99)])
            )
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.seg_head.eval()
        return self

    def forward(self, input_dict, return_point=False):
        with torch.no_grad():
            point = self.backbone(Point(input_dict))
            if isinstance(point, Point):
                while "pooling_parent" in point:
                    parent = point.pop("pooling_parent")
                    inverse = point.pop("pooling_inverse")
                    parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                    point = parent
                feat = point.feat
            else:
                feat = point
            baseline_logits = self.seg_head(feat)

        rejection_logits = self.rejection_head(feat.detach())
        result = {}
        if self.training or "segment" in input_dict:
            segment = input_dict["segment"]
            valid = segment != self.ignore_index
            target = (segment[valid] == self.other_index).long()
            # Avoid NaN losses on crops containing only ignored points.
            result["loss"] = (
                self.criteria(rejection_logits[valid], target)
                if valid.any()
                else rejection_logits.sum() * 0.0
            )
        if not self.training:
            reject = rejection_logits.softmax(dim=-1)[:, 1] > self.rejection_threshold
            seg_logits = baseline_logits.clone()
            seg_logits[reject] = torch.finfo(seg_logits.dtype).min
            seg_logits[reject, self.other_index] = 0
            result["seg_logits"] = seg_logits
        if return_point:
            result["point"] = point
        return result
