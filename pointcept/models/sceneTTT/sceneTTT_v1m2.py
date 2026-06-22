"""
Masked Scene Contrast
https://arxiv.org/abs/2303.14191

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import random
from itertools import chain
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch_scatter
from torch_geometric.nn.pool import voxel_grid

from timm.models.layers import trunc_normal_
import pointops

from pointcept.models.builder import MODELS, build_model
from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from pointcept.models.utils import offset2batch, offset2bincount
from pointcept.utils.comm import get_world_size
import math


@MODELS.register_module("sceneTTT-v1m2")
class sceneTTTV1M2(nn.Module):
    def __init__(
        self,
        backbone,
        backbone_in_channels,
        backbone_out_channels,
        num_classes,
        criteria,
        freeze_backbone,
        Naive_test_mode,
        freeze_seghead=False,
        
        use_contrastive_loss=False,
        contrastive_loss_weight=1,
        use_contrastive_entropy=False,
        contrastive_entropy_weight=1,
        match_max_r=0.08,
        contrastive_temperature=0.1,
        contrastive_target_temperature=0.04,
        contrastive_num_prototypes=64,
        contrastive_mask_size=0.4,
        contrastive_mask_ratio=0.7,
        contrastive_mask_prob=1.0,
        contrastive_mask_jitter=0.01,
        contrastive_mask_disables_segloss=False,
        entropy_weight=1,
        use_entropy=False,

    ):
        super().__init__()
        self.backbone = build_model(backbone)

        self.use_contrastive_loss = use_contrastive_loss
        self.contrastive_loss_weight = contrastive_loss_weight
        self.use_contrastive_entropy = use_contrastive_entropy
        self.contrastive_entropy_weight = contrastive_entropy_weight
        self.match_max_r = match_max_r
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_target_temperature = contrastive_target_temperature
        self.contrastive_mask_size = contrastive_mask_size
        self.contrastive_mask_ratio = contrastive_mask_ratio
        self.contrastive_mask_prob = contrastive_mask_prob
        self.contrastive_mask_jitter = contrastive_mask_jitter
        self.contrastive_mask_disables_segloss = contrastive_mask_disables_segloss
        self.entropy_weight = entropy_weight
        self.use_entropy = use_entropy
        self.Naive_test_mode = Naive_test_mode
        
        self.num_classes = num_classes
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        self.freeze_seghead = freeze_seghead

        self.contrastive_head = (
            nn.Linear(backbone_out_channels, contrastive_num_prototypes)
            if use_contrastive_loss
            else None
        )
        self.mask_token = nn.Parameter(torch.zeros(1, backbone_in_channels))
        trunc_normal_(self.mask_token, std=0.02)

        self.seg_head = (
            nn.Linear(backbone_out_channels, self.num_classes)
            if self.num_classes > 0
            else nn.Identity()
        )
        
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        if self.freeze_seghead:
            for param in self.seg_head.parameters():
                param.requires_grad = False

    @torch.no_grad()
    def generate_mask(self, coord, offset):
        batch = offset2batch(offset)
        min_coord = torch_scatter.segment_coo(coord, batch, reduce="min")
        grid_coord = ((coord - min_coord[batch]) // self.contrastive_mask_size).int()
        grid_coord = torch.cat([batch.unsqueeze(-1), grid_coord], dim=-1)
        unique, point_cluster, counts = torch.unique(
            grid_coord, dim=0, sorted=True, return_inverse=True, return_counts=True
        )
        patch_num = unique.shape[0]
        mask_patch_num = int(patch_num * self.contrastive_mask_ratio)
        patch_index = torch.randperm(patch_num, device=coord.device)
        mask_patch_index = patch_index[:mask_patch_num]
        point_mask = torch.isin(point_cluster, mask_patch_index)
        return point_mask, point_cluster


    # def forward(self, data_dict, multiview_dict=None, return_point=False, alternate_segment=None):
    def forward(self, data_dict, return_point=False, alternate_segment=None):
        # origin_coord和coord的形状相同，因为下采样和裁剪都删除了相同的点
        # view1_coord = data_dict["coord"]
        # view1_feat = data_dict["feat"]
        # view1_offset = data_dict["offset"].int()
        
        # if 'multiview_dict' in data_dict:
        #     # multiview_dict will be passed this way during training, and directly during testing
        #     multiview_dict = data_dict['multiview_dict']
        #     for key in multiview_dict.keys():
        #         if isinstance(multiview_dict[key], torch.Tensor):
        #             multiview_dict[key] = multiview_dict[key].cuda(non_blocking=True)
        
        if self.Naive_test_mode:
            self.use_entropy = False
            self.use_contrastive_loss = False

        segment = None
        seg_valid_mask = None
        input_counts = None

        if "global_coord" in data_dict:
            # multiview training
            input_global_point = Point(
                feat=data_dict["global_feat"],
                coord=data_dict["global_coord"],
                origin_coord=data_dict["global_origin_coord"],
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"] if isinstance(data_dict["grid_size"], float) else data_dict["grid_size"][0],
            )
            multiview_enabled = True
            if self.training:
                segment = data_dict["global_segment"]
        
        else:
            # naive test
            input_global_point = Point(
                feat=data_dict["feat"],
                coord=data_dict["coord"],
                offset=data_dict["offset"],
            )
            multiview_enabled = False
            if "grid_coord" in data_dict.keys():
                input_global_point["grid_coord"] = data_dict["grid_coord"]
            if self.training:
                segment = data_dict["segment"]


        apply_contrastive_mask = (
            self.use_contrastive_loss
            and "global_coord" in data_dict
            and torch.rand((), device=input_global_point.coord.device)
            < self.contrastive_mask_prob
        )
        if apply_contrastive_mask:
            input_counts = offset2bincount(input_global_point.offset).tolist()

            if self.contrastive_mask_disables_segloss:
                seg_valid_mask = torch.zeros(
                    input_global_point.coord.shape[0],
                    device=input_global_point.coord.device,
                    dtype=torch.bool,
                )
                start = 0
                for i, count in enumerate(input_counts):
                    end = start + count
                    if i % 2 == 1:
                        seg_valid_mask[start:end] = True
                    start = end

            input_view0_coord_views = input_global_point.coord.split(input_counts)[0::2]
            input_view0_offset = torch.cumsum(
                torch.tensor(
                    [v.shape[0] for v in input_view0_coord_views],
                    device=input_global_point.coord.device,
                    dtype=torch.int32,
                ),
                dim=0,
            )
            input_view0_coord = torch.cat(input_view0_coord_views, dim=0)
            contrastive_mask, _ = self.generate_mask(
                input_view0_coord, input_view0_offset
            )

            start = 0
            input_view0_indices = []
            for i, count in enumerate(input_counts):
                end = start + count
                if i % 2 == 0:
                    input_view0_indices.append(
                        torch.arange(start, end, device=input_global_point.coord.device)
                    )
                start = end
            input_view0_indices = torch.cat(input_view0_indices, dim=0)
            masked_indices = input_view0_indices[contrastive_mask]

            masked_feat = input_global_point.feat.clone().detach()
            masked_feat[masked_indices] = self.mask_token.to(masked_feat.dtype)
            masked_coord = input_global_point.coord.clone().detach()
            if self.contrastive_mask_jitter > 1e-9:
                masked_coord[masked_indices] += torch.clip(
                    torch.randn_like(masked_coord[masked_indices]).mul(
                        self.contrastive_mask_jitter
                    ),
                    min=-self.contrastive_mask_jitter * 2,
                    max=self.contrastive_mask_jitter * 2,
                )

            input_global_point = Point(
                feat=masked_feat,
                coord=masked_coord,
                origin_coord=input_global_point.origin_coord,
                offset=input_global_point.offset,
                grid_size=input_global_point.grid_size,
            )

        # 重建部分的前向传播
        # view1_feat = self.backbone(data_dict) # [N*96] 96为最后一层的维度
        # if isinstance(view1_feat, Point):
        #     while "pooling_parent" in view1_feat.keys():
        #         assert "pooling_inverse" in view1_feat.keys()
        #         parent = view1_feat.pop("pooling_parent")
        #         inverse = view1_feat.pop("pooling_inverse")
        #         parent.feat = torch.cat([parent.feat, view1_feat.feat[inverse]], dim=-1)
        #         view1_feat = parent
        #     feat = view1_feat.feat
        # else:
        #     feat = view1_feat

        # 2. Feed both views through the same backbone in one call.
        global_point = self.backbone(input_global_point)

        # Optional but needed if using Sonata PT-v3 enc_mode=True like the config.
        # This follows Sonata's own feature up-casting.
        if isinstance(global_point, Point):
            while "pooling_parent" in global_point.keys():
                parent = global_point.pop("pooling_parent")
                inverse = global_point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, global_point.feat[inverse]], dim=-1)
                global_point = parent
        feat = global_point.feat
        
        result_dict = dict()

        if torch.isnan(feat).sum() > 0:
            print(f'ERR: {torch.isnan(feat).sum()} nans found in feat with shape {feat.shape}')
            assert self.training
            
            result_dict["loss"] = torch.tensor(0.0, device=feat.device)
            result_dict["seg_loss"] = torch.tensor(0.0, device=feat.device)
            result_dict["contrastive_loss"] = torch.tensor(0.0, device=feat.device)
            result_dict["contrastive_match_num"] = torch.tensor(0.0, device=feat.device)
            result_dict["entropy_loss"] = torch.tensor(0.0, device=feat.device)
            return result_dict

        loss = 0

        seg_logits = self.seg_head(feat)
        # if self.training:
        #     # Must use multi-view during training
        #     seg_loss = self.criteria(seg_logits, segment)
        # else:
        #     seg_loss = torch.tensor(0.0, device=feat.device)
        
        if self.training:
            # Must use multi-view during training
            if seg_valid_mask is not None:
            # if seg_valid_mask is not None:
                if seg_valid_mask.any():
                    seg_loss = self.criteria(
                        seg_logits[seg_valid_mask], segment[seg_valid_mask]
                    )
                else:
                    seg_loss = seg_logits.sum() * 0.0
            else:
                seg_loss = self.criteria(seg_logits, segment)
        else:
            seg_loss = torch.tensor(0.0, device=feat.device)


        if self.use_contrastive_loss and multiview_enabled:
            # 3. Split concatenated output back into individual views.
            counts = offset2bincount(global_point.offset).tolist()
            feat_views = global_point.feat.split(counts)
            origin_views = global_point.origin_coord.split(counts)

            view0_feat_views = feat_views[0::2]
            view1_feat_views = feat_views[1::2]
            view0_origin_views = origin_views[0::2]
            view1_origin_views = origin_views[1::2]
            assert len(view0_feat_views) == len(view1_feat_views)

            view0_feat = torch.cat(view0_feat_views, dim=0)
            view1_feat = torch.cat(view1_feat_views, dim=0)
            view0_origin = torch.cat(view0_origin_views, dim=0)
            view1_origin = torch.cat(view1_origin_views, dim=0)

            view0_offset = torch.cumsum(
                torch.tensor(
                    [v.shape[0] for v in view0_feat_views],
                    device=global_point.feat.device,
                    dtype=torch.int32,
                ),
                dim=0,
            )
            view1_offset = torch.cumsum(
                torch.tensor(
                    [v.shape[0] for v in view1_feat_views],
                    device=global_point.feat.device,
                    dtype=torch.int32,
                ),
                dim=0,
            )

            # 4. Match common points using batched offsets:
            # sample i's view0 only searches sample i's view1.
            index1, distance = pointops.knn_query(
                1,
                view1_origin.float(),
                view1_offset,
                view0_origin.float(),
                view0_offset,
            )
            index0 = torch.arange(
                index1.shape[0], device=index1.device, dtype=torch.long
            ).unsqueeze(-1)
            match_index = torch.cat([index0, index1], dim=-1)
            match_index = match_index[distance.squeeze(-1) < self.match_max_r]

            if match_index.numel() > 0:
                view0_logits = self.contrastive_head(view0_feat[match_index[:, 0]])
                with torch.no_grad():
                    view1_logits = self.contrastive_head(view1_feat[match_index[:, 1]])
                    
                    view1_target = F.softmax(
                        view1_logits / self.contrastive_target_temperature,
                        dim=-1,
                    )
                view0_loss = -torch.sum(
                    view1_target
                    * F.log_softmax(
                        view0_logits / self.contrastive_temperature, dim=-1
                    ),
                    dim=-1,
                ).mean()
                contrastive_loss = view0_loss
                # result_dict["contrastive_view0_loss"] = view0_loss
                # result_dict["contrastive_view1_loss"] = view1_loss
                # result_dict["contrastive_entropy"] = -torch.sum(
                #     view1_target * torch.log(view1_target + 1e-6), dim=-1
                # ).mean()
                # result_dict["contrastive_prob_max"] = view1_target.max(dim=-1)[0].mean()
                # result_dict["contrastive_match_num"] = torch.tensor(
                #     match_index.shape[0], device=view0_feat.device
                # )
                contrastive_match_num = torch.tensor(match_index.shape[0], device=view0_feat.device)
            else:
                contrastive_loss = view0_feat.sum() * 0.0
                # result_dict["contrastive_view0_loss"] = contrastive_loss
                # result_dict["contrastive_view1_loss"] = contrastive_loss
                # result_dict["contrastive_entropy"] = contrastive_loss
                # result_dict["contrastive_prob_max"] = contrastive_loss
                contrastive_match_num = torch.tensor(0, device=view0_feat.device)
        else:
            contrastive_loss = torch.tensor(0.0, device=feat.device)
            contrastive_match_num = torch.tensor(0, device=feat.device)

        # tent
        if self.use_entropy:
            pred_probability = torch.softmax(seg_logits, dim=-1)
            total_entropy = -torch.sum(pred_probability * torch.log(pred_probability + 1e-10), dim=-1)
            entropy_loss = total_entropy.mean()
        else:
            entropy_loss = torch.tensor(0.0, device=feat.device)

        loss = seg_loss
        if self.use_contrastive_loss:
            loss += contrastive_loss * self.contrastive_loss_weight
        if self.use_entropy:
            loss += entropy_loss * self.entropy_weight

        result_dict["loss"] = loss
        result_dict["seg_loss"] = seg_loss
        result_dict["contrastive_loss"] = contrastive_loss
        result_dict["contrastive_match_num"] = contrastive_match_num
        result_dict["entropy_loss"] = entropy_loss

        if not self.training:
            # all objects in result_dict must be scalars during training
            result_dict["seg_logits"] = seg_logits

        # eval
        # elif "segment" in data_dict.keys() or alternate_segment is not None:
        #     # print('seg_logits: ', seg_logits.shape, 'segment.min()', data_dict["segment"].min(), 'segment.max()', data_dict["segment"].max())
        #     # seg_loss = torch.tensor(0.0)
        #     if alternate_segment is not None:
        #         seg_loss = self.criteria(seg_logits, alternate_segment)
        #     else:
        #         seg_loss = self.criteria(seg_logits, data_dict["segment"])

        #     result_dict["seg_loss"] = seg_loss
        #     # 这里注释掉因为TTT的时候也会用到这个来看看情况，但如果加入进loss的话就会参与TTT反向传播
        #     # 注释掉进一步导致eval阶段loss变小
        #     # result_dict["loss"] += seg_loss
        #     result_dict["loss"] += torch.tensor(0.0, device=feat.device)
        #     result_dict["seg_logits"] = seg_logits
        # # test
        # else:
        #     result_dict["seg_loss"] = torch.tensor(0.0)
        #     result_dict["seg_logits"] = seg_logits
                
        
        return result_dict

'''
Please read sonata paper `https://arxiv.org/pdf/2503.16429` (and possibly the related work `https://arxiv.org/pdf/2006.09882` mentioned in the paper). Please summarize the sonata pretraining pipeline based on the paper and the code sonata_v1m1_base.py. Which part is cricutla
'''
