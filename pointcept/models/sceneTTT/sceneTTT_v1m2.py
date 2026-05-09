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
        
        contrastive_loss_weight=1,
        use_contrastive_loss=False,
        match_max_r=0.08,
        contrastive_temperature=0.1,
        contrastive_target_temperature=0.04,
        contrastive_num_prototypes=64,
        entropy_weight=1,
        use_entropy=False,

    ):
        super().__init__()
        self.backbone = build_model(backbone)

        self.contrastive_loss_weight = contrastive_loss_weight
        self.use_contrastive_loss = use_contrastive_loss
        self.match_max_r = match_max_r
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_target_temperature = contrastive_target_temperature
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


    def forward(self, data_dict, multiview_dict=None, return_point=False, alternate_segment=None):
        # origin_coord和coord的形状相同，因为下采样和裁剪都删除了相同的点
        view1_coord = data_dict["coord"]
        view1_feat = data_dict["feat"]
        view1_offset = data_dict["offset"].int()
        
        if 'multiview_dict' in data_dict:
            # multiview_dict will be passed this way during training, and directly during testing
            multiview_dict = data_dict['multiview_dict']
            for key in multiview_dict.keys():
                if isinstance(multiview_dict[key], torch.Tensor):
                    multiview_dict[key] = multiview_dict[key].cuda(non_blocking=True)
        
        if self.Naive_test_mode:
            self.use_entropy = False
            self.use_contrastive_loss = False

        view1_data_dict = dict(
            coord=view1_coord,
            feat=view1_feat,
            offset=view1_offset,
        )

        # SparseConv based method need grid coord
        if "grid_coord" in data_dict.keys():
            view1_data_dict["grid_coord"] = data_dict["grid_coord"]

        # view mixing strategy
        # 相当于把相邻两个batch的offset合并，这样就相当于把相邻两个batch的点云混合在一起
        # 只合并view1不合并view2
        # if random.random() < self.view1_mix_prob:
        #     view1_data_dict["offset"] = torch.cat(
        #         [view1_offset[1:-1:2], view1_offset[-1].unsqueeze(0)], dim=0
        #     )

        # 重建部分的前向传播
        view1_feat = self.backbone(view1_data_dict) # [N*96] 96为最后一层的维度
        if isinstance(view1_feat, Point):
            while "pooling_parent" in view1_feat.keys():
                assert "pooling_inverse" in view1_feat.keys()
                parent = view1_feat.pop("pooling_parent")
                inverse = view1_feat.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, view1_feat.feat[inverse]], dim=-1)
                view1_feat = parent
            feat = view1_feat.feat
        else:
            feat = view1_feat
        
        if torch.isnan(feat).sum() > 0:
            print(f'ERR: {torch.isnan(feat).sum()} nans found in feat with shape {feat.shape}')


        result_dict = dict()
        loss = 0

        seg_logits = self.seg_head(feat)
        if self.training:
            seg_loss = self.criteria(seg_logits, data_dict["segment"])
        else:
            seg_loss = torch.tensor(0.0, device=feat.device)


        if self.use_contrastive_loss:
            global_point = Point(
                feat=multiview_dict["global_feat"],
                coord=multiview_dict["global_coord"],
                origin_coord=multiview_dict["global_origin_coord"],
                offset=multiview_dict["global_offset"],
                grid_size=multiview_dict["grid_size"][0],
            )
            print(f'view1: {view1_coord.shape[0]}, global: {global_point.coord.shape[0]}')

            # 2. Feed both views through the same backbone in one call.
            global_point = self.backbone(global_point)

            # Optional but needed if using Sonata PT-v3 enc_mode=True like the config.
            # This follows Sonata's own feature up-casting.
            if isinstance(global_point, Point):
                while "pooling_parent" in global_point.keys():
                    parent = global_point.pop("pooling_parent")
                    inverse = global_point.pop("pooling_inverse")
                    parent.feat = torch.cat([parent.feat, global_point.feat[inverse]], dim=-1)
                    global_point = parent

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
                view1_logits = self.contrastive_head(view1_feat[match_index[:, 1]])
                with torch.no_grad():
                    view0_target = F.softmax(
                        view0_logits / self.contrastive_target_temperature,
                        dim=-1,
                    )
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
                view1_loss = -torch.sum(
                    view0_target
                    * F.log_softmax(
                        view1_logits / self.contrastive_temperature, dim=-1
                    ),
                    dim=-1,
                ).mean()
                contrastive_loss = 0.5 * (view0_loss + view1_loss)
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
            contrastive_match_num = torch.tensor(0, device=view0_feat.device)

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
