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
import torch.distributed as dist
from torch_geometric.nn.pool import voxel_grid

from timm.models.layers import trunc_normal_
import pointops

from pointcept.models.builder import MODELS, build_model
from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from pointcept.models.utils import offset2batch
from pointcept.utils.comm import get_world_size
import math


@MODELS.register_module("TTTKD-v1m1")
class TTTKDV1M1(nn.Module):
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
        
        mask_type='bone',
        mask_grid_size=0.1,
        mask_rate=0.4,
        view1_mix_prob=0,
        mask_coord=True,
        
        reconstruct_weight=1,
        reconstruct_color=True,
        reconstruct_normal=True,
        reconstruct_coord=True,
        entropy_weight=1,
        use_entropy=False,

    ):
        super().__init__()
        self.backbone = build_model(backbone)
        
        self.mask_type = mask_type
        self.mask_grid_size = mask_grid_size
        self.mask_rate = mask_rate
        self.view1_mix_prob = view1_mix_prob
        self.mask_coord = mask_coord

        self.reconstruct_weight = reconstruct_weight
        self.reconstruct_color = reconstruct_color
        self.reconstruct_normal = reconstruct_normal
        self.reconstruct_coord = reconstruct_coord
        self.use_entropy = use_entropy
        self.entropy_weight = entropy_weight
        self.Naive_test_mode = Naive_test_mode
        
        self.num_classes = num_classes
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        self.freeze_seghead = freeze_seghead

        if not self.Naive_test_mode:
            # # 生成mask token并进行初始化
            # # 这里mask_token的维度是1*backbone_in_channels
            self.mask_token = nn.Parameter(torch.zeros(1, backbone_in_channels))
            
            # trunc_normal_(self.mask_token, mean=0.0, std=0.02)

            self.color_head = (
                nn.Linear(backbone_out_channels, 3) if reconstruct_color else None
            )
            self.normal_head = (
                nn.Linear(backbone_out_channels, 3) if reconstruct_normal else None
            )
            
            self.coord_head = (
                nn.Linear(backbone_out_channels, 3) if reconstruct_coord else None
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

        
    @torch.no_grad()
    def generate_mask_from_saved(self, diff, offset, top_percentage):

        b = len(offset)
        mask = torch.zeros(offset[-1], dtype=torch.bool, device=diff.device)

        # Create a tensor to store the number of points in each batch
        offset = torch.cat((torch.tensor([0]).cuda(), offset), dim=0)
        num_points_to_keep = ((offset[1:] - offset[:-1]).float() * top_percentage).long()

        # Compute the top indices for each batch
        top_indices = torch.cat([
            torch.topk(diff[offset[i]:offset[i + 1]], num_points_to_keep[i]).indices + offset[i]
            for i in range(b)
        ])

        # Set the mask for the top points
        mask[top_indices] = True

        return mask


    @torch.no_grad()
    def generate_single_view_mask(self, view1_origin_coord, view1_offset):
        # Calculate batch information for view1
        view1_batch = offset2batch(view1_offset)
        view1_batch_count = view1_batch.bincount()

        # Grid partition
        mask_patch_coord = view1_origin_coord.div(self.mask_grid_size)
        mask_patch_grid_coord = torch.floor(mask_patch_coord)
        mask_patch_cluster = voxel_grid(
            pos=mask_patch_grid_coord, size=1, batch=view1_batch, start=0
        )
        unique, cluster, counts = torch.unique(
            mask_patch_cluster, sorted=True, return_inverse=True, return_counts=True
        )
        patch_num = unique.shape[0]
        patch_max_point = counts.max().item()
        patch2point_map = cluster.new_zeros(patch_num, patch_max_point)
        patch2point_mask = torch.lt(
            torch.arange(patch_max_point).cuda().unsqueeze(0), counts.unsqueeze(-1)
        )
        sorted_cluster_value, sorted_cluster_indices = torch.sort(cluster)
        patch2point_map[patch2point_mask] = sorted_cluster_indices

        # Generate mask
        # assert self.mask_rate <= 0.5
        patch_mask = torch.zeros(patch_num, device=view1_origin_coord.device).int()
        rand_perm = torch.randperm(patch_num)
        mask_patch_num = int(patch_num * self.mask_rate)

        # Mask with tag 1
        patch_mask[rand_perm[0:mask_patch_num]] = 1
        point_mask = torch.zeros(
            view1_origin_coord.shape[0], device=view1_origin_coord.device
        ).int()
        point_mask[
            patch2point_map[patch_mask == 1][patch2point_mask[patch_mask == 1]]
        ] = 1

        # Return the mask for view1
        view1_point_mask = point_mask == 1
        return view1_point_mask

    def forward(self, data_dict, return_point=False, alternate_segment=None):
        # origin_coord和coord的形状相同，因为下采样和裁剪都删除了相同的点
        view1_coord = data_dict["coord"]
        view1_feat = data_dict["feat"]
        view1_offset = data_dict["offset"].int()
        
        if self.Naive_test_mode:
            self.color_head = None
            self.normal_head = None
            self.coord_head = None
            self.use_entropy = False
        else:
            
            if self.mask_type == 'grid':
                view1_origin_coord = data_dict["origin_coord"]
                # 单个view的grid mask
                view1_point_mask = self.generate_single_view_mask(view1_origin_coord, view1_offset)
                # debug: visualize mask
                # print(data_dict["color"].shape)
                # print(view1_origin_coord.shape)
                # print(data_dict["coord"].shape)
                # import open3d as o3d
                # pc = o3d.geometry.PointCloud()
                # pc.points = o3d.utility.Vector3dVector(view1_origin_coord.cpu().numpy())
                # pc.colors = o3d.utility.Vector3dVector((data_dict["color"] * (~view1_point_mask).unsqueeze(1).repeat(1, 3)).cpu().numpy())
                # o3d.io.write_point_cloud('grid_mask_origin.ply', pc)
                # pc = o3d.geometry.PointCloud()
                # pc.points = o3d.utility.Vector3dVector(data_dict["coord"].cpu().numpy())
                # pc.colors = o3d.utility.Vector3dVector(data_dict["color"].cpu().numpy())
                # o3d.io.write_point_cloud('points_transformed.ply', pc)
                # pc = o3d.geometry.PointCloud()
                # pc.points = o3d.utility.Vector3dVector(view1_origin_coord.cpu().numpy())
                # pc.colors = o3d.utility.Vector3dVector(data_dict["color"].cpu().numpy())
                # o3d.io.write_point_cloud('points_origin.ply', pc)
                # print('point cloud saved')
                # exit(0)

            elif self.mask_type == 'bone':
                view1_diff = data_dict["difference"]
                # generate mask from saved difference, mask_rate 表示 mask 掉的点的比例
                view1_point_mask = self.generate_mask_from_saved(view1_diff, view1_offset, self.mask_rate)

            elif self.mask_type == 'random':
                # print('using random mask')
                # view1_origin_coord = data_dict["origin_coord"]
                # view1_n_point = view1_origin_coord.shape[0]
                view1_n_point = view1_coord.shape[0]
                # view1_n_mask = math.ceil(view1_n_point * (1 - self.mask_rate))
                view1_n_mask = math.ceil(view1_n_point * self.mask_rate)
                mask_indices = torch.randperm(view1_n_point)[view1_n_mask:]

                view1_point_mask = torch.zeros((view1_n_point,), dtype=torch.bool, device=view1_coord.device)
                view1_point_mask[mask_indices] = True

            # print('view1_point_mask: ', view1_point_mask.shape, view1_point_mask[:3])
            
            view1_mask_tokens = self.mask_token.expand(view1_coord.shape[0], -1)
            view1_weight = view1_point_mask.unsqueeze(-1).type_as(view1_mask_tokens)
            
            if not self.mask_coord:
                # 保留点的坐标，仅仅mask掉后面的颜色特征
                view1_feat = view1_feat[:,3:] * (1 - view1_weight) + view1_mask_tokens * view1_weight
                view1_feat = torch.cat([view1_coord, view1_feat], dim=-1)
            else:
                # mask掉的点的坐标也需要被mask掉
                # print(view1_feat.shape, view1_mask_tokens.shape, view1_weight.shape)
                view1_feat = view1_feat * (1 - view1_weight) + view1_mask_tokens * view1_weight


        view1_data_dict = dict(
            # origin_coord=view1_origin_coord,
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
        if random.random() < self.view1_mix_prob:
            view1_data_dict["offset"] = torch.cat(
                [view1_offset[1:-1:2], view1_offset[-1].unsqueeze(0)], dim=0
            )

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
        
        # if not self.Naive_test_mode:
        #     result_dict["point_mask"] = view1_point_mask
        #     result_dict["point_feature"] = feat

        if self.color_head is not None:
            
            # if self.use_color_quantization:
            #     assert "color_quant" in data_dict.keys()
            #     view1_color = data_dict["color_quant"]
            #     view1_color_logits = self.color_head(feat[view1_point_mask])
            #     # use cross entropy here
            #     color_loss = self.criteria(view1_color_logits, view1_color[view1_point_mask])

            # else:
            assert "color" in data_dict.keys()
            view1_color = data_dict["color"]
            # 颜色重建loss，只考虑被mask的部分
            view1_color_pred = self.color_head(feat[view1_point_mask])
            color_loss = torch.sum((view1_color_pred - view1_color[view1_point_mask]) ** 2) / view1_color_pred.shape[0]

            color_loss = color_loss * self.reconstruct_weight
            loss = loss + color_loss
            result_dict["color_loss"] = color_loss
        else:
            result_dict["color_loss"] = torch.tensor(0.0, device=feat.device)
        
        if self.normal_head is not None:
            assert "normal" in data_dict.keys()
            view1_normal = data_dict["normal"]
            view1_normal_pred = self.normal_head(feat[view1_point_mask])
            # 法向归一化
            view1_normal_pred = view1_normal_pred / (torch.norm(view1_normal_pred, p=2, dim=1, keepdim=True) + 1e-10)
            # normal_loss = (1 - torch.sum(view1_normal_pred * view1_normal[view1_point_mask], dim=-1)) / view1_normal_pred.shape[0]
            normal_loss = ( 1 - torch.cosine_similarity(view1_normal_pred, view1_normal[view1_point_mask], dim=-1) ).mean()
            normal_loss = normal_loss * self.reconstruct_weight
            loss = loss + normal_loss 
            result_dict["normal_loss"] = normal_loss
        else:
            result_dict["normal_loss"] = torch.tensor(0.0, device=feat.device)
        
        if self.coord_head is not None:
            assert "coord" in data_dict.keys()
            view1_coord = data_dict["coord"]
            view1_coord_pred = self.coord_head(feat[view1_point_mask])
            # 坐标重建loss，只考虑被mask的部分
            coord_loss = torch.sum((view1_coord_pred - view1_coord[view1_point_mask]) ** 2) / view1_coord_pred.shape[0]
            coord_loss = coord_loss * self.reconstruct_weight
            loss = loss + coord_loss
            result_dict["coord_loss"] = coord_loss
        else:
            result_dict["coord_loss"] = torch.tensor(0.0, device=feat.device)
        
        result_dict["loss"] = loss
        
        
        seg_logits = self.seg_head(feat)
        

        # tent
        if self.use_entropy:
            pred_probability = torch.softmax(seg_logits, dim=-1)
            total_entropy = -torch.sum(pred_probability * torch.log(pred_probability + 1e-10), dim=-1)
            result_dict["total_entropy"] = self.entropy_weight * total_entropy.mean()
            result_dict["loss"] += self.entropy_weight * total_entropy.mean()
        else:
            result_dict["total_entropy"] = torch.tensor(0.0, device=feat.device)



        if self.training:
            loss = self.criteria(seg_logits, data_dict["segment"])
            result_dict["loss"] += loss
            result_dict["seg_loss"] = loss
        # eval
        elif "segment" in data_dict.keys() or alternate_segment is not None:
            # print('seg_logits: ', seg_logits.shape, 'segment.min()', data_dict["segment"].min(), 'segment.max()', data_dict["segment"].max())
            # seg_loss = torch.tensor(0.0)
            if alternate_segment is not None:
                seg_loss = self.criteria(seg_logits, alternate_segment)
            else:
                seg_loss = self.criteria(seg_logits, data_dict["segment"])

            result_dict["seg_loss"] = seg_loss
            # 这里注释掉因为TTT的时候也会用到这个来看看情况，但如果加入进loss的话就会参与TTT反向传播
            # 注释掉进一步导致eval阶段loss变小
            # result_dict["loss"] += seg_loss
            result_dict["loss"] += torch.tensor(0.0, device=feat.device)
            result_dict["seg_logits"] = seg_logits
        # test
        else:
            result_dict["seg_loss"] = torch.tensor(0.0)
            result_dict["seg_logits"] = seg_logits
                

        
        return result_dict

'''
Please read the paper in the root folder `TTT-KD_Test-Time_Training_for_3D_Semantic_Segmentation_Through_Knowledge_Distillation_From_Foundation_Models.pdf`. Your goal is to implement the algorithm. Instructions:
1. Please implement the model and the tester, along with a default config. The current model is just a placeholder.
2. Please refer to `pointcept/models/sceneTTT/sceneTTT_v1m1.py`. This is the implementation of a simpler TTT algorithm, using feature completion as the auxiliary task. You can follow the code structure.
  2.1 The sceneTTT model is implemented in the mentioned file, and its tester `SemSegTrainingTester` is implemented in `pointcept/engines/test.py`. Ignore SemSegTrainingTesterV2 at this moment. You need to create a new tester for TTT-KD.
  2.2 You can slightly modify the data processing pipeline when needed. For example, I modified `DefaultDataset` in `pointcept/datasets/defaults.py` to pass `scene_dict` to the tester for use.
  2.3 For the configs, refer to `configs/sceneTTT/joint-train-sceneTTT-v1m1-scannet.py`.
3. TTT-KD needs 2D input. Please read Concerto's implementation to learn how to load / process images. Concerto is a PTv3 model pretrained with posed 2D images.
  3.1 Concerto's pretrain config is in `configs/concerto/pretrain-concerto-v1m1-0-base.py`, and the model is in `pointcept/models/concerto/concerto_v1m1_base.py`.
  3.2 Please read the code to learn how to process images. We are only using scannet dataset located at `data/concerto_scannet`.
4. Now you know how to write TTT algorithms and process multimodal data. Please implement TTT-KD algorithm. Just write the code for the in-domain transfer on scannet, because it's the only dataset available now.
5. You don't need to run it. I will double check the code and run experiments myself.
'''