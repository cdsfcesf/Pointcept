"""
TTT-KD: Test-Time Training for 3D Semantic Segmentation through
Knowledge Distillation from Foundation Models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from pointcept.models.builder import MODELS, build_model
from pointcept.models.losses import build_criteria
from pointcept.models.utils import offset2batch
from pointcept.models.utils.structure import Point

import time


@MODELS.register_module("TTTKD-v1m2")
class TTTKDV1M2(nn.Module):
    def __init__(
        self,
        backbone,
        backbone_out_channels,
        num_classes,
        criteria,
        image_weight_path="facebook/dinov2-large",
        image_weight_name="dinov2_vitl14",
        image_feature_dim=1024,
        kd_hidden_channels=256,
        kd_projection_dim=128,
        kd_loss_weight=1.0,
        seg_loss_weight=1.0,
        kd_pair_budget=65536,
        patch_h=37,
        patch_w=37,
        enc2d_cos_shift=False,
        use_preprocessed_feature2d=False,
        naive_test_mode=False,
        freeze_backbone=False,
        freeze_seghead=False,
        freeze_kd_head=False,
    ):
        super().__init__()
        self.naive_test_mode = naive_test_mode
        self.backbone = build_model(backbone)
        self.num_classes = num_classes
        self.criteria = build_criteria(criteria)

        self.image_weight_name = image_weight_name
        self.image_weight_path = image_weight_path
        self.image_feature_dim = image_feature_dim
        self.kd_projection_dim = kd_projection_dim
        self.kd_loss_weight = kd_loss_weight
        self.seg_loss_weight = seg_loss_weight
        self.kd_pair_budget = kd_pair_budget
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.enc2d_cos_shift = enc2d_cos_shift
        self.use_preprocessed_feature2d = use_preprocessed_feature2d

        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        if not self.naive_test_mode:
            self.kd_head_3d = nn.Sequential(
                nn.Linear(backbone_out_channels, kd_hidden_channels),
                # nn.GELU(),
                # nn.Linear(kd_hidden_channels, kd_projection_dim),
            )
            self.kd_head_2d = nn.Sequential(
                nn.Linear(image_feature_dim, kd_hidden_channels),
                # nn.GELU(),
                # nn.Linear(kd_hidden_channels, kd_projection_dim),
            )
            if not self.use_preprocessed_feature2d:
                self.enc2d_model = AutoModel.from_pretrained(
                    image_weight_path, trust_remote_code=True
                )
                self.enc2d_model.eval()
                self.enc2d_model.requires_grad_(False)
            else:
                self.enc2d_model = None
        else:
            self.kd_head_3d = None
            self.kd_head_2d = None
            self.enc2d_model = None

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        if freeze_seghead:
            for p in self.seg_head.parameters():
                p.requires_grad = False
        if freeze_kd_head:
            for module in (self.kd_head_3d, self.kd_head_2d):
                if module is not None:
                    for p in module.parameters():
                        p.requires_grad = False

    def extract_backbone_feat(self, data_dict):
        backbone_out = self.backbone(data_dict)
        if isinstance(backbone_out, Point):
            point = backbone_out
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feat = point.feat
        else:
            feat = backbone_out
        return feat

    @torch.no_grad()
    def enc2d_forward(self, images):
        assert self.enc2d_model is not None
        if images.numel() == 0:
            return images.new_zeros(
                (0, self.patch_h * self.patch_w, self.image_feature_dim)
            )
        if "radio" in self.image_weight_name:
            _, features = self.enc2d_model(images)
            features = features.reshape(
                -1, self.patch_h * self.patch_w, self.image_feature_dim
            )
            return features
        if hasattr(self.enc2d_model, "vision_model"):
            outputs = self.enc2d_model.vision_model(images)
            features = outputs.last_hidden_state
        else:
            outputs = self.enc2d_model(images)
            features = outputs.last_hidden_state[:, -self.patch_h * self.patch_w :, :]
        return features

    def kd_loss(self, feat, data_dict):
        def zero_loss():
            if self.kd_head_3d is None:
                return feat.sum() * 0.0
            dummy_2d = feat.new_zeros((1, self.image_feature_dim))
            return (
                self.kd_head_3d(feat).sum() + self.kd_head_2d(dummy_2d).sum()
            ) * 0.0

        if self.naive_test_mode:
            return feat.sum() * 0.0
        if (
            "feature2d" not in data_dict
            and "images" not in data_dict
            or "correspondence" not in data_dict
            or "img_num" not in data_dict
        ):
            return zero_loss()

        correspondence = data_dict["correspondence"]
        img_num = data_dict["img_num"].long().view(-1)
        feature2d = data_dict.get("feature2d", None)
        images = data_dict.get("images", None)
        no_2d_input = (
            (feature2d is None or feature2d.numel() == 0)
            and (images is None or images.numel() == 0)
        )
        if no_2d_input or correspondence.numel() == 0 or img_num.sum() == 0:
            return self.kd_head(feat).sum() * 0.0

        valid = torch.any(correspondence != -1, dim=-1)
        if valid.sum() == 0:
            return self.kd_head(feat).sum() * 0.0

        point_index, view_index = torch.where(valid)
        if self.kd_pair_budget is not None and point_index.numel() > self.kd_pair_budget:
            perm = torch.randperm(point_index.numel(), device=feat.device)[
                : self.kd_pair_budget
            ]
            point_index = point_index[perm]
            view_index = view_index[perm]

        batch_index = offset2batch(data_dict["offset"].int())[point_index]
        img_offset = torch.cat(
            [img_num.new_zeros(1), torch.cumsum(img_num, dim=0)], dim=0
        )
        in_range = view_index < img_num[batch_index]
        point_index = point_index[in_range]
        view_index = view_index[in_range]
        batch_index = batch_index[in_range]
        if point_index.numel() == 0:
            return zero_loss()

        patch_coord = correspondence[point_index, view_index].long()
        row = patch_coord[:, 0]
        col = patch_coord[:, 1]
        in_patch = (
            (row >= 0)
            & (row < self.patch_h)
            & (col >= 0)
            & (col < self.patch_w)
        )
        point_index = point_index[in_patch]
        view_index = view_index[in_patch]
        batch_index = batch_index[in_patch]
        row = row[in_patch]
        col = col[in_patch]
        if point_index.numel() == 0:
            return zero_loss()

        if feature2d is None:
            with torch.no_grad():
                feature2d = self.enc2d_forward(images)
        feature2d = feature2d.contiguous().view(-1, feature2d.shape[-1])

        image_index = img_offset[batch_index] + view_index
        feature_index = image_index * self.patch_h * self.patch_w + row * self.patch_w + col
        feature2d_pair = feature2d[feature_index]
        feature3d_pair = self.kd_head_3d(feat[point_index])
        feature2d_pair = self.kd_head_2d(feature2d_pair.to(feature3d_pair.dtype))

        if self.enc2d_cos_shift:
            feature2d_pair = feature2d_pair - feature2d_pair.mean(dim=-1, keepdim=True)
            feature3d_pair = feature3d_pair - feature3d_pair.mean(dim=-1, keepdim=True)
        
        # print('2d pair: ', feature2d_pair[:10])
        # print('3d pair: ', feature3d_pair[:10])
        # print('similarity:', F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1))
        # print('kd_loss:', (1 - F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1)).mean())

        return (1 - F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1)).mean()

    def forward(self, data_dict, mode=None, alternate_segment=None):
        # print("batch: ", data_dict["coord"].shape, data_dict["offset"], flush=True)
        # torch.cuda.synchronize()
        # start_time = time.time()
        feat = self.extract_backbone_feat(data_dict)
        seg_logits = self.seg_head(feat)
        # torch.cuda.synchronize()
        # time_1 = time.time() - start_time

        kd_loss = self.kd_loss(feat, data_dict)
        # print('kd_loss:', kd_loss, flush=True)
        # torch.cuda.synchronize()
        # time_2 = time.time() - start_time

        seg_loss = None
        # print(f' - seg_loss1: {time.time() - start_time:.4f} s')
        if "segment" in data_dict or alternate_segment is not None:
            segment = alternate_segment if alternate_segment is not None else data_dict["segment"]
            # print(f' - seg_loss2: {time.time() - start_time:.4f} s')
            seg_loss = self.criteria(seg_logits, segment)
            # print(f' - seg_loss3: {time.time() - start_time:.4f} s')
        else:
            seg_loss = torch.tensor(0.0, device=feat.device)

        # torch.cuda.synchronize()
        # time_3 = time.time() - start_time

        if self.training:
            if self.naive_test_mode:
                loss = seg_loss
            else:
                loss = self.seg_loss_weight * seg_loss + self.kd_loss_weight * kd_loss
        elif mode == "ttt":
            loss = self.kd_loss_weight * kd_loss
        else:
            loss = torch.tensor(0.0, device=feat.device)

        result_dict = dict(
            loss=loss,
            seg_loss=seg_loss,
            kd_loss=kd_loss
        )
        # result_dict only accepts scalars during training
        if not self.training:
            result_dict["seg_logits"] = seg_logits
        # torch.cuda.synchronize()
        # time_4 = time.time() - start_time
        # print(f'forward(): {time_4:.4f} s ({time_1:.3f}, {time_2 - time_1:.3f}, {time_3 - time_2:.3f}, {time_4 - time_3:.3f})')
        return result_dict

'''
TODO:
2. Preprocess image features (and loading speed) to reduce GPU memory (to use batch_size = 3).

Please optimize the code. There are two bottlenecks:
1. ScanNetImagePointDataset in `pointcept/datasets/scannet.py`. `get_data()` takes ~6s to load the point cloud and 50 images. Processing images and resize correspondence are time-consuming.
2. `kd_loss()` in TTTKDV1M1. We call end2d_forward() every time, consuming GPU memory.
Please write a short script in `tools/` folder to preprocess something to speed it up. This is a rough plan:
1. In this script, preprocess the 2D features of the images, and save them in npy files.
   1.1 Load and preprocess 2D images and correspondence in this script. You can try to directly use the dataset.
   1.2 Specify parameters like `patch_h, crop_h` in the script so that they are consistent with training pipeline.
   1.3 Do the time-consuming work mentioned above in get_data() in this script, so that we do not do them again during training.
2. Save 2D features and correspondences in `data/concerto_scannet/images_preprocessed`, with similiar formats.
3. Create another dataset to load the preprocessed data. Note that you don't need to load images with PIL in this dataset.
4. Modify TTTKDV1M1 so that it directly use loaded feature2d if provided.
'''
