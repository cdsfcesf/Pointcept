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
from pointcept.models.modules import PointModel
from pointcept.models.utils import offset2batch
from pointcept.models.utils.structure import Point

import time


@MODELS.register_module("TTTKD-v1m1")
class TTTKDV1M1(PointModel):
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
        warmup_en=False,
        warmup_epoch=10,
    ):
        super().__init__()
        self.naive_test_mode = naive_test_mode
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone)
        self.num_classes = num_classes
        self.criteria = build_criteria(criteria)

        self.image_weight_name = image_weight_name
        self.image_weight_path = image_weight_path
        self.image_feature_dim = image_feature_dim
        self.kd_loss_weight = kd_loss_weight
        self.warmup_en = warmup_en
        self.warmup_epoch = warmup_epoch
        self.kd_warmup_scale = 1.0
        if warmup_epoch < 0:
            raise ValueError("warmup_epoch must be non-negative")
        self.seg_loss_weight = seg_loss_weight
        self.kd_pair_budget = kd_pair_budget
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.enc2d_cos_shift = enc2d_cos_shift
        self.use_preprocessed_feature2d = use_preprocessed_feature2d
        # These are configured by SemSegTTTKDTester. Keeping them disabled here
        # preserves pair sampling during joint training and ordinary inference.
        self.ttt_reliability_enable = False
        self.ttt_reliability_diagnostics = False
        self.ttt_reliability_sample_points = 16384
        self.ttt_reliability_multi_view_only = False

        if not self.naive_test_mode:
            self.kd_head = nn.Sequential(
                nn.Linear(backbone_out_channels, kd_hidden_channels),
                nn.GELU(),
                nn.Linear(kd_hidden_channels, image_feature_dim),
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
            self.kd_head = None
            self.enc2d_model = None

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        if freeze_seghead:
            for p in self.seg_head.parameters():
                p.requires_grad = False
        if freeze_kd_head:
            if self.kd_head is not None:
                for p in self.kd_head.parameters():
                    p.requires_grad = False

    def before_step(self):
        self.kd_warmup_scale = 1.0
        if self.warmup_en and self.warmup_epoch > 0:
            # Trainer epochs contain epoch / eval_epoch dataset repetitions.
            # Deriving progress here also preserves the schedule on resume.
            progress = (
                self.trainer.epoch
                + self.trainer.comm_info["iter"] / len(self.trainer.train_loader)
            ) * (self.trainer.cfg.epoch / self.trainer.cfg.eval_epoch)
            self.kd_warmup_scale = min(progress / self.warmup_epoch, 1.0)
        if self.trainer.writer is not None:
            step = (
                self.trainer.epoch * len(self.trainer.train_loader)
                + self.trainer.comm_info["iter"]
            )
            self.trainer.writer.add_scalar(
                "params/kd_loss_weight",
                self.kd_loss_weight * self.kd_warmup_scale,
                step,
            )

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

    @staticmethod
    def point_image_batch(data_dict):
        """Map each point to its source image group, including after mixing."""
        if "point_img_batch" in data_dict:
            return data_dict["point_img_batch"].long()
        return offset2batch(data_dict["offset"].int())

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

    @torch.no_grad()
    def measure_2d_reliability(self, data_dict, sample_points=16384, hist_bins=10):
        """Measure cross-view DINO feature agreement for randomly sampled points."""
        required_keys = ("correspondence", "img_num", "offset")
        if any(key not in data_dict for key in required_keys):
            return None

        correspondence = data_dict["correspondence"]
        img_num = data_dict["img_num"].long().view(-1)
        if correspondence.numel() == 0 or img_num.sum() == 0:
            return None

        feature2d = data_dict.get("feature2d", None)
        images = data_dict.get("images", None)
        if feature2d is None:
            if images is None or images.numel() == 0:
                return None
            feature2d = self.enc2d_forward(images)
        if feature2d.numel() == 0:
            return None

        num_points = correspondence.shape[0]
        sample_count = min(int(sample_points), num_points)
        if sample_count == 0:
            return None
        sample_index = torch.randperm(num_points, device=correspondence.device)[
            :sample_count
        ]
        sampled_correspondence = correspondence[sample_index]
        sampled_batch = self.point_image_batch(data_dict)[sample_index]

        # Float32 accumulation makes the agreement statistic insensitive to the
        # storage precision of preprocessed DINO features.
        feature_sum = torch.zeros(
            (sample_count, feature2d.shape[-1]),
            device=feature2d.device,
            dtype=torch.float32,
        )
        visible_count = torch.zeros(
            sample_count, device=feature2d.device, dtype=torch.long
        )
        image_offset = torch.cat(
            [img_num.new_zeros(1), torch.cumsum(img_num, dim=0)], dim=0
        )

        for batch_id in range(img_num.numel()):
            batch_mask = sampled_batch == batch_id
            for view_id in range(int(img_num[batch_id].item())):
                patch_coord = sampled_correspondence[:, view_id].long()
                row, col = patch_coord[:, 0], patch_coord[:, 1]
                valid = (
                    batch_mask
                    & (row >= 0)
                    & (row < self.patch_h)
                    & (col >= 0)
                    & (col < self.patch_w)
                )
                local_index = torch.where(valid)[0]
                if local_index.numel() == 0:
                    continue

                image_index = image_offset[batch_id] + view_id
                patch_index = row[local_index] * self.patch_w + col[local_index]
                view_feature = feature2d[image_index, patch_index].float()
                if self.enc2d_cos_shift:
                    view_feature = view_feature - view_feature.mean(
                        dim=-1, keepdim=True
                    )
                view_feature = F.normalize(view_feature, dim=-1)
                feature_sum.index_add_(0, local_index, view_feature)
                visible_count.index_add_(
                    0, local_index, torch.ones_like(local_index)
                )

        # The norm of the mean unit feature is one for perfect cross-view
        # agreement and approaches zero as observations become inconsistent.
        multi_view = visible_count >= 2
        reliability = (
            feature_sum[multi_view].norm(dim=-1)
            / visible_count[multi_view].float()
        ).clamp_(0.0, 1.0)
        if reliability.numel():
            histogram = torch.histc(
                reliability, bins=int(hist_bins), min=0.0, max=1.0
            ).long()
        else:
            histogram = torch.zeros(
                int(hist_bins), device=feature2d.device, dtype=torch.long
            )

        return dict(
            sampled_points=sample_count,
            visible_mean=visible_count.float().mean().item(),
            visible_min=visible_count.min().item(),
            visible_max=visible_count.max().item(),
            zero_visible=(visible_count == 0).sum().item(),
            single_visible=(visible_count == 1).sum().item(),
            multi_visible=multi_view.sum().item(),
            reliability_mean=(
                reliability.mean().item() if reliability.numel() else float("nan")
            ),
            reliability_min=(
                reliability.min().item() if reliability.numel() else float("nan")
            ),
            reliability_max=(
                reliability.max().item() if reliability.numel() else float("nan")
            ),
            histogram=histogram.cpu().tolist(),
            hist_bins=int(hist_bins),
        )

    def reliability_kd_loss(
        self, feat, data_dict, feature2d, correspondence, img_num
    ):
        num_points, num_views = correspondence.shape[:2]
        point_batch = self.point_image_batch(data_dict)
        row = correspondence[..., 0]
        col = correspondence[..., 1]
        valid = (
            (row >= 0)
            & (row < self.patch_h)
            & (col >= 0)
            & (col < self.patch_w)
        )
        view_id_grid = torch.arange(num_views, device=feat.device).view(1, -1)
        valid &= view_id_grid < img_num[point_batch].view(-1, 1)
        visible_count = valid.sum(dim=1)

        target_count = min(self.ttt_reliability_sample_points, num_points)
        if self.ttt_reliability_multi_view_only:
            selected_parts = []
            selected_count = 0
            sampled = torch.zeros(num_points, device=feat.device, dtype=torch.bool)
            for _ in range(4):
                remaining = torch.where(~sampled)[0]
                if remaining.numel() == 0 or selected_count >= target_count:
                    break
                draw_count = min(target_count, remaining.numel())
                candidate = remaining[
                    torch.randperm(remaining.numel(), device=feat.device)[:draw_count]
                ]
                sampled[candidate] = True
                candidate = candidate[visible_count[candidate] >= 2]
                candidate = candidate[: target_count - selected_count]
                if candidate.numel():
                    selected_parts.append(candidate)
                    selected_count += candidate.numel()
            if not selected_parts:
                return None
            selected_point = torch.cat(selected_parts)
        else:
            visible_point = torch.where(visible_count > 0)[0]
            if visible_point.numel() == 0:
                return None
            selected_point = visible_point[
                torch.randperm(visible_point.numel(), device=feat.device)[
                    :target_count
                ]
            ]

        if selected_point.numel() == 0:
            return None

        pair_point, view_index = torch.where(valid[selected_point])
        point_index = selected_point[pair_point]
        batch_index = point_batch[point_index]
        pair_row = row[point_index, view_index].long()
        pair_col = col[point_index, view_index].long()

        image_offset = torch.cat(
            [img_num.new_zeros(1), torch.cumsum(img_num, dim=0)], dim=0
        )
        image_index = image_offset[batch_index] + view_index
        feature_index = (
            image_index * self.patch_h * self.patch_w
            + pair_row * self.patch_w
            + pair_col
        )
        feature2d = feature2d.contiguous().view(-1, feature2d.shape[-1])
        feature2d_pair = feature2d[feature_index]
        feature3d_point = self.kd_head(feat[selected_point])

        if self.enc2d_cos_shift:
            feature2d_pair = feature2d_pair - feature2d_pair.mean(
                dim=-1, keepdim=True
            )
            feature3d_point = feature3d_point - feature3d_point.mean(
                dim=-1, keepdim=True
            )

        # Reliability is the concentration of normalized 2D features observed
        # for each point. KD is first averaged over views, then over points, so
        # points visible in many images do not dominate the objective.
        normalized_2d = F.normalize(feature2d_pair.float(), dim=-1)
        feature_sum = torch.zeros(
            (selected_point.numel(), normalized_2d.shape[-1]),
            device=feat.device,
            dtype=torch.float32,
        )
        feature_sum.index_add_(0, pair_point, normalized_2d)
        pair_count = torch.bincount(
            pair_point, minlength=selected_point.numel()
        ).float()
        reliability = (feature_sum.norm(dim=-1) / pair_count).clamp_(0.0, 1.0)

        feature2d_pair = feature2d_pair.to(feature3d_point.dtype)
        pair_loss = 1 - F.cosine_similarity(
            feature3d_point[pair_point], feature2d_pair, dim=-1
        )
        point_loss = torch.zeros(
            selected_point.numel(), device=feat.device, dtype=pair_loss.dtype
        )
        point_loss.index_add_(0, pair_point, pair_loss)
        point_loss = point_loss / pair_count.to(point_loss.dtype)
        reliability = reliability.to(point_loss.dtype)
        self.last_reliability_kd_stats = dict(
            selected_points=selected_point.numel(),
            selected_pairs=pair_point.numel(),
            visible_mean=pair_count.mean().detach(),
            visible_min=pair_count.min().detach(),
            visible_max=pair_count.max().detach(),
            reliability_mean=reliability.mean().detach(),
        )
        return (point_loss * reliability).sum() / reliability.sum().clamp_min(1e-6)

    def kd_loss(self, feat, data_dict, reliability_sampling=False):
        def zero_loss():
            if self.kd_head is None:
                return torch.tensor(0.0, device=feat.device)
            return self.kd_head(feat[:1]).sum() * 0.0

        if self.naive_test_mode:
            return zero_loss()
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
            return zero_loss()

        if reliability_sampling:
            if feature2d is None:
                with torch.no_grad():
                    feature2d = self.enc2d_forward(images)
            loss = self.reliability_kd_loss(
                feat, data_dict, feature2d, correspondence, img_num
            )
            return zero_loss() if loss is None else loss

        valid = torch.any(correspondence != -1, dim=-1)
        if valid.sum() == 0:
            return zero_loss()

        point_index, view_index = torch.where(valid)
        if self.kd_pair_budget is not None and point_index.numel() > self.kd_pair_budget:
            perm = torch.randperm(point_index.numel(), device=feat.device)[
                : self.kd_pair_budget
            ]
            point_index = point_index[perm]
            view_index = view_index[perm]

        batch_index = self.point_image_batch(data_dict)[point_index]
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
        feature3d_pair = self.kd_head(feat[point_index])
        feature2d_pair = feature2d_pair.to(feature3d_pair.dtype)

        if self.enc2d_cos_shift:
            feature2d_pair = feature2d_pair - feature2d_pair.mean(dim=-1, keepdim=True)
            feature3d_pair = feature3d_pair - feature3d_pair.mean(dim=-1, keepdim=True)
        
        # print('2d pair: ', feature2d_pair[:10])
        # print('3d pair: ', feature3d_pair[:10])
        # print('similarity:', F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1))
        # print('kd_loss:', (1 - F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1)).mean())

        return (1 - F.cosine_similarity(feature3d_pair, feature2d_pair, dim=-1)).mean()

    def forward(self, data_dict, mode=None, alternate_segment=None):
        # torch.cuda.synchronize()
        # start_time = time.time()
        feat = self.extract_backbone_feat(data_dict)
        seg_logits = self.seg_head(feat)
        # torch.cuda.synchronize()
        # time_1 = time.time() - start_time

        kd_loss = self.kd_loss(
            feat,
            data_dict,
            reliability_sampling=(
                mode == "ttt" and self.ttt_reliability_enable
            ),
        )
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
                loss = (
                    self.seg_loss_weight * seg_loss
                    + self.kd_loss_weight * self.kd_warmup_scale * kd_loss
                )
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
