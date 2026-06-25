"""
ScanNet20 / ScanNet200 / ScanNet Data Efficient Dataset

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import os
import glob
import numpy as np
import torch
from copy import deepcopy
from torch.utils.data import Dataset
from collections.abc import Sequence

from pointcept.utils.logger import get_root_logger
from pointcept.utils.cache import shared_dict
from .builder import DATASETS
from PIL import Image
from .defaults import DefaultDataset, DefaultImagePointDataset
from .transform import Compose, TRANSFORMS
from .preprocessing.scannet.meta_data.scannet200_constants import (
    VALID_CLASS_IDS_20,
    VALID_CLASS_IDS_200,
)
import time


@DATASETS.register_module()
class ScanNetDataset(DefaultDataset):
    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "segment20",
        "instance",
        "difference",
    ]
    class2id = np.array(VALID_CLASS_IDS_20)

    def __init__(
        self,
        lr_file=None,
        la_file=None,
        **kwargs,
    ):
        self.lr = np.loadtxt(lr_file, dtype=str) if lr_file is not None else None
        self.la = torch.load(la_file) if la_file is not None else None
        super().__init__(**kwargs)

    def get_data_list(self):
        if self.lr is None:
            data_list = super().get_data_list()
        else:
            data_list = [
                os.path.join(self.data_root, "train", name) for name in self.lr
            ]
        return data_list

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        split = self.get_split_name(idx)
        if self.cache:
            cache_name = f"pointcept-{name}"
            return shared_dict(cache_name)

        data_dict = {}
        assets = os.listdir(data_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(data_path, asset))
        data_dict["name"] = name
        data_dict["split"] = split
        data_dict["coord"] = data_dict["coord"].astype(np.float32)
        data_dict["color"] = data_dict["color"].astype(np.float32)
        data_dict["normal"] = data_dict["normal"].astype(np.float32)
        if "segment20" in data_dict.keys():
            data_dict["segment"] = (
                data_dict.pop("segment20").reshape([-1]).astype(np.int32)
            )
        elif "segment200" in data_dict.keys():
            data_dict["segment"] = (
                data_dict.pop("segment200").reshape([-1]).astype(np.int32)
            )
        else:
            data_dict["segment"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )

        if "instance" in data_dict.keys():
            data_dict["instance"] = (
                data_dict.pop("instance").reshape([-1]).astype(np.int32)
            )
        else:
            data_dict["instance"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )
        if self.la:
            sampled_index = self.la[self.get_data_name(idx)]
            mask = np.ones_like(data_dict["segment"], dtype=bool)
            mask[sampled_index] = False
            data_dict["segment"][mask] = self.ignore_index
            data_dict["sampled_index"] = sampled_index
        return data_dict


@DATASETS.register_module()
class ScanNet200Dataset(ScanNetDataset):
    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "segment200",
        "instance",
    ]
    class2id = np.array(VALID_CLASS_IDS_200)


@DATASETS.register_module()
class ScanNetImagePointDataset(DefaultImagePointDataset):
    PC_VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "superpoint",
        "pose",
        "segment20",
        "instance",
        "strength",
    ]

    def __init__(self, **kwargs):
        super(ScanNetImagePointDataset, self).__init__(**kwargs)

    def get_data(self, idx):
        # start_time = time.time()

        data_dict = {}
        name = self.get_data_name(idx)
        split = self.get_split_name(idx)
        data_dict["name"] = name
        data_dict["split"] = split
        data_path = self.data_list[name]

        pointclouds_path = data_path["pointclouds"]
        assets = os.listdir(pointclouds_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.PC_VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(pointclouds_path, asset))
        # print(f'get_data() 1: {time.time() - start_time:.4f} s')
        if self.if_img:
            imgs_path = data_path["images"]
            imgs = [Image.open(asset) for asset in imgs_path]
            if len(imgs) > 0:
                img_width, img_height = imgs[0].size
                div_w = img_width // self.patch_w
                div_h = img_height // self.patch_h
                div_min = max(min(div_w, div_h), 1)
                crop_img_width = div_min * self.patch_w
                crop_img_height = div_min * self.patch_h
                left = int((img_width - crop_img_width) / 2)
                top = int((img_height - crop_img_height) / 2)
                right = int((img_width + crop_img_width) / 2)
                bottom = int((img_height + crop_img_height) / 2)
                imgs = [img.crop((left, top, right, bottom)) for img in imgs]
                imgs = [self.transform_img(img) for img in imgs]
                imgs_list = torch.stack(imgs)
                data_dict["images"] = imgs_list.float()
            else:
                data_dict["images"] = torch.empty(
                    (
                        0,
                        3,
                        self.patch_h * self.patch_size,
                        self.patch_w * self.patch_size,
                    )
                )
            data_dict["img_num"] = np.array(
                [data_dict["images"].shape[0]], dtype=np.int32
            )
            # print(f'get_data() 2: {time.time() - start_time:.4f} s')

            correspondences_path = data_path["correspondences"]
            correspondence_infos = np.ones(
                (data_dict["coord"].shape[0], len(correspondences_path), 2),
                dtype=np.float32,
            ) * (-1)
            for asset_id, asset in enumerate(correspondences_path):
                correspondence_info = np.load(asset).astype(np.float32)
                if np.array_equal(correspondence_info, -np.ones((1, 3))):
                    continue
                correspondence_info = self.resize_correspondence_info(
                    correspondence_info,
                    (self.patch_h * self.patch_size, self.patch_w * self.patch_size),
                    (img_height, img_width),
                    (left, top, right, bottom),
                    self.patch_size,
                )
                correspondence_infos[
                    correspondence_info[:, -1].astype(np.int32), asset_id, :
                ] = correspondence_info[:, :-1]
            data_dict["correspondence"] = correspondence_infos  # .reshape(-1, 2)

        # print(f'get_data() 3: {time.time() - start_time:.4f} s')

        data_dict["coord"] = data_dict["coord"].astype(np.float32)
        data_dict["color"] = data_dict["color"].astype(np.float32)
        data_dict["normal"] = data_dict["normal"].astype(np.float32)

        if "segment20" in data_dict.keys():
            data_dict["segment"] = data_dict.pop("segment20").reshape([-1]).astype(np.int32)
        elif "segment" in data_dict.keys():
            data_dict["segment"] = data_dict["segment"].reshape([-1]).astype(np.int32)
        elif "segment200" in data_dict.keys():
            data_dict["segment"] = data_dict.pop("segment200").reshape([-1]).astype(np.int32)
        else:
            data_dict["segment"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )

        if "instance" in data_dict.keys():
            data_dict["instance"] = data_dict["instance"].reshape([-1]).astype(np.int32)
        else:
            data_dict["instance"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )
        # print(f'get_data() end: {time.time() - start_time:.4f} s')
        return data_dict


@DATASETS.register_module()
class ScanNetPreprocessedImagePointDataset(ScanNetImagePointDataset):
    def __init__(
        self,
        preprocessed_root="data/concerto_scannet/images_preprocessed",
        image_feature_dim=1024,
        **kwargs,
    ):
        self.preprocessed_root = preprocessed_root
        self.image_feature_dim = image_feature_dim
        super().__init__(**kwargs)

    def get_preprocessed_path(self, asset_path, subdir):
        parts = asset_path.replace("\\", "/").split("/")
        image_idx = parts.index("images")
        split, scene = parts[image_idx + 1], parts[image_idx + 2]
        stem = os.path.splitext(parts[-1])[0]
        return os.path.join(
            self.preprocessed_root, split, scene, subdir, f"{stem}.npy"
        )

    def get_data(self, idx):
        start_time = time.time()
        data_dict = {}
        name = self.get_data_name(idx)
        split = self.get_split_name(idx)
        data_dict["name"] = name
        data_dict["split"] = split
        data_path = self.data_list[name]

        pointclouds_path = data_path["pointclouds"]
        assets = os.listdir(pointclouds_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.PC_VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(pointclouds_path, asset))

        # print(f'get_data() 1: {time.time() - start_time:.4f} s')
        time_1 = time.time() - start_time
        if self.if_img:
            image_paths = data_path["images"]
            correspondence_paths = data_path["correspondences"]
            feature_list = []
            valid_corr_paths = []
            for image_path, corr_path in zip(image_paths, correspondence_paths):
                feature_path = self.get_preprocessed_path(image_path, "feature2d")
                preprocessed_corr_path = self.get_preprocessed_path(
                    corr_path, "correspondence"
                )
                if not os.path.isfile(feature_path):
                    raise FileNotFoundError(
                        f"Preprocessed 2D feature not found: {feature_path}"
                    )
                if not os.path.isfile(preprocessed_corr_path):
                    raise FileNotFoundError(
                        f"Preprocessed correspondence not found: {preprocessed_corr_path}"
                    )
                feature_list.append(torch.from_numpy(np.load(feature_path)))
                valid_corr_paths.append(preprocessed_corr_path)

            if len(feature_list) > 0:
                data_dict["feature2d"] = torch.stack(feature_list, dim=0)
            else:
                data_dict["feature2d"] = torch.empty(
                    (0, self.patch_h * self.patch_w, self.image_feature_dim),
                    dtype=torch.float16,
                )
            data_dict["img_num"] = np.array(
                [data_dict["feature2d"].shape[0]], dtype=np.int32
            )

            # print(f'get_data() 2: {time.time() - start_time:.4f} s')
            time_2 = time.time() - start_time
            correspondence_infos = np.ones(
                (data_dict["coord"].shape[0], len(valid_corr_paths), 2),
                dtype=np.float32,
            ) * (-1)
            for asset_id, asset in enumerate(valid_corr_paths):
                correspondence_info = np.load(asset).astype(np.float32)
                if np.array_equal(correspondence_info, -np.ones((1, 3))):
                    continue
                correspondence_infos[
                    correspondence_info[:, -1].astype(np.int32), asset_id, :
                ] = correspondence_info[:, :-1]
            data_dict["correspondence"] = correspondence_infos

        # print(f'get_data() 3: {time.time() - start_time:.4f} s')
        time_3 = time.time() - start_time

        data_dict["coord"] = data_dict["coord"].astype(np.float32)
        data_dict["color"] = data_dict["color"].astype(np.float32)
        data_dict["normal"] = data_dict["normal"].astype(np.float32)

        if "segment20" in data_dict.keys():
            data_dict["segment"] = data_dict.pop("segment20").reshape([-1]).astype(np.int32)
        elif "segment" in data_dict.keys():
            data_dict["segment"] = data_dict["segment"].reshape([-1]).astype(np.int32)
        elif "segment200" in data_dict.keys():
            data_dict["segment"] = data_dict.pop("segment200").reshape([-1]).astype(np.int32)
        else:
            data_dict["segment"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )

        if "instance" in data_dict.keys():
            data_dict["instance"] = data_dict["instance"].reshape([-1]).astype(np.int32)
        else:
            data_dict["instance"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )
        # print(f'get_data() done: {time.time() - start_time:.4f} s ({time_1:.3f}, {time_2 - time_1:.3f}, {time_3 - time_2:.3f}, {time.time() - time_3 - start_time:.3f})')
        return data_dict
