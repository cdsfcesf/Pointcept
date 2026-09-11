"""Concerto S3DIS rooms with cached DINOv2 features for episodic TTT-KD."""

import json
from pathlib import Path

from .builder import DATASETS
from .scannet import ScanNetPreprocessedImagePointDataset


@DATASETS.register_module()
class S3DISPreprocessedImagePointDataset(ScanNetPreprocessedImagePointDataset):
    PC_VALID_ASSETS = ["coord", "color", "normal", "segment", "instance"]

    def __init__(self, split_root=None, **kwargs):
        self.split_root = split_root
        super().__init__(**kwargs)

    def get_data_list(self):
        root = Path(self.split_root or Path(self.data_root) / "splits")
        splits = [self.split] if isinstance(self.split, str) else self.split
        data, split_list = {}, {}
        for split in splits:
            with (root / f"{split}.json").open() as f:
                entries = json.load(f)
            for name, entry in entries.items():
                if name in data:
                    raise ValueError(f"Duplicate room name in splits: {name}")
                if len(entry["images"]) != len(entry["correspondences"]):
                    raise ValueError(f"Unpaired images/correspondences: {name}")
            data.update(entries)
            split_list[split] = list(entries)
        if not data:
            raise ValueError(f"No S3DIS rooms found in {root} for {splits}")
        return data, split_list

    def get_preprocessed_path(self, asset_path, subdir):
        # Retain Area/room/camera, including when different cameras share stems.
        relative = (
            Path(asset_path)
            .resolve()
            .relative_to((Path(self.data_root) / "images").resolve())
        )
        return str(
            Path(self.preprocessed_root)
            / relative.parent.parent
            / subdir
            / relative.with_suffix(".npy").name
        )

    def get_data(self, idx):
        data = super().get_data(idx)
        if self.if_img:
            expected = (self.patch_h * self.patch_w, self.image_feature_dim)
            if tuple(data["feature2d"].shape[1:]) != expected:
                raise ValueError(f"{data['name']}: expected feature shape {expected}")
        return data
