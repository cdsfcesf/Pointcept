#!/usr/bin/env python3
"""
Precompute TTT-KD Concerto 2D DINO features and resized correspondences.

Supports ScanNet and S3DIS (including its nested camera directories).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import transforms as T
from transformers import AutoModel
from tqdm import tqdm


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/concerto_scannet")
    parser.add_argument(
        "--split-root",
        default=None,
        help="Split JSON directory; defaults to DATASET_ROOT/splits.",
    )
    parser.add_argument(
        "--output-root", default="data/concerto_scannet/images_preprocessed"
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--image-weight-name", default="dinov2_vitl14")
    parser.add_argument("--image-weight-path", default="facebook/dinov2-large")
    parser.add_argument("--crop-h", type=int, default=518)
    parser.add_argument("--crop-w", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--feature-dtype", choices=["float16", "float32"], default="float32"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--correspondence-only",
        action="store_true",
        help="Refresh all selected patch correspondences without loading DINO or changing features.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def split_scene_stem(path):
    parts = Path(path).as_posix().split("/")
    image_idx = parts.index("images")
    split = parts[image_idx + 1]
    scene = "/".join(parts[image_idx + 2 : -2])
    stem = Path(parts[-1]).stem
    return split, scene, stem


def output_paths(output_root, image_path):
    split, scene, stem = split_scene_stem(image_path)
    output_root = Path(output_root)
    feature_path = output_root / split / scene / "feature2d" / f"{stem}.npy"
    corr_path = output_root / split / scene / "correspondence" / f"{stem}.npy"
    return feature_path, corr_path


def center_crop_box(img_width, img_height, patch_h, patch_w):
    div_w = img_width // patch_w
    div_h = img_height // patch_h
    div_min = max(min(div_w, div_h), 1)
    crop_img_width = div_min * patch_w
    crop_img_height = div_min * patch_h
    left = int((img_width - crop_img_width) / 2)
    top = int((img_height - crop_img_height) / 2)
    right = int((img_width + crop_img_width) / 2)
    bottom = int((img_height + crop_img_height) / 2)
    return left, top, right, bottom


def resize_correspondence_info(correspondence, size, size0, crop_size, alignment):
    h, w = size
    left, top, right, bottom = crop_size
    crop_h = bottom - top
    crop_w = right - left
    mask_crop = (
        (correspondence[:, 1] >= top)
        & (correspondence[:, 1] < bottom)
        & (correspondence[:, 0] >= left)
        & (correspondence[:, 0] < right)
    )
    correspondence = correspondence[mask_crop]
    if correspondence.shape[0] == 0:
        return -np.ones((1, 3), dtype=np.float32)
    correspondence[:, 1] -= top
    correspondence[:, 0] -= left
    correspondence[:, 1] = (correspondence[:, 1] * h / crop_h / alignment).astype(
        np.float32
    )
    correspondence[:, 0] = (correspondence[:, 0] * w / crop_w / alignment).astype(
        np.float32
    )
    correspondence = correspondence[:, [1, 0, 2]]
    correspondence = np.unique(correspondence, axis=0)
    return correspondence.astype(np.float32)


def collect_tasks(dataset_root, splits, output_root, limit_scenes, split_root=None):
    tasks = {}
    for split in splits:
        split_path = Path(split_root or Path(dataset_root) / "splits") / f"{split}.json"
        with split_path.open("r", encoding="utf-8") as f:
            split_dict = json.load(f)
        scene_count = 0
        seen_scenes = set()
        for entry in split_dict.values():
            if len(entry["images"]) != len(entry["correspondences"]):
                raise ValueError(f"Unpaired images/correspondences in {split_path}")
            room = entry["pointclouds"]
            if room not in seen_scenes:
                if limit_scenes is not None and scene_count >= limit_scenes:
                    continue
                seen_scenes.add(room)
                scene_count += 1
            for image_path, corr_path in zip(entry["images"], entry["correspondences"]):
                split_name, scene, stem = split_scene_stem(image_path)
                key = (split_name, scene, stem)
                feature_path, output_corr_path = output_paths(output_root, image_path)
                tasks[key] = dict(
                    image_path=Path(image_path),
                    corr_path=Path(corr_path),
                    feature_path=feature_path,
                    output_corr_path=output_corr_path,
                )
    return [tasks[key] for key in sorted(tasks)]


@torch.no_grad()
def enc2d_forward(model, image_weight_name, images, patch_h, patch_w):
    if "radio" in image_weight_name:
        _, features = model(images)
        return features.reshape(images.shape[0], patch_h * patch_w, -1)
    if hasattr(model, "vision_model"):
        outputs = model.vision_model(images)
        return outputs.last_hidden_state
    outputs = model(images)
    return outputs.last_hidden_state[:, -patch_h * patch_w :, :]


def flush_feature_batch(
    model,
    image_weight_name,
    batch,
    batch_paths,
    patch_h,
    patch_w,
    feature_dtype,
    device,
):
    if not batch:
        return
    images = torch.stack(batch, dim=0).to(device, non_blocking=True)
    features = enc2d_forward(model, image_weight_name, images, patch_h, patch_w)
    features = features.detach().cpu().numpy().astype(feature_dtype)
    for feature, path in zip(features, batch_paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, feature)
    batch.clear()
    batch_paths.clear()


def main():
    args = parse_args()
    patch_h = args.crop_h // args.patch_size
    patch_w = args.crop_w // args.patch_size
    feature_dtype = np.float16 if args.feature_dtype == "float16" else np.float32
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    normalize = T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD)
    resize = T.Resize(
        (patch_h * args.patch_size, patch_w * args.patch_size),
        interpolation=InterpolationMode.BILINEAR,
    )
    to_tensor = T.ToTensor()

    tasks = collect_tasks(
        args.dataset_root,
        args.splits,
        args.output_root,
        args.limit_scenes,
        args.split_root,
    )
    print(f"Found {len(tasks)} unique image/correspondence pairs.")
    if args.dry_run:
        return

    model = None
    if not args.correspondence_only:
        model = AutoModel.from_pretrained(args.image_weight_path, trust_remote_code=True)
        model = model.to(device).eval()
        model.requires_grad_(False)

    batch, batch_paths = [], []
    for i, task in tqdm(enumerate(tasks, 1)):
        feature_exists = task["feature_path"].is_file()
        corr_exists = task["output_corr_path"].is_file()
        if (
            feature_exists and corr_exists
            and not args.overwrite and not args.correspondence_only
        ):
            continue

        compute_feature = not args.correspondence_only and (
            not feature_exists or args.overwrite
        )

        with Image.open(task["image_path"]) as img:
            img = img.convert("RGB")
            img_width, img_height = img.size
            crop_box = center_crop_box(img_width, img_height, patch_h, patch_w)
            if compute_feature:
                img_tensor = normalize(to_tensor(resize(img.crop(crop_box))))

        if not corr_exists or args.overwrite or args.correspondence_only:
            correspondence = np.load(task["corr_path"]).astype(np.float32)
            if not np.array_equal(correspondence, -np.ones((1, 3))):
                correspondence = resize_correspondence_info(
                    correspondence,
                    (patch_h * args.patch_size, patch_w * args.patch_size),
                    (img_height, img_width),
                    crop_box,
                    args.patch_size,
                )
            task["output_corr_path"].parent.mkdir(parents=True, exist_ok=True)
            np.save(task["output_corr_path"], correspondence.astype(np.float32))

        if compute_feature:
            batch.append(img_tensor)
            batch_paths.append(task["feature_path"])
            if len(batch) >= args.batch_size:
                flush_feature_batch(
                    model,
                    args.image_weight_name,
                    batch,
                    batch_paths,
                    patch_h,
                    patch_w,
                    feature_dtype,
                    device,
                )
        # if i % 100 == 0:
        #     print(f"Processed {i}/{len(tasks)} pairs.")

    flush_feature_batch(
        model,
        args.image_weight_name,
        batch,
        batch_paths,
        patch_h,
        patch_w,
        feature_dtype,
        device,
    )
    print("Done.")


if __name__ == "__main__":
    main()
