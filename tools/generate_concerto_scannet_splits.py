#!/usr/bin/env python3
"""
Generate Concerto ScanNet split JSON files.

The output schema matches DefaultImagePointDataset:
{
    "scene0000_00_0": {
        "pointclouds": "data/concerto_scannet/train/scene0000_00",
        "images": [...],
        "correspondences": [...]
    }
}
"""

import argparse
import json
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate data/concerto_scannet/splits/{train,val,test}.json"
    )
    parser.add_argument(
        "--dataset-root",
        default="data/concerto_scannet",
        help="Concerto ScanNet root containing train/val/test and images/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Splits to generate.",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=75,
        help="Minimum numeric frame-id interval between selected images.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=50,
        help="Maximum images per JSON entry.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for shuffling train images and sampling val/test images.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print split statistics without writing JSON files.",
    )
    return parser.parse_args()


def rel_path(path):
    return path.as_posix()


def numeric_stem(path):
    try:
        return int(path.stem)
    except ValueError as exc:
        raise ValueError(f"Expected numeric frame filename, got: {path}") from exc


def list_scene_images(image_scene_dir):
    color_dir = image_scene_dir / "color"
    corr_dir = image_scene_dir / "correspondence"
    if not color_dir.is_dir() or not corr_dir.is_dir():
        return []

    pairs = []
    for image_path in sorted(color_dir.glob("*.png"), key=numeric_stem):
        corr_path = corr_dir / f"{image_path.stem}.npy"
        if corr_path.is_file():
            pairs.append((numeric_stem(image_path), image_path, corr_path))
    return pairs


def sample_by_frame_interval(pairs, sample_interval):
    sampled = []
    last_frame = None
    for frame_id, image_path, corr_path in pairs:
        if last_frame is None or frame_id - last_frame >= sample_interval:
            sampled.append((image_path, corr_path))
            last_frame = frame_id
    return sampled


def chunk(items, size):
    for start in range(0, len(items), size):
        yield start // size, items[start : start + size]


def make_entry(pointcloud_dir, pairs):
    return {
        "pointclouds": rel_path(pointcloud_dir),
        "images": [rel_path(image_path) for image_path, _ in pairs],
        "correspondences": [rel_path(corr_path) for _, corr_path in pairs],
    }


def build_split(dataset_root, split, max_images, sample_interval, rng):
    image_split_dir = dataset_root / "images" / split
    pointcloud_split_dir = dataset_root / split
    if not image_split_dir.is_dir():
        raise FileNotFoundError(f"Missing image split directory: {image_split_dir}")
    if not pointcloud_split_dir.is_dir():
        raise FileNotFoundError(f"Missing pointcloud split directory: {pointcloud_split_dir}")

    split_dict = {}
    scene_dirs = sorted(path for path in image_split_dir.iterdir() if path.is_dir())
    for image_scene_dir in scene_dirs:
        scene_name = image_scene_dir.name
        pointcloud_dir = pointcloud_split_dir / scene_name
        if not pointcloud_dir.is_dir():
            continue

        pairs = sample_by_frame_interval(
            list_scene_images(image_scene_dir), sample_interval
        )
        if not pairs:
            continue

        if split == "train" and False:
            pairs = pairs[:]
            rng.shuffle(pairs)
            for chunk_id, pair_chunk in chunk(pairs, max_images):
                split_dict[f"{scene_name}_{chunk_id}"] = make_entry(
                    pointcloud_dir, pair_chunk
                )
        else:
            if len(pairs) > max_images:
                pairs = rng.sample(pairs, max_images)
                pairs = sorted(pairs, key=lambda pair: numeric_stem(pair[0]))
            split_dict[scene_name] = make_entry(pointcloud_dir, pairs)

    return split_dict


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    split_dir = dataset_root / "splits"
    rng = random.Random(args.seed)

    for split in args.splits:
        split_dict = build_split(
            dataset_root=dataset_root,
            split=split,
            max_images=args.max_images,
            sample_interval=args.sample_interval,
            rng=rng,
        )
        output_path = split_dir / f"{split}.json"
        print(f"{split}: {len(split_dict)} entries -> {output_path}")
        if not args.dry_run:
            split_dir.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(split_dict, f, indent=4)
                f.write("\n")


if __name__ == "__main__":
    main()
