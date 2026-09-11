#!/usr/bin/env python3
"""Generate one episodic TTT entry per Concerto S3DIS room.

All rooms are retained for evaluation, even if no image has valid matches.
Camera directories are combined; existing Concerto splits are not consumed.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np


def build_split(dataset_root, area, max_images=16, seed=2025):
    root = Path(dataset_root).absolute()
    area_dir = root / area
    if not area_dir.is_dir():
        raise FileNotFoundError(area_dir)
    entries = {}
    for room in sorted(p for p in area_dir.iterdir() if p.is_dir()):
        for asset in ("coord", "color", "normal", "segment"):
            if not (room / f"{asset}.npy").is_file():
                raise FileNotFoundError(room / f"{asset}.npy")
        point_count = len(np.load(room / "coord.npy", mmap_mode="r"))
        pairs = []
        for image in sorted(
            (root / "images" / area / room.name).glob("**/color/*.png")
        ):
            corr = image.parent.parent / "correspondence" / f"{image.stem}.npy"
            if not corr.is_file():
                raise FileNotFoundError(corr)
            matches = np.load(corr, mmap_mode="r")
            if matches.ndim != 2 or matches.shape[1] != 3:
                raise ValueError(f"Expected (pixel_x, pixel_y, point_id) rows: {corr}")
            if matches.size == 0 or np.all(matches == -1):
                continue
            if (
                not np.isfinite(matches).all()
                or (matches < 0).any()
                or (matches[:, 2] >= point_count).any()
                or (matches[:, 2] != np.floor(matches[:, 2])).any()
            ):
                raise ValueError(f"Invalid point correspondences: {corr}")
            pairs.append((image, corr))
        # A room-specific seed makes selection independent of other splits.
        if max_images and len(pairs) > max_images:
            pairs = sorted(
                random.Random(f"{seed}/{area}/{room.name}").sample(pairs, max_images)
            )
        entries[f"{area}-{room.name}"] = dict(
            pointclouds=str(room),
            images=[str(image) for image, _ in pairs],
            correspondences=[str(corr) for _, corr in pairs],
        )
    if not entries:
        raise ValueError(f"No rooms in {area_dir}")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="data/concerto_s3dis")
    parser.add_argument("--output-root", default="data/tttkd_s3dis/splits")
    parser.add_argument(
        "--areas",
        nargs="+",
        default=["Area_5"],
        choices=[f"Area_{i}" for i in range(1, 7)],
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=16,
        help="Cap matched views per room; 0 selects all.",
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    for area in args.areas:
        entries = build_split(args.dataset_root, area, args.max_images, args.seed)
        empty = [name for name, entry in entries.items() if not entry["images"]]
        count = sum(len(entry["images"]) for entry in entries.values())
        print(
            f"{area}: {len(entries)} rooms, {count} images, {len(empty)} rooms without matches"
        )
        if empty:
            print("  Source predictions (no KD supervision): " + ", ".join(empty))
        if not args.dry_run:
            output = Path(args.output_root) / f"{area}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(entries, indent=2) + "\n")
            print(f"  Wrote {output}")


if __name__ == "__main__":
    main()
