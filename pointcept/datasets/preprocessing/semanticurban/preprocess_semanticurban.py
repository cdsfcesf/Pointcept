#!/usr/bin/env python3
"""Convert the released SemanticUrban npy_05 package to DefaultDataset scenes.

python pointcept/datasets/preprocessing/semanticurban/preprocess_semanticurban.py

Requires only NumPy. Normals are zero placeholders. Coordinates stay in metres,
RGB stays in [0, 255], raw labels 1..23 become 0..22, and raw 0 becomes -1.
The release is already voxelized at 0.05 m; point order and count are preserved.
Taxonomy: https://github.com/YuanFangFF/SemanticUrban#semantic-classes
"""

import argparse
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = (
    "distortion", "road", "other man-made terrain", "building", "wall",
    "fence", "pole", "stairs", "traffic sign", "shrub", "tree", "grass",
    "soil", "person", "car", "truck", "other vehicle", "bridge",
    "motorcycle", "bicycle", "clutter and rubbish", "flowerbed", "reflections",
)
# Same positive families as the SemanticKITTI rejection experiment.
REJECTION_RAW_IDS = (10, 11, 12, 14, 15, 16, 17, 19, 20)
SOURCE_ASSETS = ("coord", "color", "strength", "segment")
OUTPUT_ASSETS = (*SOURCE_ASSETS, "normal")


def read_splits(raw_root):
    """Validate all official lists, even when processing only a subset."""
    splits, seen = {}, set()
    for split in ("train", "val", "test"):
        names = (raw_root / f"Univ_{split}.txt").read_text().split()
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty or duplicate entries in {split} split")
        if seen.intersection(names):
            raise ValueError(f"Overlapping scene IDs in {split} split")
        for name in names:
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Invalid scene ID: {name!r}")
            for asset in SOURCE_ASSETS:
                path = raw_root / "npy_05" / f"{name}_{asset}.npy"
                if not path.is_file():
                    raise FileNotFoundError(path)
        splits[split] = names
        seen.update(names)
    return splits


def load_scene(raw_root, name):
    arrays = {
        key: np.load(raw_root / "npy_05" / f"{name}_{key}.npy", mmap_mode="r")
        for key in SOURCE_ASSETS
    }
    coord = arrays["coord"]
    if coord.ndim != 2 or coord.shape[1] != 3 or len(coord) == 0:
        raise ValueError(f"{name}: expected nonempty coord [N, 3]")
    n = len(coord)
    for key in ("coord", "color"):
        if arrays[key].shape != (n, 3):
            raise ValueError(f"{name}: invalid {key} shape {arrays[key].shape}")
    for key in ("strength", "segment"):
        if arrays[key].shape not in ((n,), (n, 1)):
            raise ValueError(f"{name}: invalid {key} shape {arrays[key].shape}")
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"{name}: nonfinite {key}; refusing to lose point alignment")
    if arrays["color"].min() < 0 or arrays["color"].max() > 255:
        raise ValueError(f"{name}: RGB must be in [0, 255]")
    labels = arrays["segment"].reshape(-1)
    if np.any(labels != np.floor(labels)) or labels.min() < 0 or labels.max() > 23:
        raise ValueError(f"{name}: labels must be integer-valued raw IDs 0..23")
    return {
        "coord": coord.astype(np.float32),
        "color": arrays["color"].astype(np.float32),
        "strength": arrays["strength"].astype(np.float32).reshape(-1, 1),
        "segment": labels.astype(np.int32) - 1,
    }


def convert_scene(raw_root, output_root, split, name, options, overwrite=False):
    output = output_root / split / name
    metadata_path = output / "metadata.json"
    sources = {
        key: {
            "path": str((raw_root / "npy_05" / f"{name}_{key}.npy").resolve()),
            "size": (raw_root / "npy_05" / f"{name}_{key}.npy").stat().st_size,
            "mtime_ns": (raw_root / "npy_05" / f"{name}_{key}.npy").stat().st_mtime_ns,
        }
        for key in SOURCE_ASSETS
    }
    signature = dict(version=1, sources=sources, **options)
    if output.exists() and not overwrite:
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("signature") == signature and all(
                (output / f"{key}.npy").is_file() for key in OUTPUT_ASSETS
            ):
                return metadata, "cached"
        raise FileExistsError(f"Incomplete or changed output: {output}; use --overwrite")

    arrays = load_scene(raw_root, name)
    arrays["normal"] = np.zeros_like(arrays["coord"])
    counts = np.bincount(arrays["segment"] + 1, minlength=24)
    metadata = dict(
        scene=name,
        split=split,
        points=len(arrays["coord"]),
        bounds=[arrays["coord"].min(0).tolist(), arrays["coord"].max(0).tolist()],
        raw_label_counts=counts.tolist(),
        rejection_positive_points=int(counts[list(REJECTION_RAW_IDS)].sum()),
        signature=signature,
    )
    output.mkdir(parents=True, exist_ok=True)
    # The completion marker is written last, so interrupted runs cannot be skipped.
    metadata_path.unlink(missing_ok=True)
    for key, value in arrays.items():
        np.save(output / f"{key}.npy", value)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata, "converted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/semanticurban/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("data/semanticurban"))
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=["train", "val", "test"])
    parser.add_argument("--scenes", nargs="+", help="Optional exact scene IDs for a smoke run")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    raw_root, output_root = args.raw_root.resolve(), args.output_root.resolve()
    if output_root == raw_root or raw_root in output_root.parents:
        parser.error("Output must be outside the raw input directory")
    splits = read_splits(raw_root)
    selected = set(args.scenes) if args.scenes else None
    available = {name for split in args.splits for name in splits[split]}
    if selected and selected - available:
        parser.error(f"Scenes absent from selected splits: {sorted(selected - available)}")
    options = dict(normals="zeros")
    records = []
    for split in dict.fromkeys(args.splits):
        for name in splits[split]:
            if selected is not None and name not in selected:
                continue
            metadata, status = convert_scene(
                raw_root, output_root, split, name, options, args.overwrite
            )
            records.append(metadata)
            print(f"[{len(records)}/{len(selected or available)}] {status} {split}/{name}: "
                  f"{metadata['points']:,} points, "
                  f"{metadata['rejection_positive_points']:,} rejection positives", flush=True)
    report = dict(
        source=str(raw_root),
        taxonomy_source="https://github.com/YuanFangFF/SemanticUrban#semantic-classes",
        class_names=CLASS_NAMES,
        label_mapping="raw 0 -> -1; raw 1..23 -> 0..22",
        normals=options,
        rejection_raw_ids=REJECTION_RAW_IDS,
        splits={split: [r["scene"] for r in records if r["split"] == split]
                for split in dict.fromkeys(args.splits)},
        total_points=sum(r["points"] for r in records),
        raw_label_counts=np.sum([r["raw_label_counts"] for r in records], axis=0).tolist(),
        scenes=records,
    )
    # Partial runs should not replace the full-dataset report.
    report_name = (
        "preprocess_summary.json"
        if not selected and len(set(args.splits)) == 3
        else "preprocess_subset_summary.json"
    )
    report_path = output_root / report_name
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
