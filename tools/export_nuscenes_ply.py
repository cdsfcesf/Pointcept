#!/usr/bin/env python3
"""Export nuScenes keyframes as XYZ + integer semantic-label PLY files.

Run from the repository root with NumPy installed:
    python tools/export_nuscenes_ply.py --seed 42
    python tools/export_nuscenes_ply.py --selection rich --output-dir output/nuscenes_ply_rich

Reads Pointcept's info/nuscenes_infos_10sweeps_{train,val}.pkl and raw/ data.
Only the labeled reference scan is exported, without accumulating sweeps.
Coordinates stay in the LiDAR frame; labels retain original lidarseg IDs (0-31).
In CloudCompare, select the label scalar field to color points by class.

Rich selection requires at least 20 points each of vegetation, bicycles,
pedestrians, and cars (adjust with --min-class-points), ranks by the total
number of points in those four classes, and exports one frame per scene.
Vegetation includes trees but nuScenes has no separate tree or trunk class.
Counts refer to points, not object instances. selection.json records sources,
class IDs, and counts. Scene metadata comes from raw/v1.0-trainval/{sample,scene}.json.
"""

import argparse
import json
from pathlib import Path
import pickle
import random

import numpy as np


# Original lidarseg IDs corresponding to NuScenesDataset.get_learning_map.
TARGET_CLASSES = {
    "vegetation": (30,),
    "bicycles": (14,),
    "pedestrians": (2, 3, 4, 6),
    "cars": (17,),
}


def load_frames(data_root, split, sweeps, version):
    raw_root = data_root / "raw"
    with (raw_root / version / "scene.json").open() as stream:
        scene_names = {item["token"]: item["name"] for item in json.load(stream)}
    with (raw_root / version / "sample.json").open() as stream:
        sample_scenes = {
            item["token"]: scene_names[item["scene_token"]]
            for item in json.load(stream)
        }
    frames = []
    seen = set()
    skipped = 0
    for subset in (("train", "val") if split == "all" else (split,)):
        info_path = data_root / "info" / f"nuscenes_infos_{sweeps}sweeps_{subset}.pkl"
        with info_path.open("rb") as stream:
            infos = pickle.load(stream)
        for info in infos:
            if "gt_segment_path" not in info:
                skipped += 1
                continue
            token = info["lidar_token"]
            if token in seen:
                continue
            scan = raw_root / info["lidar_path"]
            label = raw_root / info["gt_segment_path"]
            if not scan.is_file() or not label.is_file():
                skipped += 1
                continue
            if info["token"] not in sample_scenes:
                raise ValueError(f"Sample {info['token']} missing from {version} metadata")
            seen.add(token)
            frames.append({
                "scene": sample_scenes[info["token"]],
                "lidar_token": token,
                "scan": scan,
                "label": label,
            })
    print(f"Found {len(frames):,} labeled keyframes; skipped {skipped:,} missing scans/labels.", flush=True)
    return sorted(frames, key=lambda frame: (frame["scene"], frame["lidar_token"]))


def read_labels(frame):
    labels = np.fromfile(frame["label"], dtype=np.uint8)
    scan_bytes = frame["scan"].stat().st_size
    if scan_bytes % 20 or scan_bytes // 20 != len(labels):
        raise ValueError(f"Invalid scan size or point/label count mismatch: {frame['scan']}")
    if len(labels) == 0 or labels.max() > 31:
        raise ValueError(f"Expected nonempty original lidarseg labels (0-31): {frame['label']}")
    return labels


def point_counts(labels):
    histogram = np.bincount(labels, minlength=32)
    return {name: int(histogram[list(ids)].sum()) for name, ids in TARGET_CLASSES.items()}


def select_rich_frames(frames, count, min_class_points):
    ranked = []
    for index, frame in enumerate(frames):
        counts = point_counts(read_labels(frame))
        if min(counts.values()) >= min_class_points:
            score = sum(counts.values())
            ranked.append((score, frame))
        if (index + 1) % 2000 == 0:
            print(f"Scored {index + 1:,}/{len(frames):,} keyframes", flush=True)
    ranked.sort(key=lambda item: (-item[0], item[1]["lidar_token"]))
    selected = []
    scenes = set()
    for score, frame in ranked:
        if frame["scene"] in scenes:
            continue
        selected.append(dict(frame, score=score))
        scenes.add(frame["scene"])
        if len(selected) == count:
            return selected
    raise ValueError(
        f"Only {len(selected)} distinct scenes have at least {min_class_points} "
        f"points per target class; requested {count}"
    )


def export_frame(frame, output_path):
    labels = read_labels(frame)
    scan = np.fromfile(frame["scan"], dtype="<f4").reshape(-1, 5)
    vertices = np.empty(len(scan), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("label", "<i4"),
    ])
    for index, axis in enumerate(("x", "y", "z")):
        vertices[axis] = scan[:, index]
    vertices["label"] = labels
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment label contains original nuScenes lidarseg IDs (0-31)\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property int label\nend_header\n"
    )
    with output_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
    counts = point_counts(labels)
    return {
        "scene": frame["scene"],
        "lidar_token": frame["lidar_token"],
        "ply": output_path.name,
        "scan_path": str(frame["scan"]),
        "label_path": str(frame["label"]),
        "num_points": len(vertices),
        "point_counts": counts,
        "total_target_points": sum(counts.values()),
        **({"score": frame["score"]} if "score" in frame else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/nuscenes_ply"))
    parser.add_argument("--num-scenes", type=int, default=3, help="Number of keyframes to export.")
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--sweeps", type=int, default=10, help="Selects the info filename; exports reference scans only.")
    parser.add_argument("--version", default="v1.0-trainval", help="Raw metadata directory name.")
    parser.add_argument("--seed", type=int, help="Optional reproducible random selection seed.")
    parser.add_argument("--selection", choices=("random", "rich"), default="random")
    parser.add_argument("--min-class-points", type=int, default=20, help="Minimum points in each target class for rich selection.")
    args = parser.parse_args()
    if args.num_scenes < 1 or args.sweeps < 1 or args.min_class_points < 1:
        parser.error("--num-scenes, --sweeps, and --min-class-points must be positive")
    try:
        frames = load_frames(args.data_root, args.split, args.sweeps, args.version)
        if len(frames) < args.num_scenes:
            raise ValueError(f"Found only {len(frames)} labeled keyframes; requested {args.num_scenes}")
        if args.selection == "rich":
            selected = select_rich_frames(frames, args.num_scenes, args.min_class_points)
        else:
            selected = random.Random(args.seed).sample(frames, args.num_scenes)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = []
        for frame in selected:
            output = args.output_dir / f"{frame['scene']}_{frame['lidar_token']}.ply"
            record = export_frame(frame, output)
            report.append(record)
            print(f"Saved {output} ({record['num_points']:,} points)", flush=True)
        report_path = args.output_dir / "selection.json"
        report_path.write_text(json.dumps({
            "selection": args.selection,
            "ranking": "total_target_points" if args.selection == "rich" else None,
            "min_class_points": args.min_class_points if args.selection == "rich" else None,
            "target_class_ids": TARGET_CLASSES,
            "frames": report,
        }, indent=2) + "\n")
        print(f"Saved source paths and class point counts to {report_path}")
    except (OSError, ValueError, KeyError, pickle.UnpicklingError, EOFError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
