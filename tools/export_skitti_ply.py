#!/usr/bin/env python3
"""Export SemanticKITTI frames as XYZ + integer semantic-label PLY files.

Run from the repository root:
    python tools/export_skitti_ply.py --seed 42
    python tools/export_skitti_ply.py --selection rich --output-dir output/skitti_ply_rich

The rich selection ranks labeled frames by total points in the target classes,
requires vegetation, trunks, bicycles/bicyclists, people, and cars, and keeps
selected frames at least 100 frame IDs apart within each sequence. Riders count
as people; bicyclists also count toward bicycles but count only once in the
ranking total. Counts measure points, not
individual objects. A selection.json file records the chosen frames and counts.

Each scene is one LiDAR frame. Labels are original SemanticKITTI semantic IDs
(low 16 bits of the packed label), not Pointcept's remapped training classes.
In CloudCompare, select the ``label`` scalar field to color points by class.
Only NumPy is required; no Pointcept, PyTorch, or Open3D imports are needed.
"""

import argparse
import json
from pathlib import Path
import random

import numpy as np


SPLITS = {
    "train": (0, 1, 2, 3, 4, 5, 6, 7, 9, 10),
    "val": (8,),
    "all": tuple(range(11)),
}

# Include moving classes and riders; SemanticKITTI has no separate tree-crown ID.
TARGET_CLASSES = {
    "vegetation_and_trunks": (70, 71),
    "bicycles_and_bicyclists": (11, 31, 253),
    "people_including_riders": (30, 31, 32, 253, 254, 255),
    "cars": (10, 252),
}


def select_rich_frames(frames, num_scenes):
    """Maximize target-class point totals and avoid selecting nearby frames."""
    ranked = []
    target_ids = sorted({label for ids in TARGET_CLASSES.values() for label in ids})
    for index, (scan, label) in enumerate(frames):
        labels = np.fromfile(label, dtype="<u4") & 0xFFFF
        histogram = np.bincount(labels, minlength=65536)
        counts = [int(histogram[list(ids)].sum()) for ids in TARGET_CLASSES.values()]
        # Require all groups, including actual trunk points as evidence of trees.
        if min(counts) > 0 and histogram[71] > 0:
            score = int(histogram[target_ids].sum())
            ranked.append((score, scan, label, counts, int(histogram[71])))
        if (index + 1) % 2000 == 0:
            print(f"Scored {index + 1:,}/{len(frames):,} frames", flush=True)
    ranked.sort(key=lambda item: (-item[0], str(item[1])))
    selected = []
    for item in ranked:
        scan = item[1]
        if any(
            scan.parent == other[1].parent
            and abs(int(scan.stem) - int(other[1].stem)) < 100
            for other in selected
        ):
            continue
        selected.append(item)
        if len(selected) == num_scenes:
            break
    if len(selected) < num_scenes:
        raise ValueError(f"Only {len(selected)} separated frames contain all target groups")
    report = []
    for score, scan, label, counts, trunks in selected:
        report.append({
            "scene": f"{scan.parent.parent.name}_{scan.stem}",
            "score": score,
            "ranking": "total_target_points",
            "total_target_points": score,
            "point_counts": dict(zip(TARGET_CLASSES, counts)),
            "trunk_points": trunks,
        })
    return [(item[1], item[2]) for item in selected], report


def find_sequences(data_root):
    for candidate in (
        data_root / "dataset" / "sequences",
        data_root / "sequences",
        data_root,
    ):
        if any(candidate.glob("[0-9][0-9]/velodyne")):
            return candidate
    raise ValueError(f"Cannot find SemanticKITTI sequences under {data_root}")


def export_frame(scan_path, label_path, output_path):
    if scan_path.stat().st_size % 16:
        raise ValueError(f"Invalid scan size (expected float32 XYZI): {scan_path}")
    if label_path.stat().st_size % 4:
        raise ValueError(f"Invalid uint32 label file size: {label_path}")
    scan = np.fromfile(scan_path, dtype="<f4").reshape(-1, 4)
    labels = np.fromfile(label_path, dtype="<u4")
    if len(scan) != len(labels):
        raise ValueError(
            f"Point/label count mismatch for {scan_path}: "
            f"{len(scan)} points, {len(labels)} labels"
        )

    vertices = np.empty(
        len(scan),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("label", "<i4")],
    )
    for index, axis in enumerate(("x", "y", "z")):
        vertices[axis] = scan[:, index]
    vertices["label"] = labels & 0xFFFF
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment label contains original SemanticKITTI semantic IDs\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property int label\n"
        "end_header\n"
    )
    with output_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
    return len(vertices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/semantic_kitti"),
        help="Dataset root, dataset/ directory, or sequences/ directory.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/skitti_ply"),
    )
    parser.add_argument("--num-scenes", type=int, default=3)
    parser.add_argument("--split", choices=SPLITS, default="all")
    parser.add_argument("--seed", type=int, help="Optional reproducible sampling seed.")
    parser.add_argument(
        "--selection", choices=("random", "rich"), default="random",
        help="Use rich to favor trees, bicycles, people, and cars (scans all labels).",
    )
    args = parser.parse_args()
    if args.num_scenes < 1:
        parser.error("--num-scenes must be at least 1")

    try:
        sequences = find_sequences(args.data_root)
        frames = []
        for sequence in SPLITS[args.split]:
            sequence_dir = sequences / f"{sequence:02d}"
            for scan in sorted((sequence_dir / "velodyne").glob("*.bin")):
                label = sequence_dir / "labels" / f"{scan.stem}.label"
                if label.is_file():
                    frames.append((scan, label))
        if len(frames) < args.num_scenes:
            raise ValueError(
                f"Found only {len(frames)} labeled frames for split {args.split!r}; "
                f"requested {args.num_scenes}"
            )
        report = None
        if args.selection == "rich":
            selected, report = select_rich_frames(frames, args.num_scenes)
        else:
            selected = random.Random(args.seed).sample(frames, args.num_scenes)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for scan, label in selected:
            output = args.output_dir / f"{scan.parent.parent.name}_{scan.stem}.ply"
            count = export_frame(scan, label, output)
            print(f"Saved {output} ({count:,} points)")
        if report is not None:
            report_path = args.output_dir / "selection.json"
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Saved class point counts to {report_path}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
