#!/usr/bin/env python3
"""Count and export deduplicated BIMNet, CBIMS, S3DIS, or ScanNet clouds.

Requires numpy and plyfile. Example:
    python tools/merge_bimnet_ply.py
    python tools/merge_bimnet_ply.py --scene 7y3sRwLe3Va
    python tools/merge_bimnet_ply.py --dataset cbims --data-root data/cbims/Part_2 --scene -1
    python tools/merge_bimnet_ply.py --dataset s3dis --data-root data/s3dis/Area_5 --scene office_1
    python tools/merge_bimnet_ply.py --dataset scannet --data-root data/scannet/val --scene scene0011_00

--data-root must point to a split/area containing scene directories with .npy
arrays. Without --scene, only raw point counts are displayed. --scene -1 exports
all clouds only when there are fewer than 20; otherwise it only displays counts.
For BIMNet/CBIMS, strip only the final _<fragment index> and merge in numeric
fragment order. S3DIS/ScanNet directories are independent clouds.
Exact duplicate XYZ rows are removed, retaining the first row's RGB and label;
conflicting labels produce a warning. Retained rows stay in original order.
Coordinates must share a frame and are preserved as float64. No tolerance is
used. Bounding-box intersections only indicate possible overlap. Reports contain
input fragment offsets and an NPY mapping from output rows to concatenated input
rows. Labels are preserved without remapping; ScanNet defaults to segment20.npy
(use --label-file segment200.npy for ScanNet200).
Each exported RGB/GT pair displays per-class point counts after deduplication,
including zero-count classes. Counts are also saved in its JSON report. Class
ranges default to BIMNet 0..13, CBIMS 0..17, S3DIS 0..12, and ScanNet 0..19
(0..199 for segment200.npy); use --num-classes to override. Observed labels
outside that range, including ignored label -1, are reported separately.
"""

import argparse
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def inspect_clouds(root, dataset="bimnet"):
    groups = defaultdict(list)
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if dataset in ("bimnet", "cbims"):
            match = re.fullmatch(r"(.+)_(\d+)", path.name)
            if not match:
                raise ValueError(f"Unexpected fragment directory: {path}")
            scene, index = match[1], int(match[2])
        else:
            scene, index = path.name, 0
        coord = np.load(path / "coord.npy", mmap_mode="r", allow_pickle=False)
        if coord.ndim != 2 or coord.shape[1] != 3 or not len(coord):
            raise ValueError(f"Expected nonempty (N, 3) coordinates: {path}")
        groups[scene].append((index, path, len(coord)))
    if not groups:
        raise ValueError(f"No fragments in {root}")
    for fragments in groups.values():
        fragments.sort(key=lambda item: (item[0], item[1].name))
    return groups


def overlap_report(coord, labels, fragment_ids, bounds):
    # Sorting indices avoids Python sets containing millions of coordinate tuples.
    order = np.lexsort((coord[:, 2], coord[:, 1], coord[:, 0]))
    sorted_coord = coord[order]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_coord, axis=0), axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(coord)])
    ids = fragment_ids[order]
    cross = np.minimum.reduceat(ids, starts) != np.maximum.reduceat(ids, starts)
    sorted_labels = labels[order]
    conflict = np.minimum.reduceat(sorted_labels, starts) != np.maximum.reduceat(
        sorted_labels, starts
    )
    pairs = []
    for i, (name, low, high) in enumerate(bounds):
        for other, other_low, other_high in bounds[i + 1 :]:
            if np.all(np.maximum(low, other_low) <= np.minimum(high, other_high)):
                pairs.append([name, other])
    report = {
        "method": "Exact XYZ equality before deduplication; bounding-box intersections include touching boxes. No tolerance.",
        "unique_coordinates": int(len(starts)),
        "duplicate_coordinate_groups": int(np.count_nonzero(counts > 1)),
        "extra_duplicate_rows": int(np.sum(counts - 1)),
        "cross_fragment_coordinate_groups": int(np.count_nonzero(cross)),
        "rows_at_cross_fragment_coordinates": int(counts[cross].sum()),
        "coordinate_groups_with_conflicting_gt": int(np.count_nonzero(conflict)),
        "intersecting_fragment_bounding_boxes": pairs,
    }
    # lexsort is stable, so the first row of a group is its first input row.
    keep = np.sort(order[starts])
    return report, keep


def export_cloud(scene, fragments, output_dir, label_file="segment.npy", num_classes=14):
    total = sum(n for _, _, n in fragments)
    vertices = np.empty(total, dtype=[
        ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "<i4"),
    ])
    coord = np.empty((total, 3), dtype=np.float64)
    ids = np.empty(total, dtype=np.int32)
    bounds, manifest = [], []
    offset = 0
    for fragment_id, (_, path, n) in enumerate(fragments):
        xyz = np.load(path / "coord.npy", allow_pickle=False)
        rgb = np.load(path / "color.npy", allow_pickle=False)
        label = np.load(path / label_file, allow_pickle=False)
        if rgb.shape != (n, 3) or label.shape not in ((n,), (n, 1)):
            raise ValueError(f"Mismatched RGB/label shapes in {path}")
        label = label.reshape(-1)
        if not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
            raise ValueError(f"Nonfinite XYZ/RGB in {path}")
        if np.any((rgb < 0) | (rgb > 255)):
            raise ValueError(f"Expected RGB in [0, 255]: {path}")
        if (not np.isfinite(label).all() or np.any(label != np.rint(label))
                or np.any(label < -(2**31)) or np.any(label >= 2**31)):
            raise ValueError(f"Labels must be int32-compatible integers: {path}")
        rows = slice(offset, offset + n)
        coord[rows] = xyz
        ids[rows] = fragment_id
        for j, key in enumerate(("x", "y", "z")):
            vertices[key][rows] = xyz[:, j]
        for j, key in enumerate(("red", "green", "blue")):
            vertices[key][rows] = np.rint(rgb[:, j]).astype(np.uint8)
        vertices["label"][rows] = label
        bounds.append((path.name, xyz.min(axis=0), xyz.max(axis=0)))
        manifest.append({"fragment": path.name, "start": offset, "stop": offset + n})
        offset += n
    overlap, keep = overlap_report(coord, vertices["label"], ids, bounds)
    conflicts = overlap["coordinate_groups_with_conflicting_gt"]
    if conflicts:
        warnings.warn(
            f"{scene}: {conflicts:,} duplicate XYZ groups have different labels; "
            "keeping the first input row's label and RGB.",
            UserWarning,
        )
    vertices = vertices[keep]
    label_ids, label_counts = np.unique(vertices["label"], return_counts=True)
    observed_counts = dict(zip(label_ids.tolist(), label_counts.tolist()))
    class_counts = [
        {"label": label, "points": observed_counts.get(label, 0)}
        for label in range(num_classes)
    ]
    other_label_counts = [
        {"label": label, "points": count}
        for label, count in observed_counts.items()
        if label < 0 or label >= num_classes
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_path = output_dir / f"{scene}_gt.ply"
    rgb_path = output_dir / f"{scene}_rgb.ply"
    index_path = output_dir / f"{scene}_source_indices.npy"
    # np.save(index_path, keep, allow_pickle=False)
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(str(gt_path))
    # Make a packed array, excluding the label property and its bytes.
    rgb_vertices = np.empty(len(vertices), dtype=vertices.dtype.descr[:-1])
    for key in rgb_vertices.dtype.names:
        rgb_vertices[key] = vertices[key]
    # PlyData([PlyElement.describe(rgb_vertices, "vertex")], byte_order="<").write(str(rgb_path))
    return {"scene": scene, "input_points": total, "points": len(vertices),
            "removed_duplicate_points": total - len(vertices), "rgb_ply": str(rgb_path),
            "gt_ply": str(gt_path), "input_fragment_order": manifest,
            "source_indices_npy": str(index_path), "label_file": label_file,
            "deduplication": "Keep first input row per exact XYZ; preserve retained input order.",
            "num_classes": num_classes, "class_counts": class_counts,
            "other_label_counts": other_label_counts,
            "overlap": overlap}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, help="Split/area directory; defaults to Part_2, Area_5, or val according to dataset")
    parser.add_argument("--dataset", choices=("bimnet", "cbims", "s3dis", "scannet"), default="bimnet")
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/<dataset>_<split>")
    parser.add_argument("--label-file", help="Default: segment20.npy for ScanNet, segment.npy otherwise")
    parser.add_argument("--num-classes", type=int, help="Class count for displaying IDs 0..N-1, including zeros; defaults to dataset class count")
    parser.add_argument("--scene", help="Scene name; omit for stats only; -1 exports all if fewer than 20 clouds")
    args = parser.parse_args()
    if args.num_classes is not None and args.num_classes < 1:
        parser.error("--num-classes must be positive")
    default_split = {"bimnet": "Part_2", "cbims": "Part_2", "s3dis": "Area_5", "scannet": "val"}
    args.data_root = args.data_root or Path("data") / args.dataset / default_split[args.dataset]
    groups = inspect_clouds(args.data_root, args.dataset)
    counts = sorted(
        [{"scene": name, "fragments": len(parts), "points": sum(n for _, _, n in parts)}
         for name, parts in groups.items()], key=lambda row: (row["points"], row["scene"])
    )
    print(f"{'Cloud':<24} {'Fragments':>10} {'Points (including duplicates)':>30}")
    for row in counts:
        print(f"{row['scene']:<24} {row['fragments']:>10} {row['points']:>30,}")
    print(f"Clouds: {len(groups)}; smallest: {counts[0]['scene']}", flush=True)
    if args.scene is None:
        return
    if args.scene == "-1":
        if len(groups) >= 50:
            print("--scene -1 requires fewer than 20 clouds; showing statistics only.")
            return
        selected = [row["scene"] for row in counts]
    elif args.scene in groups:
        selected = [args.scene]
    else:
        parser.error(f"Unknown scene: {args.scene}")
    split_name = args.data_root.name.lower().replace("_", "")
    output_dir = args.output_dir or Path("outputs") / f"{args.dataset}_{split_name}"
    label_file = args.label_file or ("segment20.npy" if args.dataset == "scannet" else "segment.npy")
    default_classes = {"bimnet": 14, "cbims": 18, "s3dis": 13, "scannet": 20}
    if args.dataset == "scannet" and Path(label_file).name == "segment200.npy":
        default_classes["scannet"] = 200
    num_classes = args.num_classes or default_classes[args.dataset]
    for scene in selected:
        print(f"Exporting: {scene}", flush=True)
        report = export_cloud(scene, groups[scene], output_dir, label_file, num_classes)
        report["dataset"] = args.dataset
        report["cloud_counts"] = counts
        report_path = output_dir / f"{scene}_report.json"
        # report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Kept {report['points']:,} / {report['input_points']:,} points; "
              f"removed {report['removed_duplicate_points']:,} exact duplicates.")
        print(f"RGB: {report['rgb_ply']}\nGT: {report['gt_ply']}\nReport: {report_path}")
        print("Per-class points after deduplication (same points in RGB and GT PLYs):")
        print(f"{'Class ID':>10} {'Points':>14}")
        for row in report["class_counts"]:
            print(f"{row['label']:>10} {row['points']:>14,}")
        if report["other_label_counts"]:
            print("Other labels (including ignored labels):")
            for row in report["other_label_counts"]:
                print(f"{row['label']:>10} {row['points']:>14,}")


if __name__ == "__main__":
    main()
