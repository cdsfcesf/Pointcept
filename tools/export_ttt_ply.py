#!/usr/bin/env python3
"""Export three TTT label PLYs and original RGB PLYs for both selected scenes.

Usage (NumPy is the only dependency):
    python tools/export_ttt_ply.py
    python tools/export_ttt_ply.py --output-dir output/ttt_ply

Predictions are already restored to the original dataset point order by the
testers. Keep the original coordinates and saved model class IDs (ScanNet20,
0-based, for all three runs), including the S3DIS transfer predictions. No
target-dataset remapping or voxel sampling is applied. In CloudCompare, select
the ``label`` scalar field and use the same color scale/range for all files.
The separate ``*_rgb.ply`` files contain original dataset RGB colors and a
``gt_label`` scalar field: S3DIS IDs 0-12 for office_34, ScanNet20 IDs 0-19
for scene0231_01, with -1 retained for ignored points. S3DIS ground truth
uses a different class mapping from the saved ScanNet20 model predictions.
With --bone-mask, also export *_bone_removed.ply and *_bone_grey.ply. Mask
the lowest difference scores over each full-resolution scene (default 60%),
using sceneTTT's saved bone scores. Equal scores use original point order
as a deterministic tie-break, which may differ from torch.topk's tie order.
"""

import argparse
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SELECTIONS = (
    (
        "test-baseline-pt-v3m2-scannet-s3dis-6e-3-2e-3-batch2-51.32",
        "Area_5-office_34",
        "s3dis",
        "Area_5/office_34",
    ),
    (
        "test-joint-train-TTTKD-v1m1-scannet-s3dis-warmup-300steps-lr0.2-63.84",
        "Area_5-office_34",
        "s3dis",
        "Area_5/office_34",
    ),
    (
        "test-baseline-pt-v3m2-scannet-6e-3-2e-3-batch2-naive-77.00",
        "scene0231_01",
        "scannet",
        "val/scene0231_01",
    ),
)


def export_ply(coord_path, pred_path, output_path):
    """Write full-resolution coordinates and unmodified integer predictions."""
    coord = np.load(coord_path, allow_pickle=False)
    labels = np.load(pred_path, allow_pickle=False)
    if coord.ndim != 2 or coord.shape[1] != 3 or not np.isfinite(coord).all():
        raise ValueError(f"Expected finite (N, 3) coordinates: {coord_path}")
    if labels.ndim != 1 or len(labels) != len(coord):
        raise ValueError(
            f"Point/prediction shape mismatch: {coord.shape} vs {labels.shape} "
            f"for {pred_path}"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected integer class IDs: {pred_path}")
    if len(labels) == 0 or labels.min() < 0 or labels.max() >= 20:
        raise ValueError(f"Expected nonempty ScanNet20 predictions in [0, 19]: {pred_path}")

    vertices = np.empty(
        len(coord),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("label", "<i4")],
    )
    for column, axis in enumerate(("x", "y", "z")):
        vertices[axis] = coord[:, column]
    vertices["label"] = labels
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment label contains saved zero-based ScanNet20 model class IDs\n"
        f"comment experiment {pred_path.parent.parent.name}\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property int label\n"
        "end_header\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
    print(f"Saved {output_path} ({len(vertices):,} points)")


def export_rgb_ply(scene_dir, output_path, gt_filename, num_classes,
                   difference_dir=None, mask_rate=0.6):
    """Write original XYZ, RGB, and dataset ground truth in original point order."""
    coord = np.load(scene_dir / "coord.npy", allow_pickle=False)
    color = np.load(scene_dir / "color.npy", allow_pickle=False)
    gt = np.load(scene_dir / gt_filename, allow_pickle=False).reshape(-1)
    if coord.ndim != 2 or coord.shape[1] != 3 or not np.isfinite(coord).all():
        raise ValueError(f"Expected finite (N, 3) coordinates: {scene_dir}")
    if color.shape != coord.shape or not np.isfinite(color).all():
        raise ValueError(f"Expected finite RGB values matching coordinates: {scene_dir}")
    if color.size == 0 or color.min() < 0 or color.max() > 255:
        raise ValueError(f"Expected nonempty RGB values in [0, 255]: {scene_dir}")
    if len(gt) != len(coord) or not np.issubdtype(gt.dtype, np.integer):
        raise ValueError(f"Expected one integer GT label per point: {scene_dir}")
    if gt.min() < -1 or gt.max() >= num_classes:
        raise ValueError(f"GT labels outside [-1, {num_classes - 1}]: {scene_dir}")
    vertices = np.empty(
        len(coord),
        dtype=[
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("gt_label", "<i4"),
        ],
    )
    for column, axis in enumerate(("x", "y", "z")):
        vertices[axis] = coord[:, column]
    for column, channel in enumerate(("red", "green", "blue")):
        vertices[channel] = np.rint(color[:, column]).astype(np.uint8)
    vertices["gt_label"] = gt
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment original dataset RGB colors\n"
        f"comment gt_label from {gt_filename}; zero-based dataset IDs; -1 ignored\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property int gt_label\n"
        "end_header\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
    print(f"Saved {output_path} ({len(vertices):,} points)")
    if difference_dir is not None:
        # Alternate preprocessing copies must have the same point order.
        if difference_dir != scene_dir:
            other_coord = np.load(difference_dir / "coord.npy", allow_pickle=False)
            other_color = np.load(difference_dir / "color.npy", allow_pickle=False)
            if (other_coord.shape != coord.shape
                    or not np.allclose(other_coord, coord, rtol=0, atol=1e-6)
                    or not np.array_equal(other_color, color)):
                raise ValueError(f"Difference source point order mismatch: {difference_dir}")
        difference = np.load(difference_dir / "difference.npy", allow_pickle=False).reshape(-1)
        if len(difference) != len(coord) or not np.isfinite(difference).all():
            raise ValueError(f"Expected one finite difference score per point: {difference_dir}")
        if not 0 <= mask_rate <= 1:
            raise ValueError("mask_rate must be in [0, 1]")
        # sceneTTT uses float32 multiplication, then truncates to integer.
        count = int(np.float32(len(coord)) * np.float32(mask_rate))
        masked = np.zeros(len(coord), dtype=bool)
        masked[np.argsort(difference, kind="stable")[:count]] = True
        for mode in ("removed", "grey"):
            if mode == "removed":
                result = vertices[~masked]
            else:
                result = vertices.copy()
                for channel in ("red", "green", "blue"):
                    result[channel][masked] = 128
            masked_header = header.replace(
                f"element vertex {len(vertices)}\n",
                f"comment bone mask rate {mask_rate}; lowest difference scores; {mode}\n"
                f"element vertex {len(result)}\n",
            )
            masked_path = output_path.with_name(
                f"{output_path.stem.removesuffix('_rgb')}_bone_{mode}.ply"
            )
            with masked_path.open("wb") as stream:
                stream.write(masked_header.encode("ascii"))
                result.tofile(stream)
            print(f"Saved {masked_path} ({len(result):,} points; {count:,} masked)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, default=REPO_ROOT / "exp/TTTKD")
    parser.add_argument(
        "--s3dis-root", type=Path, default=REPO_ROOT / "data/concerto_s3dis"
    )
    parser.add_argument("--scannet-root", type=Path, default=REPO_ROOT / "data/scannet")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output/ttt_ply")
    parser.add_argument("--bone-mask", action="store_true", help="Also save removed/grey bone-mask versions.")
    parser.add_argument("--mask-rate", type=float, default=0.6,
                        help="Fraction of points with lowest difference scores to mask (default: 0.6).")
    parser.add_argument(
        "--s3dis-difference-root", type=Path, default=REPO_ROOT / "data/s3dis",
        help="S3DIS copy containing difference.npy; point alignment is checked.",
    )
    args = parser.parse_args()
    if not 0 <= args.mask_rate <= 1:
        parser.error("--mask-rate must be in [0, 1]")
    roots = {"s3dis": args.s3dis_root, "scannet": args.scannet_root}
    try:
        for experiment, scene, dataset, scene_dir in SELECTIONS:
            export_ply(
                roots[dataset] / scene_dir / "coord.npy",
                args.exp_root / experiment / "result" / f"{scene}_pred.npy",
                args.output_dir / f"{experiment}__{scene}.ply",
            )
        for root, scene_dir, name, gt_filename, num_classes in (
            (args.s3dis_root, "Area_5/office_34", "Area_5-office_34", "segment.npy", 13),
            (args.scannet_root, "val/scene0231_01", "scene0231_01", "segment20.npy", 20),
        ):
            difference_dir = None
            if args.bone_mask:
                difference_dir = root / scene_dir
                if num_classes == 13 and not (difference_dir / "difference.npy").is_file():
                    difference_dir = args.s3dis_difference_root / scene_dir
            export_rgb_ply(
                root / scene_dir, args.output_dir / f"{name}_rgb.ply",
                gt_filename, num_classes, difference_dir, args.mask_rate,
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
