#!/usr/bin/env python3
"""Evaluate GT/prediction PLY vertex 'label' scalar fields.

Requires numpy and plyfile; accepts ASCII and binary PLY. Example:
    python tools/evaluate_ply_labels.py cloud_gt.ply prediction.ply --json metrics.json
    python tools/evaluate_ply_labels.py cloud_gt.ply prediction.ply --tolerance 0.02

Defaults to BIMNet's 14 class IDs (0..13), ignoring GT -1. Override with
--num-classes and --ignore-label. By default, point counts must match and
correspondence is assumed by row order. --tolerance [DISTANCE] enables nearest
prediction XYZ matching for every GT point (requires scipy); DISTANCE defaults
to 0.02 when the flag is present. Distances are Euclidean in the PLY coordinate
units. Matches beyond tolerance warn but still contribute their nearest label.
Point counts may differ, and prediction points may be reused. This does not
estimate a registration transform: coordinates must already share a frame.
Prediction IDs outside the
class range are errors on evaluated rows. IoU = TP/(GT+prediction-TP), class
accuracy (recall) = TP/GT. Undefined values print as N/A and are excluded from
their respective means (or counted as zero with --absent-class zero).
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from plyfile import PlyData


BIMNET_NAMES = [
    "wall", "slab", "beam", "column", "door", "window", "stair", "railing",
    "lighting", "furniture", "sanitary", "equipment", "objects", "others",
]

CBIMS_NAMES = [
    'nan', 'floor', 'roof', 'beam', 'door', 'wall', 'wallopening',
    'window', 'curtainwall', 'column', 'stair', 'railing', 'furniture',
    'lightingfixture', 'pipe', 'equipment', 'site', 'other',
]


def read_labels(path):
    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        raise ValueError(f"{path}: missing vertex")
    if "label" in ply["vertex"].data.dtype.names:
        labels = ply["vertex"]["label"]
    elif "scalar_Label" in ply["vertex"].data.dtype.names:
        labels = ply["vertex"]["scalar_Label"]
    elif "scalar_Scalar_field" in ply["vertex"].data.dtype.names:
        labels = ply["vertex"]["scalar_Scalar_field"]
    else:
        raise ValueError(f"{path}: missing vertex scalar field 'label' or 'scalar_Scalar_field'")
    if labels.ndim != 1 or labels.dtype.kind not in "iuf":
        raise ValueError(f"{path}: label must be a numeric scalar field")
    return labels


def read_coordinates(path):
    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        raise ValueError(f"{path}: missing vertex element")
    vertices = ply["vertex"].data
    for key in ("x", "y", "z"):
        if key not in vertices.dtype.names or vertices[key].dtype.kind not in "iuf":
            raise ValueError(f"{path}: missing or nonnumeric vertex scalar field '{key}'")
    coord = np.column_stack([vertices[key] for key in ("x", "y", "z")]).astype(np.float64)
    if not np.isfinite(coord).all():
        raise ValueError(f"{path}: XYZ coordinates must be finite")
    return coord


def match_nearest_labels(gt_coord, pred_coord, pred_labels, tolerance, chunk_size=1_000_000):
    from scipy.spatial import cKDTree

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if not len(pred_coord):
        raise ValueError("Cannot match against an empty prediction cloud")
    if len(pred_coord) != len(pred_labels):
        raise ValueError("Prediction coordinates and labels must have equal lengths")
    tree = cKDTree(pred_coord)
    matched = np.empty(len(gt_coord), dtype=pred_labels.dtype)
    beyond, max_distance = 0, 0.0
    for start in range(0, len(gt_coord), chunk_size):
        stop = min(start + chunk_size, len(gt_coord))
        distances, indices = tree.query(gt_coord[start:stop], k=1)
        matched[start:stop] = pred_labels[indices]
        beyond += int(np.count_nonzero(distances > tolerance))
        max_distance = max(max_distance, float(distances.max()))
    if beyond:
        warnings.warn(
            f"{beyond:,} / {len(gt_coord):,} GT points have nearest prediction "
            f"distance > tolerance ({tolerance:g}); maximum distance: {max_distance:g}. "
            "Their nearest prediction labels are still included in evaluation.",
            UserWarning,
        )
    return matched, {
        "mode": "nearest_prediction", "tolerance": tolerance,
        "gt_points": len(gt_coord), "prediction_points": len(pred_coord),
        "points_beyond_tolerance": beyond, "max_distance": max_distance,
    }


def confusion_matrix(gt, pred, num_classes, ignore_labels, chunk_size=1_000_000):
    if len(gt) != len(pred):
        raise ValueError(f"Point counts differ: GT={len(gt)}, prediction={len(pred)}")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for start in range(0, len(gt), chunk_size):
        target = gt[start : start + chunk_size]
        prediction = pred[start : start + chunk_size]
        valid = ~np.isin(target, ignore_labels)
        target, prediction = target[valid], prediction[valid]
        for name, values in (("GT", target), ("prediction", prediction)):
            if (not np.isfinite(values).all() or np.any(values != np.floor(values))
                    or np.any(values < 0) or np.any(values >= num_classes)):
                raise ValueError(f"{name} labels must be integers in [0, {num_classes - 1}] on nonignored GT rows")
        indices = target.astype(np.int64) * num_classes + prediction.astype(np.int64)
        matrix += np.bincount(indices, minlength=num_classes**2).reshape(matrix.shape)
    if not matrix.sum():
        raise ValueError("No points remain for evaluation")
    return matrix


def compute_metrics(matrix, absent_class="exclude"):
    tp = matrix.diagonal()
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    union = support + predicted - tp
    fill = 0.0 if absent_class == "zero" else np.nan
    iou = np.divide(tp, union, out=np.full(len(tp), fill), where=union > 0)
    acc = np.divide(tp, support, out=np.full(len(tp), fill), where=support > 0)
    return iou, acc, float(np.nanmean(iou)), float(np.nanmean(acc))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gt_ply", type=Path)
    parser.add_argument("prediction_ply", type=Path)
    parser.add_argument("--num-classes", type=int, default=14)
    parser.add_argument("--ignore-label", type=int, nargs="+", default=[-1])
    parser.add_argument("--absent-class", choices=("exclude", "zero"), default="exclude")
    parser.add_argument("--tolerance", type=float, nargs="?", const=0.02, default=None,
                        help="Match each GT XYZ to nearest prediction XYZ; warn above this distance (default when enabled: 0.02)")
    parser.add_argument("--json", type=Path, help="Save metrics in [0,1] and confusion matrix (GT rows, prediction columns)")
    args = parser.parse_args()
    if args.num_classes < 1:
        parser.error("--num-classes must be positive")
    if args.tolerance is not None and (not np.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error("--tolerance must be finite and nonnegative")
    gt, pred = read_labels(args.gt_ply), read_labels(args.prediction_ply)
    matching = {"mode": "row_order"}
    if args.tolerance is not None:
        pred, matching = match_nearest_labels(
            read_coordinates(args.gt_ply), read_coordinates(args.prediction_ply),
            pred, args.tolerance,
        )
        print(f"Nearest prediction matching: tolerance={args.tolerance:g}; "
              f"GT points beyond tolerance={matching['points_beyond_tolerance']:,}")
    matrix = confusion_matrix(gt, pred, args.num_classes, args.ignore_label)
    iou, acc, miou, macc = compute_metrics(matrix, args.absent_class)
    if args.num_classes == 14:
        names = BIMNET_NAMES
    elif args.num_classes == 18:
        names = CBIMS_NAMES
    else:
        names = [str(i) for i in range(args.num_classes)]
    def percent(value):
        return "N/A" if np.isnan(value) else f"{100 * value:.4f}"
    rows = []
    print(f"{'ID':>3} {'Class':<14} {'GT points':>12} {'Pred points':>12} {'IoU (%)':>12} {'Acc (%)':>12}")
    for k, name in enumerate(names):
        support, predicted = int(matrix[k].sum()), int(matrix[:, k].sum())
        print(f"{k:>3} {name:<14} {support:>12,} {predicted:>12,} {percent(iou[k]):>12} {percent(acc[k]):>12}")
        rows.append({"id": k, "name": name, "gt_points": support, "pred_points": predicted,
                     "iou": None if np.isnan(iou[k]) else float(iou[k]),
                     "acc": None if np.isnan(acc[k]) else float(acc[k])})
    evaluated = int(matrix.sum())
    overall_acc = float(matrix.trace() / evaluated)
    print(f"Evaluated: {evaluated:,}; ignored: {len(gt) - evaluated:,}; absent-class policy: {args.absent_class}")
    print(f"mIoU: {100 * miou:.4f}%  mAcc: {100 * macc:.4f}%  Overall accuracy: {100 * overall_acc:.4f}%")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "gt_ply": str(args.gt_ply), "prediction_ply": str(args.prediction_ply),
            "evaluated_points": evaluated, "ignored_points": len(gt) - evaluated,
            "ignore_labels": args.ignore_label, "absent_class_policy": args.absent_class,
            "per_class": rows, "miou": miou, "macc": macc, "overall_accuracy": overall_acc,
            "confusion_matrix": matrix.tolist(),
            "matching": matching,
        }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
