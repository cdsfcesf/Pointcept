#!/usr/bin/env python3
"""Export reproducible RGB/semantic/rejection previews from converted scenes.

Writes PNG, self-contained interactive HTML, and binary PLY with RGB, semantic
label and rejection label. The original labels remain available in every view.
Requires NumPy, Matplotlib and Plotly; no GPU or display server is needed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/semanticurban-matplotlib")

import numpy as np

# Import the standalone preprocessing module without Pointcept's training dependencies.
sys.path.insert(0, str(
    Path(__file__).resolve().parents[1]
    / "pointcept/datasets/preprocessing/semanticurban"
))
from preprocess_semanticurban import CLASS_NAMES, REJECTION_RAW_IDS


# Indexed by raw ID (0 = ignored). Fixed across every scene and export.
PALETTE = np.array([
    [95, 95, 95], [230, 80, 200], [150, 120, 90], [200, 170, 110],
    [215, 210, 195], [165, 155, 145], [255, 170, 60], [255, 225, 100],
    [180, 130, 100], [235, 60, 60], [80, 180, 70], [25, 115, 45],
    [160, 205, 70], [120, 80, 45], [255, 40, 90], [40, 135, 245],
    [30, 65, 200], [120, 60, 225], [95, 190, 180], [0, 220, 235],
    [240, 110, 230], [130, 100, 150], [235, 130, 165], [150, 200, 250],
], dtype=np.uint8)


def write_ply(path, coord, color, segment, rejection):
    dtype = [(axis, "<f4") for axis in "xyz"]
    dtype += [(channel, "u1") for channel in ("red", "green", "blue")]
    dtype += [("label", "<i4"), ("rejection", "<i4")]
    vertices = np.empty(len(coord), dtype=dtype)
    for i, axis in enumerate("xyz"):
        vertices[axis] = coord[:, i]
    for i, channel in enumerate(("red", "green", "blue")):
        vertices[channel] = color[:, i]
    vertices["label"], vertices["rejection"] = segment, rejection
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment label: SemanticUrban 0..22, -1 ignored; rejection: 17 or -1\n"
        f"element vertex {len(coord)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property int label\nproperty int rejection\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def render_png(path, name, coord, colors, segment, total_points, positives):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Fixed oblique orthographic camera, drawn far to near for surface visibility.
    right = np.array([1, -1, 0]) / np.sqrt(2)
    up = np.array([0.5, 0.5, np.sqrt(0.5)])
    toward_camera = np.cross(right, up)
    centered = coord - (coord.min(0) + coord.max(0)) / 2
    xy = np.column_stack((centered @ right, centered @ up))
    order = np.argsort(centered @ toward_camera)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    titles = ("RGB", "Semantic classes", "Rejection positives (other = 17)")
    for ax, color, title in zip(axes, colors, titles):
        ax.scatter(xy[order, 0], xy[order, 1], c=color[order] / 255,
                   s=0.45, linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    handles = [Patch(color=PALETTE[label + 1] / 255,
                     label="ignored" if label == -1 else CLASS_NAMES[label])
               for label in np.unique(segment)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle(f"{name} | {total_points:,} points | {positives:,} rejection positives\n"
                 f"Preview: {len(coord):,} sampled points; coral = positive, gray = ignored",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.16, 1, 0.92))
    fig.savefig(path, dpi=160, facecolor="#10151b")
    plt.close(fig)


def render_html(path, name, coord, colors, segment):
    import plotly.graph_objects as go

    # Use a dropdown so all three modes share exactly the same camera.
    labels = np.array(["ignored", *CLASS_NAMES])[segment + 1]
    color_strings = [[f"rgb({r},{g},{b})" for r, g, b in color] for color in colors]
    trace = go.Scatter3d(
        x=coord[:, 0], y=coord[:, 1], z=coord[:, 2], mode="markers",
        marker=dict(size=1.5, color=color_strings[0]), text=labels,
        hovertemplate="%{text}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f}) m<extra></extra>",
    )
    figure = go.Figure(trace)
    figure.update_layout(
        title=f"{name} — drag to rotate; scroll to zoom ({len(coord):,} sampled points)",
        template="plotly_dark", margin=dict(l=0, r=0, t=100, b=0),
        scene=dict(aspectmode="data", xaxis_title="X (m)", yaxis_title="Y (m)",
                   zaxis_title="Z (m)"),
        updatemenus=[dict(x=0, y=1.08, direction="right", type="buttons", buttons=[
            dict(label=label, method="restyle", args=[{"marker.color": [color]}])
            for label, color in zip(("RGB", "Semantic", "Rejection: coral = other"), color_strings)
        ])],
    )
    figure.write_html(path, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/semanticurban"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/semanticurban"))
    parser.add_argument("--scenes", nargs="+", help="Exact IDs; default: one rich scene per split")
    parser.add_argument("--max-points", type=int, default=200000, help="PNG and PLY point cap")
    parser.add_argument("--html-max-points", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_points, args.html_max_points) < 1:
        parser.error("Point caps must be positive")
    scenes = sorted(path for split in ("train", "val", "test")
                    for path in (args.data_root / split).glob("*/coord.npy"))
    if args.scenes:
        selected = [p.parent for p in scenes if p.parent.name in args.scenes]
        missing = set(args.scenes) - {p.name for p in selected}
        if missing:
            parser.error(f"Unknown scenes: {sorted(missing)}")
    else:
        selected = []
        for split in ("train", "val", "test"):
            candidates = [p.parent for p in scenes if p.parent.parent.name == split]
            if candidates:
                # Favor rare person/vehicle classes over abundant vegetation.
                def score(path):
                    meta = json.loads((path / "metadata.json").read_text())
                    counts = np.array(meta["raw_label_counts"])
                    return int(counts[[14, 15, 16, 17, 19, 20]].sum())
                selected.append(max(candidates, key=score))
    if not selected:
        parser.error("No converted scenes found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in selected:
        rng = np.random.default_rng(args.seed)
        segment_full = np.load(path / "segment.npy", mmap_mode="r")
        total = len(segment_full)
        index = rng.choice(total, min(total, args.max_points), replace=False)
        coord = np.load(path / "coord.npy", mmap_mode="r")[index]
        color = np.load(path / "color.npy", mmap_mode="r")[index].clip(0, 255).astype(np.uint8)
        segment = segment_full[index]
        rejection = np.where(np.isin(segment + 1, REJECTION_RAW_IDS), 17, -1).astype(np.int32)
        positive_count = int(np.isin(segment_full + 1, REJECTION_RAW_IDS).sum())
        rejection_color = np.where(
            (rejection == 17)[:, None], [255, 95, 80], [90, 100, 115]
        ).astype(np.uint8)
        colors = (color, PALETTE[segment + 1], rejection_color)
        stem = args.output_dir / f"{path.parent.name}_{path.name}"
        write_ply(stem.with_suffix(".ply"), coord, color, segment, rejection)
        render_png(
            stem.with_suffix(".png"), path.name, coord, colors, segment, total, positive_count
        )
        count = min(len(coord), args.html_max_points)
        render_html(stem.with_suffix(".html"), path.name, coord[:count],
                    [c[:count] for c in colors], segment[:count])
        reports.append(dict(scene=path.name, split=path.parent.name, total_points=total,
                            preview_points=len(coord), html_points=count,
                            rejection_positive_points=positive_count,
                            raw_label_counts=np.bincount(segment_full + 1, minlength=24).tolist()))
        print(f"Saved {stem}.png / .html / .ply", flush=True)
    (args.output_dir / "selection.json").write_text(json.dumps(dict(
        seed=args.seed, class_names=CLASS_NAMES, palette=PALETTE.tolist(),
        rejection_raw_ids=REJECTION_RAW_IDS, scenes=reports,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
