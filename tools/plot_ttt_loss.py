#!/usr/bin/env python3
"""Plot mean TTT and held-out metrics parsed from a test log."""

import argparse
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

# Keep Matplotlib usable in containers where the user's config directory is
# read-only. An explicitly configured MPLCONFIGDIR still takes precedence.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pointcept-matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FLOAT_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TTT_STEP_PATTERN = re.compile(r"TTT step\s+(?P<step>\d+):(?P<metrics>.*)")
METRIC_PATTERN = re.compile(
    rf"(?P<name>heldout_kd_loss|heldout_seg_loss|heldout_mIoU|"
    rf"kd_loss|seg_loss|mIoU)"
    rf"\s*=\s*(?P<value>{FLOAT_PATTERN})"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Average TTT metrics by step across all currently available scenes "
            "in a log and save a figure."
        )
    )
    parser.add_argument("log", type=Path, help="Path to test.log")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: <log directory>/ttt_loss_curve.png)",
    )
    parser.add_argument(
        "--title",
        default="Average TTT metrics by adaptation step",
        help="Figure title",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="TensorBoard output directory (default: <log directory>/tensorboard)",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Output image DPI")
    return parser.parse_args()


def parse_losses(log_path):
    losses = defaultdict(list)
    heldout_losses = defaultdict(list)
    train_seg_losses = defaultdict(list)
    seg_losses = defaultdict(list)
    train_mious = defaultdict(list)
    mious = defaultdict(list)
    destinations = {
        "kd_loss": losses,
        "heldout_kd_loss": heldout_losses,
        "seg_loss": train_seg_losses,
        "heldout_seg_loss": seg_losses,
        "mIoU": train_mious,
        "heldout_mIoU": mious,
    }

    # A test may still be appending to this file. Iterating line-by-line safely
    # ignores a final partial line that does not yet match the complete record.
    with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
        for line in log_file:
            step_match = TTT_STEP_PATTERN.search(line)
            if step_match is None:
                continue
            step = int(step_match.group("step"))
            for metric in METRIC_PATTERN.finditer(step_match.group("metrics")):
                destinations[metric.group("name")][step].append(
                    float(metric.group("value"))
                )

    return losses, heldout_losses, train_seg_losses, seg_losses, train_mious, mious


def average_by_step(values):
    steps = sorted(values)
    averages = [sum(values[step]) / len(values[step]) for step in steps]
    counts = [len(values[step]) for step in steps]
    return steps, averages, counts


def plot_losses(
    losses,
    heldout_losses,
    train_seg_losses,
    seg_losses,
    train_mious,
    mious,
    output_path,
    title,
    dpi,
    tensorboard_dir=None,
):
    steps, loss_average, loss_counts = average_by_step(losses)
    has_seg = bool(train_seg_losses or seg_losses)
    has_miou = bool(train_mious or mious)
    num_axes = 1 + int(has_seg) + int(has_miou)
    fig, axes = plt.subplots(
        num_axes,
        1,
        figsize=(9, 3.2 * num_axes + 1.5),
        squeeze=False,
    )
    axis = axes[0, 0]
    axis.plot(
        steps,
        loss_average,
        label="TTT KD loss",
        color="#1f77b4",
        linewidth=2,
    )

    heldout_counts = []
    if heldout_losses:
        heldout_steps, heldout_average, heldout_counts = average_by_step(
            heldout_losses
        )
        axis.plot(
            heldout_steps,
            heldout_average,
            label="Held-out KD loss",
            color="#d62728",
            linewidth=2,
        )

    seg_counts = []
    train_seg_counts = []
    if has_seg:
        seg_axis = axes[1, 0]
    if train_seg_losses:
        train_seg_steps, train_seg_average, train_seg_counts = average_by_step(
            train_seg_losses
        )
        seg_axis.plot(
            train_seg_steps,
            train_seg_average,
            label="TTT segmentation loss",
            color="#9467bd",
            linewidth=2,
        )
    if seg_losses:
        seg_steps, seg_average, seg_counts = average_by_step(seg_losses)
        seg_axis.plot(
            seg_steps,
            seg_average,
            label="Held-out segmentation loss",
            color="#ff7f0e",
            linewidth=2,
        )
    if has_seg:
        seg_axis.set_xlabel("TTT step")
        seg_axis.set_ylabel("Average segmentation loss")
        seg_axis.grid(True, linestyle="--", alpha=0.35)
        seg_axis.legend()

    axis.set_title(title)
    axis.set_xlabel("TTT step")
    axis.set_ylabel("Average KD loss")
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend()

    min_count = min(loss_counts)
    max_count = max(loss_counts)
    count_text = f"TTT samples per step: {min_count}-{max_count}"
    if heldout_counts:
        count_text += (
            f"\nHeld-out samples per step: "
            f"{min(heldout_counts)}-{max(heldout_counts)}"
        )
    axis.text(
        0.99,
        0.02,
        count_text,
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )

    miou_counts = []
    train_miou_counts = []
    miou_averages = []
    if has_miou:
        miou_axis = axes[1 + int(has_seg), 0]
    if train_mious:
        train_miou_steps, train_miou_average, train_miou_counts = average_by_step(
            train_mious
        )
        miou_averages.extend(train_miou_average)
        miou_axis.plot(
            train_miou_steps,
            train_miou_average,
            label="TTT mIoU",
            color="#17becf",
            linewidth=2,
        )
    if mious:
        miou_steps, miou_average, miou_counts = average_by_step(mious)
        miou_averages.extend(miou_average)
        miou_axis.plot(
            miou_steps,
            miou_average,
            label="Held-out mIoU",
            color="#2ca02c",
            linewidth=2,
        )
    if has_miou:
        miou_axis.set_xlabel("TTT step")
        miou_axis.set_ylabel("Average mIoU")
        miou_min, miou_max = min(miou_averages), max(miou_averages)
        margin = max((miou_max - miou_min) * 0.1, 0.005)
        miou_axis.set_ylim(max(0, miou_min - margin), min(1, miou_max + margin))
        miou_axis.grid(True, linestyle="--", alpha=0.35)
        miou_axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if tensorboard_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=tensorboard_dir, purge_step=0)
        writer.add_figure("TTT/metric_charts", fig, global_step=0)
        scalar_groups = {
            "TTT/kd_loss": losses,
            "heldout/kd_loss": heldout_losses,
            "TTT/seg_loss": train_seg_losses,
            "heldout/seg_loss": seg_losses,
            "TTT/mIoU": train_mious,
            "heldout/mIoU": mious,
        }
        for tag, values in scalar_groups.items():
            if values:
                scalar_steps, averages, _ = average_by_step(values)
                for step, average in zip(scalar_steps, averages):
                    writer.add_scalar(tag, average, step)
        writer.close()
    plt.close(fig)

    return (
        steps,
        loss_counts,
        heldout_counts,
        train_seg_counts,
        seg_counts,
        train_miou_counts,
        miou_counts,
    )


def main():
    args = parse_args()
    if not args.log.is_file():
        raise FileNotFoundError(f"Log file not found: {args.log}")

    output_path = args.output or args.log.parent / "ttt_loss_curve.png"
    # tensorboard_dir = args.tensorboard_dir or args.log.parent / "tensorboard"
    tensorboard_dir = args.tensorboard_dir or args.log.parent
    metrics = parse_losses(args.log)
    losses, heldout_losses, train_seg_losses, seg_losses, train_mious, mious = metrics
    if not losses:
        raise RuntimeError(f"No 'TTT step N' loss records found in {args.log}")

    counts = plot_losses(
        *metrics, output_path, args.title, args.dpi, tensorboard_dir
    )
    (
        steps,
        loss_counts,
        heldout_counts,
        train_seg_counts,
        seg_counts,
        train_miou_counts,
        miou_counts,
    ) = counts
    print(f"Parsed {sum(loss_counts)} TTT records over {len(steps)} steps.")
    print(
        "TTT contributors per step: "
        f"min={min(loss_counts)}, max={max(loss_counts)}."
    )
    if heldout_counts:
        print(
            f"Parsed {sum(heldout_counts)} held-out records; contributors per "
            f"step: min={min(heldout_counts)}, max={max(heldout_counts)}."
        )
    else:
        print("No held-out loss values were found; plotted TTT loss only.")
    if seg_counts:
        print(f"Parsed {sum(seg_counts)} held-out segmentation-loss records.")
    if train_seg_counts:
        print(f"Parsed {sum(train_seg_counts)} TTT segmentation-loss records.")
    if miou_counts:
        print(f"Parsed {sum(miou_counts)} held-out mIoU records.")
    if train_miou_counts:
        print(f"Parsed {sum(train_miou_counts)} TTT mIoU records.")
    print(f"Saved figure to {output_path}")
    print(f"Saved TensorBoard events to {tensorboard_dir}")


if __name__ == "__main__":
    main()
