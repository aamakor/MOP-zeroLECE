"""Plot the validation WBF threshold sweep as four publication-ready heat maps."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    ROOT / "experiments" / "exdark" / "shared" / "fusion_sweep" / "val"
    / "wbf_sweep_summary.csv"
)
DEFAULT_OUTPUT = DEFAULT_INPUT.with_name("wbf_sensitivity_heatmap")
GROUPS = ("Pareto", "Exposure")
METRICS = (
    ("mAP50_mean", r"mAP$_{50}$"),
    ("mAP50_95_mean", r"mAP$_{50:95}$"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a four-panel heat map from wbf_sweep_summary.csv."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path without an extension; both PNG and PDF are written.",
    )
    parser.add_argument("--adopted-iou", type=float, default=0.55)
    parser.add_argument("--adopted-score", type=float, default=0.001)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def sorted_values(frame, column):
    return sorted(pd.to_numeric(frame[column], errors="raise").unique())


def validate_grid(frame, ious, scores):
    required = {
        "group", "iou", "score_threshold", "runs",
        "mAP50_mean", "mAP50_95_mean",
    }
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    expected = {(group, iou, score) for group in GROUPS
                for iou in ious for score in scores}
    observed = {
        (str(row.group), float(row.iou), float(row.score_threshold))
        for row in frame.itertuples()
    }
    missing = expected.difference(observed)
    duplicates = frame.duplicated(["group", "iou", "score_threshold"])
    if missing:
        raise ValueError(f"Incomplete sweep; missing {len(missing)} cells: {sorted(missing)}")
    if duplicates.any():
        raise ValueError("Sweep summary contains duplicate group/threshold cells.")
    if (pd.to_numeric(frame["runs"], errors="raise") != 3).any():
        raise ValueError("Every heat-map cell must summarize exactly three seeds.")


def grid(frame, group, metric, ious, scores):
    subset = frame.loc[frame["group"] == group].copy()
    table = subset.pivot(index="iou", columns="score_threshold", values=metric)
    return table.reindex(index=ious, columns=scores).to_numpy(dtype=float)


def index_of(values, target, label):
    matches = np.flatnonzero(np.isclose(values, target, rtol=0, atol=1e-12))
    if len(matches) != 1:
        raise ValueError(f"Adopted {label} {target} is not present in the sweep grid.")
    return int(matches[0])


def annotate_cells(axis, values):
    midpoint = (np.nanmin(values) + np.nanmax(values)) / 2
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            colour = "white" if value < midpoint else "black"
            axis.text(column, row, f"{value:.4f}", ha="center", va="center",
                      fontsize=8.5, color=colour)


def main():
    args = parse_args()
    frame = pd.read_csv(args.input)
    frame["iou"] = pd.to_numeric(frame["iou"], errors="raise")
    frame["score_threshold"] = pd.to_numeric(
        frame["score_threshold"], errors="raise"
    )
    ious = sorted_values(frame, "iou")
    scores = sorted_values(frame, "score_threshold")
    validate_grid(frame, ious, scores)

    adopted_row = index_of(np.asarray(ious), args.adopted_iou, "IoU threshold")
    adopted_column = index_of(
        np.asarray(scores), args.adopted_score, "score threshold"
    )

    grids = {
        (group, metric): grid(frame, group, metric, ious, scores)
        for group in GROUPS for metric, _ in METRICS
    }
    limits = {
        metric: (
            min(np.nanmin(grids[(group, metric)]) for group in GROUPS),
            max(np.nanmax(grids[(group, metric)]) for group in GROUPS),
        )
        for metric, _ in METRICS
    }

    figure, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), constrained_layout=True)
    images = {}
    for row, group in enumerate(GROUPS):
        for column, (metric, metric_label) in enumerate(METRICS):
            axis = axes[row, column]
            values = grids[(group, metric)]
            vmin, vmax = limits[metric]
            image = axis.imshow(values, cmap="viridis", vmin=vmin, vmax=vmax,
                                aspect="auto", origin="upper")
            images[metric] = image
            annotate_cells(axis, values)

            # Double outline: configuration adopted for the reported experiments.
            axis.add_patch(patches.Rectangle(
                (adopted_column - 0.47, adopted_row - 0.47), 0.94, 0.94,
                fill=False, edgecolor="black", linewidth=3.7,
            ))
            axis.add_patch(patches.Rectangle(
                (adopted_column - 0.47, adopted_row - 0.47), 0.94, 0.94,
                fill=False, edgecolor="white", linewidth=2.1,
            ))

            # Red star: maximum within this panel (ties are all marked).
            maxima = np.argwhere(np.isclose(values, np.nanmax(values)))
            for maximum_row, maximum_column in maxima:
                axis.plot(maximum_column, maximum_row, marker="*", markersize=13,
                          markerfacecolor="none", markeredgecolor="#d62728",
                          markeredgewidth=1.6)

            axis.set_title(f"{group} {metric_label}", fontweight="bold")
            axis.set_xticks(range(len(scores)), [f"{value:g}" for value in scores])
            axis.set_yticks(range(len(ious)), [f"{value:.2f}" for value in ious])
            axis.set_xlabel("Candidate-score threshold")
            axis.set_ylabel("IoU matching threshold")

    # One colour bar per metric, shared by the Pareto and Exposure panels.
    for column, (metric, metric_label) in enumerate(METRICS):
        colour_bar = figure.colorbar(images[metric], ax=axes[:, column], shrink=0.93,
                                     pad=0.02)
        colour_bar.set_label(f"Mean {metric_label} over three seeds")

    adopted_handle = patches.Patch(
        facecolor="white", edgecolor="black", linewidth=2.5,
        label=rf"Adopted: IoU={args.adopted_iou:g}, score={args.adopted_score:g}",
    )
    maximum_handle = plt.Line2D(
        [], [], marker="*", linestyle="none", markersize=12,
        markerfacecolor="none", markeredgecolor="#d62728",
        label="Panel maximum",
    )
    figure.legend(handles=[adopted_handle, maximum_handle], loc="outside lower center",
                  ncol=2, frameon=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    png = args.output.with_suffix(".png")
    pdf = args.output.with_suffix(".pdf")
    figure.savefig(png, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
