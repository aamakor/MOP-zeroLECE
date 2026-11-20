"""Create separate image-quality and Pareto-complementarity figures.

The image-quality figure contains image metrics only. The complementarity
figure contains shared-detector GT-object recovery only; it does not include
mAP or WBF, which belong in later detection/fusion results.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
VIEWS = ["P0", "P1", "P2", "P3", "P4",
         "Exposure_0.35", "Exposure_0.45", "Exposure_0.50",
         "Exposure_0.60", "Exposure_0.65"]
METHOD_TO_VIEW = {f"LECE_P{i}": f"P{i}" for i in range(5)}
METHOD_TO_VIEW.update({
    "LECE_Exposure035": "Exposure_0.35",
    "LECE_Exposure045": "Exposure_0.45",
    "LECE_Exposure050": "Exposure_0.50",
    "LECE_Exposure060": "Exposure_0.60",
    "LECE_Exposure065": "Exposure_0.65",
})
QUALITY_METRICS = [
    ("niqe_mean", "NIQE (lower is better)"),
    ("brisque_mean", "BRISQUE (lower is better)"),
    ("loe_pct_mean", "Approximate LOE (%) (lower is better)"),
    ("dark_pixels_pct_mean", "Dark pixels (%) (lower means fewer very dark pixels)"),
    ("saturated_pixels_pct_mean", "Saturated pixels (%) (lower means less clipping)"),
    ("dark_flat_noise_ratio_mean", "Dark-region residual-noise ratio vs Raw (1 = Raw)"),
    ("color_cast_rgb_mean_gap_mean", "RGB mean-gap colour-cast statistic (lower is less cast)"),
    ("mean_luminance_mean", "Mean luminance (descriptive; higher is brighter)"),
    ("entropy_bits_mean", "Entropy (bits; descriptive, not a quality ranking)"),
]
FAMILY_STYLE = {
    "Pareto": ("#2864A5", "o"),
    "Exposure": ("#E47727", "s"),
}


def read_quality(experiment_dir):
    """Read merged summaries or combine the BRISQUE and NIQE summaries."""
    paths = [experiment_dir / "external_quality_complete.csv",
             experiment_dir / "external_quality.csv",
             experiment_dir / "external_quality_niqe.csv"]
    frames = [pd.read_csv(path) for path in paths if path.is_file()]
    if not frames:
        return pd.DataFrame()
    result = frames[0]
    for frame in frames[1:]:
        if "method" not in frame:
            continue
        if "images" in frame and "images" in result:
            frame = frame.drop(columns="images")
        result = result.merge(frame, on="method", how="outer",
                              suffixes=("", "_duplicate"))
        result = result.loc[:, ~result.columns.str.endswith("_duplicate")]
    result["view"] = result["method"].map(METHOD_TO_VIEW)
    result = result.dropna(subset=["view"])
    return result.drop_duplicates("view", keep="last")


def plot_quality(experiments_root, datasets, output):
    available = []
    for dataset in datasets:
        table = read_quality(experiments_root / dataset)
        if table.empty:
            print(f"Image quality: skipping {dataset}; no quality summary found.")
            continue
        table.insert(0, "dataset", dataset)
        available.append(table)
        present = set(table["view"])
        missing = [view for view in VIEWS if view not in present]
        if missing:
            print(f"Image quality: {dataset} is missing quality rows for: {', '.join(missing)}")
    if not available:
        raise RuntimeError("No image-quality summaries were found.")

    data = pd.concat(available, ignore_index=True)
    datasets = list(dict.fromkeys(data["dataset"]))
    fig, axes = plt.subplots(len(datasets), len(QUALITY_METRICS),
                             figsize=(3.7 * len(QUALITY_METRICS), 3.5 * len(datasets)),
                             squeeze=False)
    x = np.arange(len(VIEWS))
    for row_index, dataset in enumerate(datasets):
        subset = data[data["dataset"] == dataset].set_index("view")
        for col_index, (metric, label) in enumerate(QUALITY_METRICS):
            ax = axes[row_index, col_index]
            if metric not in subset.columns or not subset[metric].notna().any():
                ax.text(.5, .5, f"{metric.removesuffix('_mean')}\nnot available",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            values = pd.to_numeric(subset[metric], errors="coerce")
            std_name = metric.removesuffix("_mean") + "_std"
            errors = (pd.to_numeric(subset[std_name], errors="coerce").fillna(0)
                      if std_name in subset.columns else pd.Series(0, index=subset.index))
            for family, indices in (("Pareto", np.arange(5)),
                                    ("Exposure", np.arange(5, 10))):
                family_views = [VIEWS[i] for i in indices]
                y = [values.get(view, np.nan) for view in family_views]
                yerr = [errors.get(view, 0) for view in family_views]
                color, marker = FAMILY_STYLE[family]
                ax.errorbar(indices, y, yerr=yerr, color=color, marker=marker,
                            linestyle="-", capsize=3, markersize=4, label=family)
            # Raw is a reference for the metrics where it has a valid summary.
            raw = read_quality(experiments_root / dataset)
            raw_rows = raw[raw["method"].str.lower() == "raw"]
            if not raw_rows.empty and metric in raw_rows:
                raw_value = pd.to_numeric(raw_rows.iloc[0][metric], errors="coerce")
                if pd.notna(raw_value):
                    ax.axhline(raw_value, color="#666666", linestyle=":", linewidth=1,
                               label="Raw reference")
            ax.set_title(dataset.replace("_", " ").title())
            ax.set_ylabel(label)
            ax.set_xticks(x)
            ax.set_xticklabels(VIEWS, rotation=55, ha="right", fontsize=7)
            ax.grid(True, linestyle="--", alpha=.3)
            if row_index == 0 and col_index == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Image-quality metrics across Pareto and fixed-exposure representations", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(output.with_suffix(".csv"), index=False)
    print(f"Saved image-quality figure: {output}")
    print(f"Saved plotted quality rows: {output.with_suffix('.csv')}")


def load_seed_complementarity(experiment_dir, seeds):
    rows = []
    gt_counts = {}
    for seed in seeds:
        for family in ("pareto", "exposure"):
            path = (experiment_dir / "shared" / "cross_method_exclusivity" /
                    f"seed_{seed}" / family / "per_object_complementarity.csv")
            if not path.is_file():
                continue
            objects = pd.read_csv(path)
            if "raw" not in objects or "exclusive_view" not in objects:
                continue
            raw = objects["raw"].astype(bool)
            gt_counts[(seed, family)] = len(objects)
            views = VIEWS[:5] if family == "pareto" else VIEWS[5:]
            for view in views:
                if view not in objects:
                    continue
                detected = objects[view].astype(bool)
                beyond = int((detected & ~raw).sum())
                exclusive = int((objects["exclusive_view"] == view).sum())
                rows.append({"seed": seed, "family": family.title(), "view": view,
                             "beyond_raw_pct": 100 * beyond / max(len(objects), 1),
                             "exclusive_view_pct": 100 * exclusive / max(len(objects), 1),
                             "beyond_raw_objects": beyond,
                             "exclusive_view_objects": exclusive,
                             "ground_truth_objects": len(objects)})
    return pd.DataFrame(rows)


def plot_complementarity(experiments_root, datasets, seeds, output):
    frames = []
    for dataset in datasets:
        frame = load_seed_complementarity(experiments_root / dataset, seeds)
        if frame.empty:
            print(f"Complementarity: skipping {dataset}; shared per-object results unavailable.")
            continue
        frame.insert(0, "dataset", dataset)
        frames.append(frame)
    if not frames:
        raise RuntimeError("No shared-detector per-object complementarity results found.")
    data = pd.concat(frames, ignore_index=True)
    summary = (data.groupby(["dataset", "family", "view"], as_index=False)
               .agg(seeds=("seed", "nunique"),
                    beyond_raw_pct_mean=("beyond_raw_pct", "mean"),
                    beyond_raw_pct_std=("beyond_raw_pct", "std"),
                    exclusive_view_pct_mean=("exclusive_view_pct", "mean"),
                    exclusive_view_pct_std=("exclusive_view_pct", "std")))
    for column in ("beyond_raw_pct_std", "exclusive_view_pct_std"):
        summary[column] = summary[column].fillna(0)
    datasets = list(dict.fromkeys(summary["dataset"]))
    fig, axes = plt.subplots(len(datasets), 2,
                             figsize=(12, 4.0 * len(datasets)), squeeze=False)
    for row_index, dataset in enumerate(datasets):
        group = summary[summary["dataset"] == dataset]
        for col, (metric, error, ylabel, title) in enumerate((
            ("beyond_raw_pct_mean", "beyond_raw_pct_std",
             "GT objects (%)", "Detected by view, missed by Raw"),
            ("exclusive_view_pct_mean", "exclusive_view_pct_std",
             "GT objects (%)", "Detected only by this view within Raw + family"),
        )):
            ax = axes[row_index, col]
            for family in ("Pareto", "Exposure"):
                family_data = group[group["family"] == family].set_index("view")
                views = VIEWS[:5] if family == "Pareto" else VIEWS[5:]
                positions = np.arange(len(views)) + (0 if family == "Pareto" else 5)
                color, marker = FAMILY_STYLE[family]
                y = [family_data[metric].get(view, np.nan) for view in views]
                yerr = [family_data[error].get(view, 0) for view in views]
                ax.errorbar(positions, y, yerr=yerr, color=color, marker=marker,
                            linestyle="-", capsize=3, markersize=5, label=family)
            ax.set_title(f"{dataset.replace('_', ' ').title()}: {title}")
            ax.set_ylabel(ylabel)
            ax.set_xticks(np.arange(10))
            ax.set_xticklabels(VIEWS, rotation=50, ha="right")
            ax.grid(True, linestyle="--", alpha=.35)
            if row_index == 0 and col == 0:
                ax.legend()
    fig.suptitle("Per-view object complementarity under the shared detector", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    summary.to_csv(output.with_suffix(".csv"), index=False)
    print(f"Saved complementarity figure: {output}")
    print(f"Saved per-view complementarity table: {output.with_suffix('.csv')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=ROOT / "experiments")
    parser.add_argument("--datasets", nargs="+",
                        default=["exdark", "dark_face", "llvip_visible"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "results_figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_quality(args.experiments_root, args.datasets,
                 args.output_dir / "image_quality_by_dataset.png")
    plot_complementarity(args.experiments_root, args.datasets, args.seeds,
                         args.output_dir / "pareto_representation_complementarity.png")


if __name__ == "__main__":
    main()
