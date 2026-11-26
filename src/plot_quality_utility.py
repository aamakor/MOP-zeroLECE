"""Create separate per-view image-quality and detection figures by dataset."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENTS = ROOT / "experiments"
DISPLAY_DATASETS = {
    "exdark": "ExDark",
    "dark_face": "DarkFace",
    "llvip_visible": "LLVIP",
}
PARETO_VIEWS = [f"P{i}" for i in range(5)]
EXPOSURE_LEVELS = (0.35, 0.45, 0.50, 0.60, 0.65)
EXPOSURE_VIEWS = [f"Exposure_{level:.2f}" for level in EXPOSURE_LEVELS]
VIEW_DISPLAY = {
    **{view: fr"$Y_{{{index}}}$" for index, view in enumerate(PARETO_VIEWS)},
    **{view: fr"$E_{{{level:.2f}}}$"
       for level, view in zip(EXPOSURE_LEVELS, EXPOSURE_VIEWS)},
    "Raw": "Raw",
}
QUALITY_METHODS = {"Raw": "Raw"}
QUALITY_METHODS.update({f"LECE_{view}": view for view in PARETO_VIEWS})
QUALITY_METHODS.update({
    f"LECE_Exposure{int(round(level * 100)):03d}": view
    for level, view in zip(EXPOSURE_LEVELS, EXPOSURE_VIEWS)
})
QUALITY_METRICS = [
    ("brisque_mean", "BRISQUE ↓"),
    ("niqe_mean", "NIQE ↓"),
    ("loe_pct_mean", "Downsampled LOE (48 × 48, %) ↓"),
    #("mean_luminance_mean", "Mean luminance"),
    ("dark_pixels_pct_mean", "Dark-pixel rate (%) ↓"),
    #("dark_flat_noise_ratio_mean", "Dark-region noise ratio (1 = Raw)"),
    ("color_cast_rgb_mean_gap_mean", "RGB mean-gap colour cast ↓"),
    
]


def view_label(value):
    value = str(value)
    if value.lower() == "raw":
        return "Raw"
    if value.startswith("Exposure_"):
        return value
    if value.startswith("P") and value[1:].isdigit():
        return value
    return value


def load_quality(experiment_dir):
    """Combine completed summaries, then add complete checkpoint groups."""
    summary_paths = [experiment_dir / name for name in (
        "external_quality_complete.csv", "external_quality.csv",
        "external_quality_niqe.csv", "new_exposure_niqe.csv")]
    summary_paths = sorted((path for path in summary_paths if path.is_file()),
                           key=lambda path: (path.stat().st_mtime_ns, path.name))
    if not summary_paths:
        return None
    quality = pd.DataFrame()
    for path in summary_paths:
        addition = pd.read_csv(path)
        if "method" not in addition:
            raise ValueError(f"Quality summary has no method column: {path}")
        addition = addition.drop_duplicates("method", keep="last").set_index("method")
        quality = addition.combine_first(quality)
    quality = quality.reset_index()

    expected_images = (int(pd.to_numeric(quality.get("images", pd.Series(dtype=float)),
                                          errors="coerce").max())
                       if "images" in quality and quality["images"].notna().any()
                       else None)
    per_image_paths = [experiment_dir / "external_quality.per_image.csv",
                       experiment_dir / "external_quality_niqe.per_image.csv",
                       experiment_dir / "new_exposure_niqe.per_image.csv"]
    by_method = {row["method"]: row for _, row in quality.iterrows()}
    for path in per_image_paths:
        if not path.is_file():
            continue
        try:
            per_image = pd.read_csv(path)
        except pd.errors.ParserError:
            print(f"Skipping checkpoint while it is being written: {path}")
            continue
        if not {"method", "image"}.issubset(per_image.columns):
            continue
        for method, group in per_image.groupby("method", sort=False):
            group = group.drop_duplicates("image", keep="last")
            image_count = group["image"].nunique()
            if expected_images is not None and image_count < expected_images:
                continue
            row = by_method.setdefault(method, {"method": method})
            row["images"] = image_count
            for metric in group.columns:
                if metric in {"method", "image"}:
                    continue
                values = pd.to_numeric(group[metric], errors="coerce")
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return pd.DataFrame(by_method.values())


def shared_root(experiment_dir, architecture):
    root = experiment_dir / "shared"
    return root if architecture == "yolo11n" else root / architecture


def per_seed_views(experiment_dir, architecture, seed):
    return (shared_root(experiment_dir, architecture) /
            "cross_method_exclusivity" / f"seed_{seed}")


def load_detector_views(experiment_dir, architecture, seeds):
    records = []
    missing = []
    for seed in seeds:
        seed_root = per_seed_views(experiment_dir, architecture, seed)
        for family, views in (("Pareto", PARETO_VIEWS),
                              ("Exposure", EXPOSURE_VIEWS)):
            folder = seed_root / family.lower()
            metrics_path = folder / "individual_view_metrics.csv"
            objects_path = folder / "per_object_complementarity.csv"
            if not metrics_path.is_file() or not objects_path.is_file():
                missing.extend(path for path in (metrics_path, objects_path)
                               if not path.is_file())
                continue
            metrics = pd.read_csv(metrics_path)
            objects = pd.read_csv(objects_path)
            if "raw" not in objects:
                raise ValueError(f"No Raw reference column in {objects_path}")
            raw_detected = objects["raw"].astype(bool)
            total_gt = len(objects)
            for view in views:
                if view not in objects:
                    continue
                detected = objects[view].astype(bool)
                beyond_raw = int((detected & ~raw_detected).sum())
                metric_row = metrics.loc[
                    metrics["view"].map(view_label) == view_label(view)
                ]
                if metric_row.empty:
                    continue
                row = metric_row.iloc[0]
                records.append({
                    "seed": seed,
                    "family": family,
                    "view": view_label(view),
                    "mAP50": float(row["mAP50"]),
                    "mAP50_95": float(row["mAP50_95"]),
                    "recall": float(row.filter(like="recall@").iloc[0]),
                    "correct_gt_objects": int(row["correct_gt_objects"]),
                    "exclusive_gt_objects": int(row["unique_gt_objects"]),
                    "beyond_raw_gt_objects": beyond_raw,
                    "beyond_raw_gt_pct": 100 * beyond_raw / max(total_gt, 1),
                    "total_gt_objects": total_gt,
                })
            # Add the common Raw baseline once; both family exports use the same
            # shared-detector checkpoint and Raw predictions for this seed.
            if family == "Pareto":
                raw_row = metrics.loc[metrics["view"].map(view_label) == "Raw"]
                if not raw_row.empty:
                    row = raw_row.iloc[0]
                    records.append({
                        "seed": seed, "family": "Raw", "view": "Raw",
                        "mAP50": float(row["mAP50"]),
                        "mAP50_95": float(row["mAP50_95"]),
                        "recall": float(row.filter(like="recall@").iloc[0]),
                        "correct_gt_objects": int(row["correct_gt_objects"]),
                        "exclusive_gt_objects": 0,
                        "beyond_raw_gt_objects": 0,
                        "beyond_raw_gt_pct": 0.0,
                        "total_gt_objects": total_gt,
                    })
    return pd.DataFrame(records), missing


def quality_view_table(quality):
    if quality is None or "method" not in quality:
        return pd.DataFrame()
    frame = quality.copy()
    frame["view"] = frame["method"].map(QUALITY_METHODS)
    frame = frame.dropna(subset=["view"])
    return frame.drop_duplicates("view", keep="last")


def summarize_quality_dataset(dataset, quality):
    """Return quality-only rows for Raw and the ten LE-CE representations."""
    quality_views = quality_view_table(quality)
    if quality_views.empty:
        return pd.DataFrame()
    result = quality_views[quality_views["view"].isin(["Raw", *PARETO_VIEWS,
                                                        *EXPOSURE_VIEWS])].copy()
    result.insert(0, "dataset", dataset)
    return result


def plot_quality_panels(summary, output):
    datasets = list(dict.fromkeys(summary["dataset"]))
    if not datasets:
        return
    colors = {"Pareto": "#2864A5", "Exposure": "#E47727", "Raw": "#555555"}
    markers = {"Pareto": "o", "Exposure": "s", "Raw": "D"}
    fig, axes = plt.subplots(len(datasets), len(QUALITY_METRICS),
                             figsize=(3.8 * len(QUALITY_METRICS), 3.8 * len(datasets)),
                             squeeze=False)
    for row_index, dataset in enumerate(datasets):
        data = summary[summary["dataset"] == dataset].set_index("view")
        for col_index, (metric, label) in enumerate(QUALITY_METRICS):
            ax = axes[row_index, col_index]
            if metric not in data or not data[metric].notna().any():
                ax.text(.5, .5, f"{label}\nnot available", ha="center", va="center",
                        transform=ax.transAxes)
                continue
            positions = np.arange(len(PARETO_VIEWS) + len(EXPOSURE_VIEWS))
            for family, views, indices in (
                ("Pareto", PARETO_VIEWS, positions[:5]),
                ("Exposure", EXPOSURE_VIEWS, positions[5:]),
            ):
                y = [pd.to_numeric(pd.Series([data[metric].get(view, np.nan)]),
                                    errors="coerce").iloc[0] for view in views]
                std_metric = metric.removesuffix("_mean") + "_std"
                errors = ([data[std_metric].get(view, 0) for view in views]
                          if std_metric in data else None)
                ax.errorbar(indices, y, yerr=errors, color=colors[family],
                            marker=markers[family], linestyle="-", capsize=2,
                            markersize=4, label=family)
            if "Raw" in data.index and pd.notna(data.loc["Raw"].get(metric, np.nan)):
                ax.axhline(float(data.loc["Raw", metric]), color=colors["Raw"],
                           linestyle=":", linewidth=1, label="Raw reference")
            ax.set_xticks(positions)
            ax.set_xticklabels(PARETO_VIEWS + EXPOSURE_VIEWS,
                               rotation=55, ha="right", fontsize=7)
            ax.set_ylabel(label)
            ax.set_title(dataset.replace("_", " ").title())
            ax.grid(True, linestyle="--", alpha=.35)
            if row_index == 0 and col_index == 0:
                ax.legend(fontsize=7)
    #fig.suptitle("Image quality by representation (no detection metrics)", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def summarize_detection_dataset(dataset, detector):
    if detector.empty:
        return pd.DataFrame()
    summary = (detector.groupby(["family", "view"], as_index=False)
               .agg(seeds=("seed", "nunique"),
                    mAP50_mean=("mAP50", "mean"),
                    mAP50_std=("mAP50", "std"),
                    mAP50_95_mean=("mAP50_95", "mean"),
                    mAP50_95_std=("mAP50_95", "std"),
                    recall_mean=("recall", "mean"),
                    recall_std=("recall", "std"),
                    beyond_raw_gt_pct_mean=("beyond_raw_gt_pct", "mean"),
                    beyond_raw_gt_pct_std=("beyond_raw_gt_pct", "std"),
                    exclusive_gt_objects_mean=("exclusive_gt_objects", "mean"),
                    exclusive_gt_objects_std=("exclusive_gt_objects", "std")))
    summary.insert(0, "dataset", dataset)
    for column in summary.columns:
        if column.endswith("_std"):
            summary[column] = summary[column].fillna(0.0)
    return summary


def plot_detection_panels(summary, output):
    datasets = list(dict.fromkeys(summary["dataset"]))
    if not datasets:
        return
    metrics = [
        ("mAP50_mean", "mAP50_std", "Individual-view mAP@0.5"),
        ("beyond_raw_gt_pct_mean", "beyond_raw_gt_pct_std",
         "Beyond-Raw GT recovery (%)"),
        ("exclusive_gt_objects_mean", "exclusive_gt_objects_std",
         "View-exclusive GT objects (count)"),
    ]
    colors = {"Raw": "#555555", "Pareto": "#2864A5", "Exposure": "#E47727"}
    markers = {"Raw": "D", "Pareto": "o", "Exposure": "s"}
    fig, axes = plt.subplots(len(datasets), len(metrics),
                             figsize=(5.2 * len(metrics), 3.9 * len(datasets)),
                             squeeze=False)
    all_views = ["Raw", *PARETO_VIEWS, *EXPOSURE_VIEWS]
    for row_index, dataset in enumerate(datasets):
        data = summary[summary["dataset"] == dataset].set_index("view")
        for col_index, (metric, std_metric, ylabel) in enumerate(metrics):
            ax = axes[row_index, col_index]
            positions = np.arange(len(all_views))
            for family, views in (("Raw", ["Raw"]),
                                  ("Pareto", PARETO_VIEWS),
                                  ("Exposure", EXPOSURE_VIEWS)):
                family_rows = data.loc[data.index.intersection(views)]
                if family_rows.empty or metric not in family_rows:
                    continue
                ordered = [view for view in views if view in family_rows.index]
                x = [all_views.index(view) for view in ordered]
                y = [family_rows.loc[view, metric] for view in ordered]
                yerr = [family_rows.loc[view, std_metric] for view in ordered]
                ax.errorbar(x, y, yerr=yerr, color=colors[family],
                            marker=markers[family], linestyle="-" if family != "Raw" else "none",
                            capsize=3, markersize=5, label=family)
            ax.set_xticks(positions)
            ax.set_xticklabels(all_views, rotation=50, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(dataset.replace("_", " ").title())
            ax.grid(True, linestyle="--", alpha=.35)
            if row_index == 0 and col_index == 0:
                ax.legend()
    fig.suptitle("Shared-detector results by representation (image-quality metrics excluded)", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--datasets", nargs="+",
                        default=["exdark", "dark_face", "llvip_visible"])
    parser.add_argument("--architecture", choices=("yolo11n", "rtdetr_l", "rtdetr_x"),
                        default="yolo11n",
                        help="Shared detector architecture used for per-view evaluation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    package = args.experiments_root / "results_package"
    if args.output_dir is None:
        quality_table_path = package / "tables/image_quality_lece_per_view.csv"
        quality_plot = package / "plots/image_quality/image_quality_by_dataset.png"
        detection_table_path = package / f"tables/detection_per_view_{args.architecture}.csv"
        detection_plot = (package / "plots/downstream_detection" /
                          f"detection_by_dataset_{args.architecture}.png")
    else:
        quality_table_path = args.output_dir / "image_quality_per_view.csv"
        quality_plot = args.output_dir / "image_quality_by_dataset.png"
        detection_table_path = args.output_dir / f"detection_per_view_{args.architecture}.csv"
        detection_plot = args.output_dir / f"detection_by_dataset_{args.architecture}.png"

    all_quality_summaries = []
    quality_summaries = []
    detection_summaries = []
    for dataset in args.datasets:
        experiment_dir = args.experiments_root / dataset
        quality = load_quality(experiment_dir)
        if quality is not None:
            full_quality = quality.copy()
            full_quality.insert(0, "dataset", DISPLAY_DATASETS.get(dataset, dataset))
            all_quality_summaries.append(full_quality)
            quality_summary = summarize_quality_dataset(dataset, quality)
            if not quality_summary.empty:
                quality_summaries.append(quality_summary)
                present = set(quality_summary["view"])
                absent = [view for view in [*PARETO_VIEWS, *EXPOSURE_VIEWS]
                          if view not in present]
                if absent:
                    print(f"{dataset}: quality rows unavailable for {', '.join(absent)}")
                if "niqe_mean" in quality_summary:
                    missing_niqe = quality_summary.loc[
                        quality_summary["niqe_mean"].isna(), "view"].tolist()
                    if missing_niqe:
                        print(f"{dataset}: NIQE unavailable for {', '.join(missing_niqe)}")
        else:
            print(f"{dataset}: quality summary CSVs are not available.")

        detector, missing = load_detector_views(experiment_dir, args.architecture,
                                                args.seeds)
        if missing:
            print(f"{dataset}: missing detector result files; found {len(detector)} view-seed rows.")
        detection_summary = summarize_detection_dataset(dataset, detector)
        if not detection_summary.empty:
            detection_summaries.append(detection_summary)
            print(f"{dataset}: detector plot includes {len(detection_summary)} views.")

    if all_quality_summaries and args.output_dir is None:
        combined_quality_path = package / "tables/image_quality_metrics.csv"
        combined_quality_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(all_quality_summaries, ignore_index=True, sort=False).to_csv(
            combined_quality_path, index=False)
        print(f"Saved all-method image-quality table to {combined_quality_path}")
    if quality_summaries:
        quality_table = pd.concat(quality_summaries, ignore_index=True)
        quality_table_path.parent.mkdir(parents=True, exist_ok=True)
        quality_plot.parent.mkdir(parents=True, exist_ok=True)
        quality_table.to_csv(quality_table_path, index=False)
        plot_quality_panels(quality_table, quality_plot)
        print(f"Saved image-quality table and figure: {quality_table_path}, {quality_plot}")
    else:
        print("No image-quality figure generated: no quality summaries found.")
    if detection_summaries:
        detection_table = pd.concat(detection_summaries, ignore_index=True)
        detection_table_path.parent.mkdir(parents=True, exist_ok=True)
        detection_plot.parent.mkdir(parents=True, exist_ok=True)
        detection_table.to_csv(detection_table_path, index=False)
        plot_detection_panels(detection_table, detection_plot)
        print(f"Saved detection table and figure: {detection_table_path}, {detection_plot}")
    else:
        print("No detection figure generated: no shared-detector results found.")


if __name__ == "__main__":
    main()
