"""Explain which object properties are recovered by raw and Pareto views."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROPERTIES = {
    "luminance": "Luminance",
    "contrast_abs": "Absolute contrast",
    "contrast_rel": "Relative contrast",
    "gradient_abs": "Gradient strength",
    "gradient_rel": "Relative gradient strength",
    "area_ratio": "Object size",
}


"""{
    "luminance": "Luminance",
    "contrast": "Contrast",
    "detail": "Detail",
    "area_ratio": "Object size",
}"""


def classify_objects(objects):
    required = {"raw", *PROPERTIES}
    missing = required - set(objects.columns)
    if missing:
        raise ValueError(f"Missing columns in per-object CSV: {sorted(missing)}")

    pareto_columns = [column for column in objects.columns
                      if column not in {"raw", "image_id", "sub_folder", "gt_id",
                                        "class", "x1", "y1", "x2", "y2",
                                        *PROPERTIES, "num_views", "exclusive_view"}]
    if not pareto_columns:
        raise ValueError("No Pareto view columns were found in the CSV.")

    raw_hit = pd.to_numeric(objects["raw"], errors="coerce").fillna(0).astype(bool)
    pareto_hit = objects[pareto_columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype(bool).any(axis=1)

    objects = objects.copy()
    comparison_name = ("Exposure" if any(column.startswith("Exposure_")
                       for column in pareto_columns) else "Pareto")
    only_name = f"{comparison_name}-only"
    objects["recovery_group"] = "Neither"
    objects.loc[raw_hit & ~pareto_hit, "recovery_group"] = "Raw-only"
    objects.loc[~raw_hit & pareto_hit, "recovery_group"] = only_name
    objects.loc[raw_hit & pareto_hit, "recovery_group"] = "Both"
    return objects, pareto_columns, only_name


def make_plots(objects, output_dir, only_name):
    groups = ["Raw-only", only_name, "Both", "Neither"]
    colors = {"Raw-only": "#d62728", "Pareto-only": "#2ca02c",
              "Exposure-only": "#2ca02c",
              "Both": "#1f77b4", "Neither": "#7f7f7f"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (column, title) in zip(axes.flat, PROPERTIES.items()):
        data = [pd.to_numeric(objects.loc[objects.recovery_group == group, column],
                              errors="coerce").dropna() for group in groups]
        box = axis.boxplot(data, labels=groups, patch_artist=True, showfliers=False)
        for patch, group in zip(box["boxes"], groups):
            patch.set_facecolor(colors[group])
            patch.set_alpha(0.65)
        axis.set_title(title)
        axis.set_ylabel("Value")
        axis.tick_params(axis="x", rotation=25)
        axis.grid(True, axis="y", linestyle="--", alpha=0.4)
    figure.suptitle("Raw-only, Pareto-only, Both, and Neither object properties")
    figure.tight_layout()
    figure.savefig(output_dir / "recovery_property_distributions.png", dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Folder containing per_object_complementarity.csv.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    results_dir = args.results_dir or (
        Path(__file__).resolve().parent /
        "experiments/exdark/pareto/complementarity/with_raw/conf_0p25")
    input_csv = results_dir / "per_object_complementarity.csv"
    output_dir = args.output_dir or results_dir / "recovery_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing {input_csv}. Run with-raw analysis first.")

    objects, pareto_columns, only_name = classify_objects(pd.read_csv(input_csv))
    objects.to_csv(output_dir / "categorized_objects.csv", index=False)
    summary = (objects["recovery_group"].value_counts()
               .reindex(["Raw-only", only_name, "Both", "Neither"], fill_value=0)
               .rename_axis("recovery_group").reset_index(name="objects"))
    summary.to_csv(output_dir / "recovery_summary.csv", index=False)
    make_plots(objects, output_dir, only_name)
    print(f"Raw view: raw; {only_name[:-5]} views: {', '.join(pareto_columns)}")
    print(summary.to_string(index=False))
    print(f"Saved categorized objects and plots to {output_dir}")


if __name__ == "__main__":
    main()
