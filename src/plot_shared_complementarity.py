"""Plot shared-detector Pareto-versus-Exposure object recovery summaries."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "experiments/results_package"


def plot_architecture(architecture, input_path, output_path):
    table = pd.read_csv(input_path)
    if table.empty:
        print(f"No complementarity data for {architecture}; skipped.")
        return
    datasets = list(table["dataset"])
    metrics = [
        ("pareto_beyond_raw_pct_mean", "pareto_beyond_raw_pct_std",
         "Beyond-Raw GT recovery (%)", "beyond_raw"),
        ("pareto_oracle_pct_mean", "pareto_oracle_pct_std",
         "Oracle GT coverage (%)", "oracle"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.1 * len(metrics), 4.0),
                             squeeze=False)
    colors = {"Pareto": "#2864A5", "Exposure": "#E47727"}
    x = np.arange(len(datasets))
    width = 0.34
    for ax, (mean_col, std_col, title, measure) in zip(axes[0], metrics):
        for index, family in enumerate(("Pareto", "Exposure")):
            mean_col_actual = ("pareto" if family == "Pareto" else "exposure")
            if measure == "beyond_raw":
                mean_col_actual += "_beyond_raw_pct_mean"
                std_col_actual = mean_col_actual.replace("_mean", "_std")
            else:
                mean_col_actual += "_oracle_pct_mean"
                std_col_actual = mean_col_actual.replace("_mean", "_std")
            values = table.set_index("dataset").reindex(datasets)[mean_col_actual]
            errors = table.set_index("dataset").reindex(datasets)[std_col_actual]
            ax.bar(x + (index - .5) * width, values, width,
                   yerr=errors, capsize=3, color=colors[family], label=family)
        ax.set_title(title)
        ax.set_ylabel("Ground-truth objects (%)")
        ax.set_xticks(x, datasets, rotation=25, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=.3)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Shared-detector complementarity by family ({architecture}; confidence 0.25)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=PACKAGE)
    args = parser.parse_args()
    for architecture in ("yolo11n", "rtdetr_l"):
        source = args.package_dir / f"tables/{architecture}/shared_detector_exclusivity.csv"
        output = args.package_dir / f"plots/complementarity/shared_complementarity_{architecture}.png"
        if source.is_file():
            plot_architecture(architecture, source, output)


if __name__ == "__main__":
    main()
