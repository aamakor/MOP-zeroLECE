"""Plot Pareto losses and cross-dataset Pareto-versus-Exposure comparisons."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOSS_NAMES = ["TV", "SPA", "COL", "EXP", "CONT", "DET"]
EXPERIMENTS_ROOT = Path(__file__).resolve().parent / "experiments"
DEFAULT_LOG_DIR = (Path(__file__).resolve().parent /
                   "experiments/exdark/pareto/enhancement/losses")


def plot_losses(frame, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [name for name in LOSS_NAMES
             if any(f"{split}_{name}" in frame for split in ("val", "test"))]
    splits = [s for s in ("val", "test") if all(f"{s}_{n}" in frame for n in names)]
    if not splits:
        print("No validation or test loss columns were found.")
        return
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.4 * len(names)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    x = np.arange(1, len(frame) + 1)
    for ax, name in zip(axes, names):
        for split in splits:
            ax.plot(x, frame[f"{split}_{name}"], "-o", label=split.title())
        ax.set_ylabel(f"L_{name}")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_title("Validation and test losses")
    axes[0].legend()
    axes[-1].set_xlabel("Logged epoch or Pareto point")
    fig.tight_layout()
    fig.savefig(output_dir / "validation_test_losses.png", dpi=300)
    plt.close(fig)


def plot_pareto_points(frame, output_dir):
    """Plot one final objective/preference vector for each Pareto solution."""
    names = [name for name in LOSS_NAMES if f"loss_{name}" in frame]
    loss_columns = [f"loss_{name}" for name in names]
    if not loss_columns:
        print("No final solution objective columns were found.")
        return
    colors = plt.cm.Set1.colors
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    frame = frame.reset_index(drop=True)
    x = np.arange(1, len(frame) + 1)
    for j, name in enumerate(names):
        ax1.plot(x, frame[f"loss_{name}"], "-o", color=colors[j % len(colors)],
                 linewidth=0.9, label=f"L_{name}")
    def read_preference(value):
        # P0 is the initial point and has no preference vector.
        if pd.isna(value) or value == "":
            return [np.nan] * len(names)
        values = list(json.loads(value))
        return (values + [np.nan] * len(names))[:len(names)]

    preference = np.vstack(frame["preference"].map(read_preference))
    for j, name in enumerate(names):
        ax2.plot(x, preference[:, j], color=colors[j % len(colors)],
                 label=fr"$\pi_{{{name}}}$")
    ax1.set_ylabel("Objectives")
    ax2.set_ylabel("Preference")
    ax2.set_xlabel("Pareto point n")
    ax1.legend(ncol=2, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax2.legend(ncol=2, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    for ax in (ax1, ax2):
        ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_dir / "pareto_points.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_individual_objectives(frame, output_dir):
    """Put each objective in a column with its preference below it."""
    names = [name for name in LOSS_NAMES if f"loss_{name}" in frame]
    if not names:
        return

    def read_preference(value):
        if pd.isna(value) or value == "":
            return [np.nan] * len(names)
        values = list(json.loads(value))
        return (values + [np.nan] * len(names))[:len(names)]

    preference = np.vstack(frame["preference"].map(read_preference))
    x = np.arange(1, len(frame) + 1)
    colors = plt.cm.Set1.colors
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 6),
                             sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for j, name in enumerate(names):
        color = colors[j % len(colors)]
        axes[0, j].plot(x, frame[f"loss_{name}"], "-o", color=color, linewidth=0.9)
        axes[1, j].plot(x, preference[:, j], "-", color=color, linewidth=0.9)
        axes[0, j].set_title(f"L_{name}")
        axes[0, j].set_ylabel("Objective")
        axes[1, j].set_ylabel("Preference")
        axes[1, j].set_xlabel("Pareto point n")
        axes[0, j].grid(True, linestyle="--", alpha=0.4)
        axes[1, j].grid(True, linestyle="--", alpha=0.4)
    fig.suptitle("Individual objectives and corresponding preferences")
    fig.tight_layout()
    fig.savefig(output_dir / "individual_objectives_preferences.png", dpi=300)
    plt.close(fig)


def load_cross_dataset_results(experiments_root):
    """Collect final test losses and recorded enhancement-training times."""
    loss_rows = []
    time_rows = []
    for dataset_dir in sorted(path for path in experiments_root.iterdir()
                              if path.is_dir()):
        dataset = dataset_dir.name
        pareto_dir = dataset_dir / "pareto/enhancement/losses"
        exposure_dir = dataset_dir / "exposure/enhancement"
        solutions_path = pareto_dir / "solutions.csv"
        exposure_path = exposure_dir / "exposure_losses.csv"
        if solutions_path.is_file():
            solutions = pd.read_csv(solutions_path)
            if "test_total" in solutions:
                for _, row in solutions.iterrows():
                    loss_rows.append({"dataset": dataset, "method": "Pareto",
                                      "setting": row.get("solution", ""),
                                      "test_loss": row["test_total"]})
        if exposure_path.is_file():
            exposure = pd.read_csv(exposure_path)
            required = {"exposure", "epoch", "test_loss"}
            if required.issubset(exposure.columns):
                final = exposure.loc[exposure.groupby("exposure")["epoch"].idxmax()]
                for _, row in final.iterrows():
                    loss_rows.append({"dataset": dataset, "method": "Exposure",
                                      "setting": f"E={row['exposure']:g}",
                                      "test_loss": row["test_loss"]})
        time_specs = [
            ("Pareto", pareto_dir / "training_time.json", "training_seconds"),
            ("Exposure", exposure_dir / "training_time.json",
             "exposure_training_seconds"),
        ]
        for method, path, key in time_specs:
            if path.is_file():
                with path.open() as handle:
                    payload = json.load(handle)
                if key in payload and payload.get("valid_for_comparison", True):
                    time_rows.append({"dataset": dataset, "method": method,
                                      "hours": float(payload[key]) / 3600})
                elif key in payload:
                    print(f"Skipping contaminated timing: {dataset} {method} "
                          f"({payload.get('timing_note', 'marked invalid')})")
    return pd.DataFrame(loss_rows), pd.DataFrame(time_rows)


def plot_cross_dataset_comparison(experiments_root, output_dir):
    """Make simple paper-ready loss and computational-time comparisons."""
    losses, times = load_cross_dataset_results(experiments_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not losses.empty:
        losses.to_csv(output_dir / "pareto_exposure_test_losses.csv", index=False)
        datasets = list(dict.fromkeys(losses["dataset"]))
        fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4),
                                 squeeze=False)
        colors = {"Pareto": "#4472C4", "Exposure": "#ED7D31"}
        for ax, dataset in zip(axes[0], datasets):
            subset = losses[losses["dataset"] == dataset]
            for method, offset in (("Pareto", -0.12), ("Exposure", 0.12)):
                values = subset.loc[subset["method"] == method, "test_loss"].to_numpy()
                if len(values):
                    x = np.full(len(values), 0.5 + offset)
                    ax.scatter(x, values, label=method, color=colors[method], s=45)
                    ax.hlines(values.mean(), x.min() - .06, x.max() + .06,
                              color=colors[method], linewidth=3)
            ax.set_title(dataset.replace("_", " ").title())
            ax.set_xticks([])
            ax.set_ylabel("Final test total loss")
            ax.grid(axis="y", linestyle="--", alpha=.35)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2)
        fig.tight_layout(rect=(0, 0, 1, .90))
        fig.savefig(output_dir / "pareto_exposure_test_losses.png", dpi=300)
        plt.close(fig)
    if not times.empty:
        table = times.pivot(index="dataset", columns="method", values="hours")
        table = table.dropna(subset=["Pareto", "Exposure"])
        if table.empty:
            print("No datasets have a complete valid Pareto/Exposure timing pair.")
            return
        (table.reset_index().melt(id_vars="dataset", value_name="hours")
         .to_csv(output_dir / "pareto_exposure_training_time.csv", index=False))
        ax = table.plot(kind="bar", color=["#ED7D31", "#4472C4"], figsize=(8, 4.5))
        ax.set_xlabel("Dataset")
        ax.set_ylabel("Recorded wall-clock training time (hours)")
        ax.set_xticklabels([name.replace("_", " ").title() for name in table.index],
                           rotation=0)
        ax.grid(axis="y", linestyle="--", alpha=.35)
        ax.legend(title=None)
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / "pareto_exposure_training_time.png", dpi=300)
        plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--experiments-root", type=Path, default=EXPERIMENTS_ROOT)
    parser.add_argument("--comparison-output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.loss_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = args.loss_dir / "epoch_losses.csv"
    if not path.exists() or not path.stat().st_size:
        print(f"Missing loss log: {path}")
        return
    frame = pd.read_csv(path)
    plot_losses(frame, output_dir)
    solution_path = args.loss_dir / "solutions.csv"
    if solution_path.exists() and solution_path.stat().st_size:
        solutions = pd.read_csv(solution_path)
        plot_pareto_points(solutions, output_dir)
        plot_individual_objectives(solutions, output_dir)
    else:
        print(f"Missing final solution log: {solution_path}")
    test_only = args.loss_dir / "test_only.csv"
    if test_only.exists() and test_only.stat().st_size:
        plot_losses(pd.read_csv(test_only), output_dir / "test_only")
    comparison_output = (args.comparison_output_dir or
                         args.experiments_root / "comparison_plots")
    plot_cross_dataset_comparison(args.experiments_root, comparison_output)
    print(f"Saved Pareto plots to {output_dir}")
    print(f"Saved cross-dataset comparisons to {comparison_output}")


if __name__ == "__main__":
    main()
