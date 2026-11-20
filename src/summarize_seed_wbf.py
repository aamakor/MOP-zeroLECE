"""Summarize WBF metrics across YOLO training seeds."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent


def metric_path(experiment, seed, detector, sampling, mode):
    folder = experiment / "wbf" / "seeds" / f"seed_{seed}" / detector
    if detector == "raw_enhanced":
        folder /= sampling
    return folder / mode / "wbf_metrics.json"


def raw_direct_metric_path(experiment, seed):
    """Canonical direct-Raw control generated with wbf_ensemble --raw-direct."""
    return experiment / "raw_direct_control" / f"seed_{seed}" / "wbf_metrics.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pareto-root", type=Path,
                        default=ROOT / "experiments/exdark/pareto")
    parser.add_argument("--exposure-root", type=Path,
                        default=ROOT / "experiments/exdark/exposure")
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--raw-mode", choices=("raw", "enhanced", "both"), default="raw")
    parser.add_argument("--multi-view-mode", choices=("raw", "enhanced", "both"),
                        default="both")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments/exdark/seed_summary")
    parser.add_argument(
        "--require-raw-direct", action="store_true",
        help="Require direct Raw metrics and reject the legacy single-view WBF baseline.",
    )
    args = parser.parse_args()

    conditions = {
        "Raw": (args.pareto_root, "raw_only", args.raw_mode),
        "Raw+Pareto": (args.pareto_root, "raw_enhanced", args.multi_view_mode),
        "Raw+Exposure": (args.exposure_root, "raw_enhanced", args.multi_view_mode),
    }
    rows = []
    for condition, (experiment, detector, mode) in conditions.items():
        for seed in args.seeds:
            direct_path = raw_direct_metric_path(experiment, seed)
            if condition == "Raw" and direct_path.is_file():
                path = direct_path
            elif condition == "Raw" and args.require_raw_direct:
                raise FileNotFoundError(
                    f"Missing direct Raw metrics for seed {seed}: {direct_path}. "
                    "Run wbf_ensemble.py with --mode raw --raw-direct."
                )
            else:
                path = metric_path(experiment, seed, detector, args.sampling, mode)
            if not path.is_file():
                raise FileNotFoundError(f"Missing WBF metrics for {condition}, seed {seed}: {path}")
            report = json.loads(path.read_text())
            fusion = report.get("fusion")
            if fusion is None:
                # Reports written before the fusion field was added always used WBF.
                fusion = "WBF"
            else:
                fusion = "none (direct Raw)" if fusion == "none" else fusion.upper()
            rows.append({"condition": condition, "seed": seed, "mode": mode,
                         "fusion": fusion,
                         "mAP50": float(report["mAP50"]),
                         "mAP50_95": float(report["mAP50_95"]),
                         "metrics_file": str(path)})

    summary = []
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        map50 = [row["mAP50"] for row in selected]
        map_all = [row["mAP50_95"] for row in selected]
        fusions = {row["fusion"] for row in selected}
        if len(fusions) != 1:
            raise ValueError(f"Mixed evaluation modes for {condition}: {sorted(fusions)}")
        summary.append({
            "condition": condition,
            "fusion": next(iter(fusions)),
            "seeds": ",".join(map(str, args.seeds)),
            "runs": len(selected),
            "mAP50_mean": mean(map50),
            "mAP50_std": stdev(map50) if len(map50) > 1 else 0.0,
            "mAP50_mean_std": f"{mean(map50):.5f} ± {stdev(map50) if len(map50) > 1 else 0.0:.5f}",
            "mAP50_95_mean": mean(map_all),
            "mAP50_95_std": stdev(map_all) if len(map_all) > 1 else 0.0,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("seed_wbf_runs.csv", rows), ("seed_wbf_summary.csv", summary)):
        with (args.output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (args.output_dir / "seed_wbf_summary.json").write_text(json.dumps(summary, indent=2))

    for row in summary:
        print(f"{row['condition']}: mAP50 = {row['mAP50_mean_std']}")
    print(f"Saved seed summary to {args.output_dir}")


if __name__ == "__main__":
    main()
