"""Validation-only sensitivity sweep for equal-weight WBF parameters."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

from detector_backend import ARCHITECTURES, architecture_root, run_name


ROOT = Path(__file__).resolve().parent


def token(value):
    return f"{value:g}".replace("-", "m").replace(".", "p")


def run(command):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run([str(item) for item in command], check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="exdark")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--iou-values", type=float, nargs="+",
                        default=[0.45, 0.50, 0.55, 0.60, 0.65])
    parser.add_argument("--score-thresholds", type=float, nargs="+",
                        default=[0.001, 0.01, 0.05, 0.10])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    dataset_root = ROOT / "datasets" / args.dataset
    experiment = ROOT / "experiments" / args.dataset
    shared = architecture_root(experiment / "shared", args.architecture)
    output_root = shared / "fusion_sweep" / args.split
    groups = [("Pareto", experiment / "pareto/yolo"),
              ("Exposure", experiment / "exposure/yolo")]
    rows = []

    for iou in args.iou_values:
        for score in args.score_thresholds:
            setting = output_root / f"iou_{token(iou)}" / f"score_{token(score)}"
            for seed in args.seeds:
                checkpoint = (shared / "yolo/training/seeds" / f"seed_{seed}" /
                              "raw_pareto_exposure/balanced_families" /
                              run_name(args.architecture) / "weights/best.pt")
                if not checkpoint.is_file():
                    raise FileNotFoundError(
                        f"Missing shared-detector checkpoint: {checkpoint}")
                for group, data_root in groups:
                    output = setting / f"seed_{seed}" / group / "wbf"
                    metrics = output / "wbf_metrics.json"
                    # Reuse the already completed standard comparison for the
                    # default WBF setting instead of repeating inference.
                    default_metrics = (shared / "fusion_comparison" / args.split /
                                       f"seed_{seed}" / group / "wbf" /
                                       "wbf_metrics.json")
                    reuse_default = (abs(iou - 0.55) < 1e-12 and
                                     abs(score - 0.001) < 1e-12 and
                                     default_metrics.is_file())
                    if reuse_default:
                        metrics = default_metrics
                    if not reuse_default and not (args.skip_existing and metrics.is_file()):
                        run([
                            sys.executable, ROOT / "wbf_ensemble.py",
                            "--dataset-root", dataset_root,
                            "--data-root", data_root,
                            "--architecture", args.architecture,
                            "--model-path", checkpoint,
                            "--mode", "both", "--split", args.split,
                            "--fusion", "wbf", "--seed", seed,
                            "--conf", args.conf, "--skip-box-thr", score,
                            "--iou", iou, "--imgsz", args.imgsz,
                            "--output-dir", output,
                        ])
                    report = json.loads(metrics.read_text())
                    rows.append({
                        "dataset": args.dataset,
                        "architecture": args.architecture,
                        "split": args.split,
                        "group": group,
                        "seed": seed,
                        "iou": iou,
                        "score_threshold": score,
                        "mAP50": report["mAP50"],
                        "mAP50_95": report["mAP50_95"],
                    })

    output_root.mkdir(parents=True, exist_ok=True)
    runs_path = output_root / "wbf_sweep_runs.csv"
    with runs_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    settings = sorted({(row["group"], row["iou"], row["score_threshold"])
                       for row in rows})
    for group, iou, score in settings:
        selected = [row for row in rows
                    if row["group"] == group and row["iou"] == iou
                    and row["score_threshold"] == score]
        record = {
            "dataset": args.dataset,
            "architecture": args.architecture,
            "split": args.split,
            "group": group,
            "iou": iou,
            "score_threshold": score,
            "runs": len(selected),
        }
        for metric in ("mAP50", "mAP50_95"):
            values = [float(row[metric]) for row in selected]
            record[f"{metric}_mean"] = statistics.mean(values)
            record[f"{metric}_std"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0)
        summary.append(record)

    summary_path = output_root / "wbf_sweep_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    for group in ("Pareto", "Exposure"):
        candidates = [row for row in summary if row["group"] == group]
        best = max(candidates, key=lambda row: (row["mAP50_95_mean"],
                                                row["mAP50_mean"]))
        print(f"Best {group} by validation mAP50-95: "
              f"IoU={best['iou']:g}, score={best['score_threshold']:g}, "
              f"mAP50-95={best['mAP50_95_mean']:.6f}, "
              f"mAP50={best['mAP50_mean']:.6f}")
    print(f"Saved {runs_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
