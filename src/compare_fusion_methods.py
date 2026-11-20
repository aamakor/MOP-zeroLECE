"""Compare direct Raw, NMS, Soft-NMS, and WBF on shared-detector validation data."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

from detector_backend import ARCHITECTURES, architecture_root, run_name


ROOT = Path(__file__).resolve().parent


def run(command):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--fusion", choices=("wbf", "nms", "soft_nms"), nargs="+",
                        default=["wbf", "nms", "soft_nms"])
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    dataset_root = ROOT / "datasets" / args.dataset
    experiment = ROOT / "experiments" / args.dataset
    shared = architecture_root(experiment / "shared", args.architecture)
    output_root = shared / "fusion_comparison" / args.split
    rows = []

    jobs = [("Pareto", experiment / "pareto/yolo"),
            ("Exposure", experiment / "exposure/yolo")]
    for seed in args.seeds:
        checkpoint = (shared / "yolo/training/seeds" / f"seed_{seed}" /
                      "raw_pareto_exposure/balanced_families" /
                      run_name(args.architecture) / "weights/best.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing shared-detector checkpoint: {checkpoint}")

        raw_output = output_root / f"seed_{seed}" / "Raw/direct"
        raw_metrics = raw_output / "wbf_metrics.json"
        if not (args.skip_existing and raw_metrics.is_file()):
            run([sys.executable, ROOT / "wbf_ensemble.py",
                 "--dataset-root", dataset_root, "--data-root", jobs[0][1],
                 "--architecture", args.architecture, "--model-path", checkpoint,
                 "--mode", "raw", "--raw-direct", "--split", args.split,
                 "--seed", seed, "--conf", args.conf, "--imgsz", args.imgsz,
                 "--output-dir", raw_output])
        report = json.loads(raw_metrics.read_text())
        rows.append({"dataset": args.dataset, "architecture": args.architecture,
                     "seed": seed, "group": "Raw", "fusion": "direct",
                     "mAP50": report["mAP50"], "mAP50_95": report["mAP50_95"]})

        for group, data_root in jobs:
            for fusion in args.fusion:
                output = output_root / f"seed_{seed}" / group / fusion
                metrics = output / "wbf_metrics.json"
                if not (args.skip_existing and metrics.is_file()):
                    run([sys.executable, ROOT / "wbf_ensemble.py",
                         "--dataset-root", dataset_root, "--data-root", data_root,
                         "--architecture", args.architecture,
                         "--model-path", checkpoint, "--mode", "both",
                         "--split", args.split, "--fusion", fusion,
                         "--seed", seed, "--conf", args.conf,
                         "--skip-box-thr", args.score_threshold,
                         "--iou", args.iou, "--imgsz", args.imgsz,
                         "--output-dir", output])
                report = json.loads(metrics.read_text())
                rows.append({"dataset": args.dataset, "architecture": args.architecture,
                             "seed": seed, "group": group, "fusion": fusion,
                             "mAP50": report["mAP50"],
                             "mAP50_95": report["mAP50_95"]})

    output_root.mkdir(parents=True, exist_ok=True)
    runs_path = output_root / "fusion_comparison_runs.csv"
    with runs_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    summary = []
    keys = list(dict.fromkeys((row["group"], row["fusion"]) for row in rows))
    for group, fusion in keys:
        selected = [row for row in rows
                    if row["group"] == group and row["fusion"] == fusion]
        record = {"dataset": args.dataset, "architecture": args.architecture,
                  "split": args.split, "group": group, "fusion": fusion,
                  "runs": len(selected)}
        for metric in ("mAP50", "mAP50_95"):
            values = [float(row[metric]) for row in selected]
            record[f"{metric}_mean"] = statistics.mean(values)
            record[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary.append(record)
    summary_path = output_root / "fusion_comparison_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    print(f"Saved {runs_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
