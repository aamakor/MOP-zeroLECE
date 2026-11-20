"""Run seeded Raw, Raw+Pareto, and Raw+Exposure RT-DETR experiments."""

import argparse
import subprocess
import sys
from pathlib import Path

from detector_backend import architecture_root


ROOT = Path(__file__).resolve().parent


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True)
    parser.add_argument("--exposure-root", type=Path, required=True)
    parser.add_argument("--architecture", choices=("rtdetr_l", "rtdetr_x"),
                        default="rtdetr_l")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable AMP consistently for every detector training run.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50])
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-wbf", action="store_true")
    parser.add_argument("--skip-summaries", action="store_true")
    parser.add_argument("--run-exclusive-diagnostic", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume partial training and reuse completed stages.")
    args = parser.parse_args()

    detector_name = args.architecture
    pareto_detector = args.pareto_root / detector_name
    exposure_detector = args.exposure_root / detector_name
    dataset_experiment = args.pareto_root.parent
    summary_dir = dataset_experiment / detector_name / "seed_summary"

    if not args.skip_training:
        command = [
            sys.executable, str(ROOT / "yolo_seed_runs.py"),
            "--architecture", args.architecture,
            "--seeds", *map(str, args.seeds),
            "--dataset-root", str(args.dataset_root),
            "--pareto-root", str(args.pareto_root),
            "--exposure-root", str(args.exposure_root),
            "--sampling", args.sampling,
            "--epochs", str(args.epochs),
            "--batch", str(args.batch),
            "--imgsz", str(args.imgsz),
            "--workers", str(args.workers),
            "--device", str(args.device),
            "--analyze", "both", "--test-views", "both",
            "--confidences", *map(str, args.confidences),
        ]
        if args.model is not None:
            command += ["--model", str(args.model)]
        if args.no_amp:
            command += ["--no-amp"]
        if args.resume:
            command += ["--resume"]
        run(command)

    if not args.skip_wbf:
        for seed in args.seeds:
            jobs = (
                (args.pareto_root, "raw", "raw"),
                (args.pareto_root, "raw_enhanced", "both"),
                (args.exposure_root, "raw_enhanced", "both"),
            )
            for experiment, detector, mode in jobs:
                detector_dir = ("raw_only" if detector == "raw" else
                                f"raw_enhanced/{args.sampling}")
                output = (architecture_root(experiment, args.architecture) /
                          "wbf/seeds" / f"seed_{seed}" / detector_dir / mode /
                          "wbf_metrics.json")
                if args.resume and output.is_file():
                    print(f"Reusing completed WBF result: {output}")
                    continue
                command = [
                    sys.executable, str(ROOT / "wbf_ensemble.py"),
                    "--architecture", args.architecture,
                    "--data-root", str(experiment / "yolo"),
                    "--dataset-root", str(args.dataset_root),
                    "--detector", detector,
                    "--seed", str(seed), "--mode", mode,
                ]
                if detector == "raw_enhanced":
                    command += ["--sampling", args.sampling]
                run(command)

    if not args.skip_summaries:
        run([
            sys.executable, str(ROOT / "summarize_seed_complementarity.py"),
            "--seeds", *map(str, args.seeds),
            "--confidences", *map(str, args.confidences),
            "--sampling", args.sampling,
            "--pareto-root", str(pareto_detector),
            "--exposure-root", str(exposure_detector),
            "--output-dir", str(summary_dir),
        ])
        if args.run_exclusive_diagnostic:
            run([
                sys.executable, str(ROOT / "compare_exclusive_detection_quality.py"),
                "--architecture", args.architecture,
                "--seeds", *map(str, args.seeds),
                "--confidence", "0.25", "--iou", "0.50",
                "--sampling", args.sampling,
                "--imgsz", str(args.imgsz), "--device", str(args.device),
                "--dataset-root", str(args.dataset_root),
                "--pareto-root", str(args.pareto_root),
                "--exposure-root", str(args.exposure_root),
                "--output-dir", str(summary_dir),
            ])
        run([
            sys.executable, str(ROOT / "summarize_seed_wbf.py"),
            "--seeds", *map(str, args.seeds),
            "--sampling", args.sampling,
            "--raw-mode", "raw", "--multi-view-mode", "both",
            "--pareto-root", str(pareto_detector),
            "--exposure-root", str(exposure_detector),
            "--output-dir", str(summary_dir),
        ])
        run([
            sys.executable, str(ROOT / "quantify_seed_wbf_gap.py"),
            "--seeds", *map(str, args.seeds),
            "--confidence", "0.25", "--iou", "0.50",
            "--sampling", args.sampling,
            "--dataset-root", str(args.dataset_root),
            "--pareto-root", str(pareto_detector),
            "--exposure-root", str(exposure_detector),
            "--output-dir", str(summary_dir),
        ])


if __name__ == "__main__":
    main()
