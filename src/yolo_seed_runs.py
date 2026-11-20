"""Train raw, raw+Pareto, and raw+exposure YOLO detectors for several seeds."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
from detector_backend import (ARCHITECTURES, architecture_root, run_name,
                              training_root)


def run(command):
    print("\n$", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets/exdark")
    parser.add_argument("--pareto-root", type=Path, default=ROOT / "experiments/exdark/pareto")
    parser.add_argument("--exposure-root", type=Path, default=ROOT / "experiments/exdark/exposure")
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--analyze", choices=("none", "raw", "enhanced", "both"),
                        default="none")
    parser.add_argument("--test-views", choices=("raw", "enhanced", "both", "all"),
                        default="raw")
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50])
    parser.add_argument("--resume", action="store_true",
                        help="Skip completed conditions and resume partial training from last.pt.")
    args = parser.parse_args()

    conditions = [
        ("raw", args.pareto_root, "raw", "raw"),
        ("raw+Pareto", args.pareto_root, "raw_enhanced", "raw_enhanced"),
        ("raw+Exposure", args.exposure_root, "raw_enhanced", "raw_enhanced"),
    ]
    for seed in args.seeds:
        for label, experiment_root, training, detector in conditions:
            print(f"\n=== {label}, seed={seed} ===")
            training_name = ("raw_only" if training == "raw" else
                             f"raw_enhanced/{args.sampling}")
            run_dir = (training_root(experiment_root, args.architecture) /
                       "seeds" / f"seed_{seed}" / training_name /
                       run_name(args.architecture))
            results_csv = run_dir / "results.csv"
            last_checkpoint = run_dir / "weights/last.pt"
            completed_training = False
            if results_csv.is_file() and (run_dir / "weights/best.pt").is_file():
                results = pd.read_csv(results_csv)
                if not results.empty:
                    completed_training = int(float(results.iloc[-1, 0])) >= args.epochs

            analysis_name = ("raw_only" if detector == "raw" else
                             f"raw_enhanced/{args.sampling}")
            analysis_root = (architecture_root(experiment_root, args.architecture) /
                             "complementarity/seeds" / f"seed_{seed}" /
                             analysis_name / args.test_views)
            completed_analysis = all(
                all((analysis_root /
                     f"conf_{confidence:.2f}".replace(".", "p") / filename).is_file()
                    for filename in ("individual_view_metrics.csv",
                                     "pairwise_detection_overlap.csv",
                                     "per_object_complementarity.csv"))
                for confidence in args.confidences
            ) if args.analyze != "none" else True

            if args.resume and completed_training and completed_analysis:
                print(f"Reusing completed {label}, seed={seed}")
                continue
            command = [sys.executable, str(ROOT / "main_yolo.py"),
                 "--skip-enhancement", "--seeded-output", "--seed", str(seed),
                 "--architecture", args.architecture,
                 "--train", ("none" if args.resume and completed_training else training),
                 "--detector", detector,
                 "--sampling", args.sampling, "--epochs", str(args.epochs),
                 "--batch", str(args.batch), "--imgsz", str(args.imgsz),
                 "--workers", str(args.workers), "--device", str(args.device),
                 "--analyze", args.analyze, "--test-views", args.test_views,
                 "--confidences", *map(str, args.confidences),
                 "--data-root", str(experiment_root / "yolo"),
                 "--results-root", str(experiment_root),
                 "--dataset-root", str(args.dataset_root)]
            if args.no_amp:
                command += ["--no-amp"]
            if args.resume and not completed_training and last_checkpoint.is_file():
                command += ["--resume-checkpoint", str(last_checkpoint)]
            if args.model is not None:
                command += ["--model", str(args.model)]
            run(command)


if __name__ == "__main__":
    main()
