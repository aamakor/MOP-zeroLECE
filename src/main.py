"""Run the enhancement, YOLO, Pareto, and object-property pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "datasets" / "exdark"
PARETO_ROOT = ROOT / "experiments" / "exdark" / "pareto"


def run(command):
    print("\n$", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-enhancement", action="store_true")
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--train", choices=("none", "raw", "raw_enhanced", "both"), default="raw")
    parser.add_argument("--detector", choices=("raw", "raw_enhanced", "both"), default=None)
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--test-views", choices=("raw", "enhanced", "both", "all"), default="both")
    parser.add_argument("--analyze", choices=("none", "raw", "enhanced", "both",
                                               "with_raw", "without_raw"), default="both")
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50],
                        help="Recovery confidence thresholds; IoU remains 0.50.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--experiment-root", type=Path, default=PARETO_ROOT)
    parser.add_argument("--detector-checkpoint", type=Path, default=None,
                        help="Raw-only YOLO11n checkpoint used as the sixth objective.")
    parser.add_argument("--det-weight", type=float, default=1.0)
    args, remaining = parser.parse_known_args()
    analysis_mode = "none" if args.skip_analysis else args.analyze
    detector = args.detector or (args.train if args.train != "none" else "raw")
    detector_checkpoint = args.detector_checkpoint or (
        args.experiment_root.parent / "raw_detector/yolo/training/raw_only/yolo11/weights/best.pt")

    if not args.skip_enhancement:
        enhancement_root = args.dataset_root / "enhancement_cache"
        cache_manifest = enhancement_root / "cache_manifest.json"
        if not cache_manifest.is_file():
            enhancement_root = args.dataset_root / "images"
        else:
            print(f"Using lossless enhancement cache: {enhancement_root}")
        run([sys.executable, str(ROOT / "enhancement_main.py"),
             "--data_dir", str(enhancement_root / "train"),
             "--test_data_dir", str(enhancement_root / "test"),
             "--dataset-root", str(args.dataset_root),
             "--detector-checkpoint", str(detector_checkpoint),
             "--det-weight", str(args.det_weight),
             "--gpu", str(args.device),
             "--snapshot_dir", str(args.experiment_root / "enhancement" / "checkpoints"),
             "--loss_dir", str(args.experiment_root / "enhancement" / "losses"), *remaining])

    if not args.skip_yolo:
        run([sys.executable, str(ROOT / "main_yolo.py"),
             "--skip-enhancement", "--train", args.train,
             "--analyze", analysis_mode, "--test-views", args.test_views,
             "--sampling", args.sampling, "--detector", detector,
             "--epochs", str(args.epochs),
             "--confidences", *map(str, args.confidences),
             "--device", args.device,
             "--data-root", str(args.experiment_root / "yolo"),
             "--results-root", str(args.experiment_root),
             "--dataset-root", str(args.dataset_root),
             "--snapshot-dir", str(args.experiment_root / "enhancement/checkpoints")])
    elif not args.skip_analysis and args.analyze != "none":
        # Prepare missing YOLO data, but do not train or analyse in this step.
        run([sys.executable, str(ROOT / "main_yolo.py"),
             "--skip-enhancement", "--train", "none", "--analyze", analysis_mode,
             "--test-views", args.test_views, "--sampling", args.sampling,
             "--detector", detector,
             "--confidences", *map(str, args.confidences),
             "--data-root", str(args.experiment_root / "yolo"),
             "--results-root", str(args.experiment_root),
             "--dataset-root", str(args.dataset_root),
             "--snapshot-dir", str(args.experiment_root / "enhancement/checkpoints")])

    if not args.skip_check:
        model_names = ["raw_only", f"raw_enhanced/{args.sampling}"] if detector == "both" else (
            [f"raw_enhanced/{args.sampling}"] if detector == "raw_enhanced" else ["raw_only"])
        for model_name in model_names:
            for confidence in args.confidences:
                label = f"conf_{confidence:.2f}".replace(".", "p")
                result_dir = args.experiment_root / "complementarity" / model_name / "both" / label
                if (result_dir / "per_object_complementarity.csv").is_file():
                    run([sys.executable, str(ROOT / "check.py"), "--results-dir", str(result_dir)])


if __name__ == "__main__":
    main()
