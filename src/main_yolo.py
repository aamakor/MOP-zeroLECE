"""Prepare, train, and analyse the YOLO experiment in one traceable command."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import re
from pathlib import Path
from dataset_config import load_classes
from detector_backend import (ARCHITECTURES, architecture_root, load_detector,
                              model_source, run_name, training_root)


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "exdark"
PARETO_ROOT = PROJECT_ROOT / "experiments" / "exdark" / "pareto"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def run(command):
    print("\n$", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=PROJECT_ROOT.parent)


def check_yolo_data(data_root):
    required = [data_root / "exdark_raw.yaml"]
    required += sorted(data_root.glob("exdark_enhanced_*.yaml"))
    if not required:
        raise FileNotFoundError("No YOLO YAML files were created.")
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing YOLO YAML files: {missing}")
    if not (data_root / "raw/images/test").is_dir():
        raise FileNotFoundError("raw/images/test was not created.")
    print("YOLO YAML files:")
    for path in required:
        print(f"  {path}")


def yolo_data_ready(data_root):
    return ((data_root / "raw/images/test").is_dir() and
            (data_root / "exdark_raw.yaml").is_file() and
            any((data_root / "enhanced").glob("yolo_enhanced_*/images/test")))


def enhanced_image(folder, raw_image, index):
    suffix = "_init" if index == 0 else "_corr"
    for extension in [raw_image.suffix, *sorted(IMAGE_EXTS - {raw_image.suffix})]:
        candidate = folder / raw_image.parent.name / f"{raw_image.stem}{suffix}{extension}"
        if candidate.exists():
            return candidate
    return None


def replace_link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        temporary.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def prepare_mixed_data(data_root, strategy, seed, class_names):
    """Create one stable slot per raw image and return an epoch view switcher."""
    raw_root = data_root / "raw"
    enhanced_roots = sorted(
        (path for path in (data_root / "enhanced").glob("yolo_enhanced_*") if path.is_dir()),
        key=lambda path: int(path.name.rsplit("_", 1)[1]))
    views = [raw_root / "images/train"] + [path / "images/train" for path in enhanced_roots]
    mixed_root = data_root / "mixed" / strategy
    slots = []
    for raw_image in sorted((raw_root / "images/train").rglob("*")):
        if not raw_image.is_file() or raw_image.suffix not in IMAGE_EXTS:
            continue
        candidates = [raw_image]
        for index, folder in enumerate(views[1:]):
            candidate = enhanced_image(folder, raw_image, index)
            if candidate is None:
                raise FileNotFoundError(f"Missing enhanced training image for {raw_image}: view {index}")
            candidates.append(candidate)
        destination = mixed_root / "images/train" / raw_image.parent.name / raw_image.name
        label = raw_root / "labels/train" / raw_image.parent.name / f"{raw_image.stem}.txt"
        label_destination = mixed_root / "labels/train" / raw_image.parent.name / f"{raw_image.stem}.txt"
        replace_link(label, label_destination)
        slots.append((destination, candidates))
    if not slots:
        raise FileNotFoundError("No raw YOLO training images were found.")

    schedules = []
    for position in range(len(slots)):
        schedule = list(range(len(views)))
        random.Random(seed + position).shuffle(schedule)
        schedules.append(schedule)

    def select_epoch(epoch):
        rng = random.Random(seed + epoch)
        if strategy == "balanced_random":
            choices = [i % len(views) for i in range(len(slots))]
            rng.shuffle(choices)
        for position, (destination, candidates) in enumerate(slots):
            if strategy == "balanced_schedule":
                choice = schedules[position][epoch % len(views)]
            else:
                choice = choices[position]
            replace_link(candidates[choice], destination)

    select_epoch(0)
    yaml_path = data_root / f"exdark_raw_enhanced_{strategy}.yaml"
    yaml_path.write_text(
        f"path: {mixed_root.resolve()}\n"
        "train: images/train\n"
        f"val: {(raw_root / 'images/val').resolve()}\n"
        f"test: {(raw_root / 'images/test').resolve()}\n"
        "names:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(class_names)) + "\n")
    (mixed_root / "sampling.json").write_text(json.dumps({
        "strategy": strategy, "seed": seed, "views": len(views), "samples_per_epoch": len(slots)
    }, indent=2))
    return yaml_path, select_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", choices=("none", "raw", "raw_enhanced", "both"), default="raw",
                        help="Train raw-only, raw+enhanced, both detectors, or none.")
    parser.add_argument("--detector", choices=("raw", "raw_enhanced", "both"), default=None,
                        help="Detector(s) to evaluate; defaults to the training choice or raw.")
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--test-views", choices=("raw", "enhanced", "both", "all"), default="both")
    parser.add_argument("--analyze", choices=("none", "raw", "enhanced", "both",
                                               "with_raw", "without_raw"), default="both",
                        help="Test views; with_raw/without_raw are legacy aliases.")
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50],
                        help="Recovery confidence thresholds; IoU remains 0.50.")
    parser.add_argument("--skip-enhancement", action="store_true",
                        help="Reuse existing raw/enhanced YOLO datasets.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable automatic mixed precision for numerically unstable runs.")
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--seeded-output", action="store_true",
                        help="Store training and analysis below seeds/seed_<seed>.")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--model", type=Path, default=None,
                        help="Initial weights; defaults to the architecture's pretrained model.")
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Resume one YOLO run from its last.pt checkpoint.")
    parser.add_argument("--data-root", type=Path, default=PARETO_ROOT / "yolo")
    parser.add_argument("--results-root", type=Path, default=PARETO_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--snapshot-dir", type=Path,
                        default=PARETO_ROOT / "enhancement/checkpoints")
    args = parser.parse_args()
    class_names = load_classes(args.dataset_root)
    seed_folder = Path("seeds") / f"seed_{args.seed}" if args.seeded_output else Path()
    detector_root = architecture_root(args.results_root, args.architecture)
    detector_training_root = training_root(args.results_root, args.architecture)
    detector_run_name = run_name(args.architecture)
    initial_model = model_source(args.architecture, args.model, PROJECT_ROOT)

    # --skip-enhancement reuses an existing export. If only the export is
    # missing, create it automatically from the saved enhancement checkpoints.
    if not args.skip_enhancement or not yolo_data_ready(args.data_root):
        run([sys.executable, str(PROJECT_ROOT / "extract_enhanced.py"),
             "--train-root", str(args.dataset_root / "images" / "train"),
             "--test-root", str(args.dataset_root / "images" / "test"),
             "--annotation-root", str(args.dataset_root / "Groundtruth"),
             "--dataset-root", str(args.dataset_root),
             "--snapshot-dir", str(args.snapshot_dir),
             "--output-dir", str(args.data_root),
             "--split-dir", str(args.dataset_root / "splits")])
    check_yolo_data(args.data_root)

    datasets = []
    trained_models = {}
    if args.train in ("raw", "both"):
        datasets.append(("raw_only", args.data_root / "exdark_raw.yaml", None))
    if args.train in ("raw_enhanced", "both"):
        mixed_yaml, epoch_selector = prepare_mixed_data(
            args.data_root, args.sampling, args.seed, class_names)
        datasets.append((f"raw_enhanced/{args.sampling}", mixed_yaml, epoch_selector))
    if args.resume_checkpoint is not None and len(datasets) != 1:
        raise ValueError("--resume-checkpoint requires --train raw or "
                         "--train raw_enhanced, not both or none.")
    if datasets:
        for name, yaml_path, epoch_selector in datasets:
            print(f"\nTraining {args.architecture} on {name}: {yaml_path}")
            if args.resume_checkpoint is not None:
                checkpoint = args.resume_checkpoint.expanduser().resolve()
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                model = load_detector(args.architecture, checkpoint)
                print(f"Resuming {args.architecture} from {checkpoint}")
            else:
                model = load_detector(args.architecture, initial_model)
            if epoch_selector is not None:
                model.add_callback("on_train_epoch_start",
                                   lambda trainer, selector=epoch_selector: selector(trainer.epoch))
            if args.resume_checkpoint is not None:
                training_result = model.train(
                    resume=True, device=args.device, amp=not args.no_amp)
            else:
                training_project = (detector_training_root / seed_folder).resolve()
                training_result = model.train(
                    data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, workers=args.workers, device=args.device,
                    seed=args.seed, project=str(training_project / name),
                    deterministic=args.architecture == "yolo11n",
                    amp=not args.no_amp,
                    name=detector_run_name, exist_ok=True)
            candidate = Path(getattr(training_result, "save_dir", "")).resolve() / "weights/best.pt"
            if candidate.is_file():
                trained_models[name] = candidate

    detector = args.detector or (args.train if args.train != "none" else "raw")
    model_names = ["raw_only", f"raw_enhanced/{args.sampling}"] if detector == "both" else (
        ["raw_only"] if detector == "raw" else [f"raw_enhanced/{args.sampling}"])
    for name in model_names:
        if name not in trained_models:
            candidate = (detector_training_root / seed_folder /
                         name / detector_run_name / "weights/best.pt").resolve()
            if candidate.is_file():
                trained_models[name] = candidate
        if name == "raw_only" and name not in trained_models and not args.seeded_output:
            legacy = (args.results_root / "yolo/training/yolo11_raw/weights/best.pt").resolve()
            if legacy.is_file():
                trained_models[name] = legacy
    if args.analyze != "none" and not trained_models:
        expected = [detector_training_root / seed_folder /
                    name / detector_run_name / "weights/best.pt"
                    for name in model_names]
        raise FileNotFoundError(
            f"No trained {args.architecture} checkpoint was found for the selected detector. Expected one of:\n  "
            + "\n  ".join(map(str, expected))
            + "\nTrain it first or select a detector that already exists.")

    if args.analyze == "none":
        return

    requested = args.test_views if args.analyze == "both" else args.analyze
    if requested == "with_raw":
        requested = "both"
    elif requested == "without_raw":
        requested = "enhanced"
    modes = ("raw", "enhanced", "both") if requested == "all" else (requested,)
    for model_name, model_path in trained_models.items():
      for mode in modes:
        for confidence in args.confidences:
            label = f"conf_{confidence:.2f}".replace(".", "p")
            command = [sys.executable, str(PROJECT_ROOT / "pareto_analysis.py"),
                       "--confidence", str(confidence), "--output-dir",
                       str(detector_root / "complementarity" / seed_folder /
                           model_name / mode / label),
                       "--data-root", str(args.data_root),
                       "--dataset-root", str(args.dataset_root),
                       "--model-path", str(model_path),
                       "--architecture", args.architecture]
            if mode == "enhanced":
                command.append("--without-raw")
            elif mode == "raw":
                command.append("--raw-only")
            run(command)


if __name__ == "__main__":
    main()
