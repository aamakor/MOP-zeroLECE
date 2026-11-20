"""Train fixed-exposure baselines and run the same YOLO comparison pipeline."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "datasets" / "exdark"
EXPOSURE_ROOT = ROOT / "experiments" / "exdark" / "exposure"
sys.path.insert(0, str(ROOT.parent))

from model import DCE_LE_CE, weights_init
from func import lowloader, compute_losses_so
from func import configure_detector_objective, move_batch
from detection_objective import (DetectionLowlightDataset, FrozenYoloObjective,
                                 detection_collate)
from dataset_config import load_classes


def image_id(path):
    path = Path(path)
    return f"{path.parent.name}/{path.stem}"


def shared_train_val(dataset, split_dir):
    train_file = split_dir / "train_ids.txt"
    val_file = split_dir / "val_ids.txt"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            "Missing shared split files. Run enhancement_main.py first."
        )
    by_id = {image_id(path): index for index, path in enumerate(dataset.data_list)}
    train_ids = train_file.read_text().splitlines()
    val_ids = val_file.read_text().splitlines()
    missing = [item for item in train_ids + val_ids if item not in by_id]
    if missing:
        raise ValueError(f"Shared split contains missing images: {missing[:3]}")
    return (Subset(dataset, [by_id[item] for item in train_ids]),
            Subset(dataset, [by_id[item] for item in val_ids]))


def evaluate(model, loader, exposure, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            images, targets = move_batch(batch, device)
            value, _ = compute_losses_so(model, images, targets, exposure)
            total += float(value) * len(images)
            count += len(images)
    model.train()
    return total / max(count, 1)


def train_one(exposure, args, device, rows, checkpoints):
    dataset = DetectionLowlightDataset(args.train_dir, args.dataset_root)
    train_set, val_set = shared_train_val(dataset, args.dataset_root / "splits")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=False, num_workers=args.workers,
                              collate_fn=detection_collate)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=detection_collate)
    test_loader = DataLoader(
        DetectionLowlightDataset(args.test_dir, args.dataset_root),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=detection_collate)
    model = DCE_LE_CE().to(device)
    model.apply(weights_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")
    patience_counter = 0
    path = args.snapshot_dir / f"Exposure_{exposure:.2f}" / "best_model.pth"
    path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            images, targets = move_batch(batch, device)
            loss, _ = compute_losses_so(model, images, targets, exposure)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            count += len(images)
        train_loss = total / max(count, 1)
        val_loss = evaluate(model, val_loader, exposure, device)
        test_loss = evaluate(model, test_loader, exposure, device)
        rows.append({"exposure": exposure, "epoch": epoch + 1,
                     "train_loss": train_loss, "val_loss": val_loss,
                     "test_loss": test_loss})
        print(f"Exposure={exposure:.2f} epoch={epoch + 1} train={train_loss:.6f} "
              f"val={val_loss:.6f} test={test_loss:.6f}")
        if val_loss < best - args.min_delta:
            best = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), path)
        else:
            patience_counter += 1
        if not args.no_patience and patience_counter >= args.patience:
            print(f"Early stopping I={exposure:.2f} at epoch {epoch + 1}")
            model.load_state_dict(torch.load(path, map_location=device))
            break
    checkpoints.append(path)


def run(command):
    print("\n$", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposures", type=float, nargs="+",
                        default=[0.35, 0.45, 0.50, 0.60, 0.65])
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--experiment-root", type=Path, default=EXPOSURE_ROOT)
    parser.add_argument("--train-dir", type=Path, default=None)
    parser.add_argument("--test-dir", type=Path, default=None)
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--loss-csv", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.375)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--no-patience", action="store_true",
                        help="Train for all epochs without early stopping.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--detector-checkpoint", type=Path, default=None,
                        help="Dataset-specific Raw-only YOLO11n best.pt.")
    parser.add_argument("--det-weight", type=float, default=1.0)
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--skip-enhancement", action="store_true",
                        help="Reuse existing exposure comparison datasets.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed exposure checkpoints and exported files, then continue missing work.")
    parser.add_argument("--train", choices=("none", "raw", "raw_enhanced", "both"), default="raw")
    parser.add_argument("--detector", choices=("raw", "raw_enhanced", "both"), default=None)
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--test-views", choices=("raw", "enhanced", "both", "all"), default="both")
    parser.add_argument("--analyze", choices=("none", "raw", "enhanced", "both",
                                               "with_raw", "without_raw"),
                        default="both")
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50],
                        help="Recovery confidence thresholds; IoU remains 0.50.")
    args = parser.parse_args()
    if args.detector_checkpoint is None:
        args.detector_checkpoint = (
            args.experiment_root.parent /
            "raw_detector/yolo/training/raw_only/yolo11/weights/best.pt")
    export_train_dir = args.train_dir or args.dataset_root / "images/train"
    export_test_dir = args.test_dir or args.dataset_root / "images/test"
    args.train_dir = export_train_dir
    args.test_dir = export_test_dir
    cache_root = args.dataset_root / "enhancement_cache"
    if args.train_dir == args.dataset_root / "images/train" and \
            (cache_root / "cache_manifest.json").is_file():
        args.train_dir = cache_root / "train"
        args.test_dir = cache_root / "test"
        print(f"Using lossless enhancement cache: {cache_root}")
    args.snapshot_dir = args.snapshot_dir or args.experiment_root / "enhancement/checkpoints"
    args.loss_csv = args.loss_csv or args.experiment_root / "enhancement/exposure_losses.csv"
    args.output_root = args.output_root or args.experiment_root / "yolo"
    detector = args.detector or (args.train if args.train != "none" else "raw")
    if args.train == "none":
        if not args.skip_enhancement:
            raise ValueError("Analysis-only mode requires --skip-enhancement.")
        run([sys.executable, str(ROOT / "main_yolo.py"), "--skip-enhancement",
             "--train", "none", "--analyze", args.analyze,
             "--detector", detector, "--sampling", args.sampling,
             "--test-views", args.test_views,
             "--confidences", *map(str, args.confidences),
             "--data-root", str(args.output_root),
             "--results-root", str(args.experiment_root),
             "--dataset-root", str(args.dataset_root),
             "--snapshot-dir", str(args.snapshot_dir)])
        model_names = ["raw_only", f"raw_enhanced/{args.sampling}"] if detector == "both" else (
            [f"raw_enhanced/{args.sampling}"] if detector == "raw_enhanced" else ["raw_only"])
        for model_name in model_names:
            for confidence in args.confidences:
                label = f"conf_{confidence:.2f}".replace(".", "p")
                result_dir = args.experiment_root / "complementarity" / model_name / "both" / label
                if (result_dir / "per_object_complementarity.csv").is_file():
                    run([sys.executable, str(ROOT / "check.py"), "--results-dir", str(result_dir)])
        return
    checkpoints = [args.snapshot_dir / f"Exposure_{value:.2f}" / "best_model.pth"
                   for value in args.exposures]
    if not args.skip_enhancement:
        device = torch.device(args.device)
        configure_detector_objective(
            FrozenYoloObjective(args.detector_checkpoint, device,
                                len(load_classes(args.dataset_root))),
            args.det_weight)
        rows, checkpoints = [], []
        training_start = time.perf_counter()
        for exposure in args.exposures:
            checkpoint = args.snapshot_dir / f"Exposure_{exposure:.2f}" / "best_model.pth"
            if args.resume and checkpoint.exists():
                print(f"Resuming: using existing checkpoint for I={exposure:.2f}")
                checkpoints.append(checkpoint)
                continue
            train_one(exposure, args, device, rows, checkpoints)
        if rows:
            args.loss_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.loss_csv.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved train, validation, and test losses to {args.loss_csv}")
        elapsed = time.perf_counter() - training_start
        timing_path = args.loss_csv.parent / "training_time.json"
        if rows:
            timing_path.write_text(json.dumps({
                "exposure_training_seconds": elapsed,
                "exposure_training_minutes": elapsed / 60.0,
            }, indent=2))
            print(f"Exposure training time: {elapsed / 60.0:.2f} minutes")
        elif args.resume:
            print(f"All exposure checkpoints already exist; preserving {timing_path}.")

    if args.skip_yolo:
        return
    if not args.skip_enhancement:
        extract_command = [sys.executable, str(ROOT / "extract_enhanced.py"),
             "--train-root", str(export_train_dir), "--test-root", str(export_test_dir),
             "--annotation-root", str(args.dataset_root / "Groundtruth"),
             "--dataset-root", str(args.dataset_root),
             "--split-dir", str(args.dataset_root / "splits"),
             "--snapshot-dir", str(args.snapshot_dir), "--checkpoints",
             *map(str, checkpoints), "--output-dir", str(args.output_root)]
        if args.resume:
            extract_command.append("--resume")
        run(extract_command)
    run([sys.executable, str(ROOT / "main_yolo.py"), "--skip-enhancement",
         "--train", args.train, "--analyze", args.analyze, "--device", str(args.device),
         "--detector", detector, "--sampling", args.sampling,
         "--test-views", args.test_views,
         "--confidences", *map(str, args.confidences),
         "--data-root", str(args.output_root),
         "--results-root", str(args.experiment_root),
         "--dataset-root", str(args.dataset_root),
         "--snapshot-dir", str(args.snapshot_dir)])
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
