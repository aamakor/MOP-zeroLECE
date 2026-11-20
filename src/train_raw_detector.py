"""Train the dataset-specific Raw-only YOLO11n used by the sixth objective."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from creatYoloData import (configure_classes, make_yolo_test_dataset,
                           make_yolo_train_val_dataset)
from dataset_config import load_classes


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=24)
    args = parser.parse_args()

    classes = load_classes(args.dataset_root)
    configure_classes(classes)
    data_root = args.experiment_root / "yolo"
    raw_root = data_root / "raw"
    make_yolo_train_val_dataset(
        args.dataset_root / "images/train", args.dataset_root / "Groundtruth",
        raw_root, args.dataset_root / "splits")
    make_yolo_test_dataset(
        args.dataset_root / "images/test", args.dataset_root / "Groundtruth", raw_root)
    yaml_path = data_root / "raw.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        f"path: {raw_root.resolve()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "\n".join(
            f"  {index}: {name}" for index, name in enumerate(classes)) + "\n")

    model = YOLO(str(args.model))
    result = model.train(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, workers=args.workers, device=args.device,
        seed=args.seed, deterministic=True,
        project=str((args.experiment_root / "yolo/training/raw_only").resolve()),
        name="yolo11", exist_ok=True)
    checkpoint = Path(result.save_dir) / "weights/best.pt"
    print(f"Raw-only detector checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
