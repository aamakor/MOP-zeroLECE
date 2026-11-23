"""Enhance train/test images and write ready-to-use YOLO datasets in one pass."""

import argparse
import csv
import json
from pathlib import Path
import shutil

from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from model import DCE_LE_CE
from creatYoloData import (
    classes, collect_images, image_id, find_annotation,
    convert_one_annotation, create_master_split, configure_classes,
)
from dataset_config import load_classes

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "exdark"
PARETO_ROOT = PROJECT_ROOT / "experiments" / "exdark" / "pareto"


def get_checkpoints(snapshot_dir, solutions_csv=None, checkpoints=None):
    if checkpoints:
        paths = [Path(path).resolve() for path in checkpoints]
    elif solutions_csv.exists():
        with solutions_csv.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        paths = [Path(row["checkpoint"]) for row in rows]
    else:
        # Older runs have no manifest: take the final epoch of each branch.
        initial = sorted(snapshot_dir.glob("init_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
        corrected = {}
        for path in snapshot_dir.glob("corr_*_*.pth"):
            _, branch, epoch = path.stem.split("_")
            branch, epoch = int(branch), int(epoch)
            if branch not in corrected or epoch > corrected[branch][0]:
                corrected[branch] = (epoch, path)
        paths = initial[-1:] + [corrected[i][1] for i in sorted(corrected)]
    if not paths:
        raise ValueError("No solution checkpoints found. Run main.py or supply --checkpoints.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def prepare_items(train_root, test_root, annotation_root, split_dir, val_ratio, seed,
                  class_names):
    train_images = sorted(collect_images(train_root))
    test_images = sorted(collect_images(test_root))
    if not train_images or not test_images:
        raise ValueError("Both train-root and test-root must contain images.")
    train_keys = [image_id(path) for path in train_images]
    test_keys = [image_id(path) for path in test_images]
    if len(set(train_keys)) != len(train_keys) or len(set(test_keys)) != len(test_keys):
        raise ValueError("Duplicate class/image IDs would overwrite YOLO images or labels.")
    if set(train_keys) & set(test_keys):
        raise ValueError("Train and test contain overlapping image IDs.")
    train_file, val_file = split_dir / "train_ids.txt", split_dir / "val_ids.txt"
    if train_file.exists() != val_file.exists():
        raise ValueError("The split directory must contain both train_ids.txt and val_ids.txt.")
    if not train_file.exists():
        if not 0 < val_ratio < 1 or not 0 < int(val_ratio * len(train_images)) < len(train_images):
            raise ValueError("val-ratio must produce nonempty train and validation splits.")
        create_master_split(train_root, split_dir, val_ratio, seed)
    train_ids = set(train_file.read_text().splitlines())
    val_ids = set(val_file.read_text().splitlines())
    if not train_ids or not val_ids or train_ids & val_ids:
        raise ValueError("Master train/validation splits must be nonempty and disjoint.")
    if train_ids | val_ids != set(train_keys):
        raise ValueError("Master split does not match train-root; supply the matching --split-dir.")

    items = []
    for path in train_images + test_images:
        # This is the source dataset's grouping key (for example, a class folder).
        group_name = path.parent.name
        annotation = find_annotation(annotation_root, group_name, path)
        if annotation is None:
            raise FileNotFoundError(f"Missing annotation for {path}")
        key = image_id(path)
        split = "train" if key in train_ids else "val" if key in val_ids else "test"
        items.append((path, annotation, split))
    return items


def write_yaml(path, dataset_root, class_names):
    path.write_text(
        f"path: {json.dumps(str(dataset_root.resolve()))}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(class_names)}\nnames: {json.dumps(class_names)}\n"
    )


@torch.inference_mode()
def export_dataset(items, dataset_root, model=None, tag=None, resume=False,
                   splits=None):
    counts = {"train": 0, "val": 0, "test": 0}
    splits = set(splits or counts)
    device = next(model.parameters()).device if model is not None else None
    for path, annotation, split in items:
        if split not in splits:
            continue
        name = f"{path.stem}_{tag}.jpg" if model is not None else path.name
        out_image = dataset_root / "images" / split / path.parent.name / name
        out_label = dataset_root / "labels" / split / path.parent.name / f"{Path(name).stem}.txt"
        out_image.parent.mkdir(parents=True, exist_ok=True)
        if not (resume and out_image.is_file()):
            if model is None:
                shutil.copy2(path, out_image)
            else:
                with Image.open(path) as image:
                    tensor = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
                enhanced = model(tensor)[0]
                save_image(enhanced.clamp(0, 1), out_image)
        # Enhancement keeps native dimensions, so the original boxes still apply.
        if not (resume and out_label.is_file()):
            convert_one_annotation(annotation, path, out_label)
        counts[split] += 1
    print(f"{dataset_root.name}: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=DATASET_ROOT / "images/train")
    parser.add_argument("--test-root", type=Path, default=DATASET_ROOT / "images/test")
    parser.add_argument("--annotation-root", type=Path, default=DATASET_ROOT / "Groundtruth")
    parser.add_argument("--snapshot-dir", type=Path, default=PARETO_ROOT / "enhancement/checkpoints")
    parser.add_argument("--solutions-csv", type=Path, help="Checkpoint manifest saved by main.py.")
    parser.add_argument("--checkpoints", type=Path, nargs="+", help="Ordered checkpoints: initial, then corrected solutions.")
    parser.add_argument("--output-dir", type=Path, default=PARETO_ROOT / "yolo",
                        help="YOLO output root containing enhanced, raw, and YAML files.")
    parser.add_argument("--split-dir", type=Path, default=DATASET_ROOT / "splits")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--val-ratio", type=float, default=0.375)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true",
                        help="Keep completed exported images and labels and continue missing files.")
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val", "test"),
        default=["train", "val", "test"],
        help="Export only these splits. Use 'val' for inexpensive preference screening.",
    )
    args = parser.parse_args()
    solution_csv = args.solutions_csv or args.snapshot_dir.parent / "losses/solutions.csv"
    if args.solutions_csv and not args.solutions_csv.is_file():
        raise FileNotFoundError(args.solutions_csv)
    checkpoints = get_checkpoints(args.snapshot_dir, solution_csv, args.checkpoints)
    class_names = load_classes(args.dataset_root)
    configure_classes(class_names)
    items = prepare_items(args.train_root, args.test_root, args.annotation_root,
                          args.split_dir, args.val_ratio, args.seed, class_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = DCE_LE_CE().to(args.device).eval()
    exported = []
    used_names = set()
    for i, checkpoint in enumerate(checkpoints):
        model.load_state_dict(torch.load(checkpoint, map_location=args.device))
        root = args.output_dir / "enhanced" / f"yolo_enhanced_{i}"
        tag = "init" if i == 0 else "corr"
        counts = export_dataset(items, root, model, tag, resume=args.resume,
                                splits=args.splits)
        write_yaml(args.output_dir / f"exdark_enhanced_{i}.yaml", root, class_names)
        solution_name = checkpoint.parent.name if checkpoint.parent.name.startswith("Exposure_") else f"P{i}"
        base_name = solution_name
        suffix = 2
        while solution_name in used_names:
            solution_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(solution_name)
        exported.append({"solution": solution_name, "view_name": solution_name,
                         "checkpoint": str(checkpoint.resolve()),
                         "dataset": str(root.resolve()), **counts})
    raw_root = args.output_dir / "raw"
    export_dataset(items, raw_root, resume=args.resume, splits=args.splits)
    write_yaml(args.output_dir / "exdark_raw.yaml", raw_root, class_names)
    (args.output_dir / "classes.txt").write_text("\n".join(class_names) + "\n")
    (args.output_dir / "export_manifest.json").write_text(json.dumps(exported, indent=2))
    print(f"YOLO images, labels and YAML files are ready in {args.output_dir}")


if __name__ == "__main__":
    main()
