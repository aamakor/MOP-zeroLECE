"""Prepare DARK FACE, LLVIP-visible, or annotated NOD images."""

import argparse
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
NOD_CLASSES = ("person", "bicycle", "car")


def write_split_ids(train_ids, val_ids, split_dir):
    train_ids, val_ids = set(train_ids), set(val_ids)
    if not train_ids or not val_ids or train_ids & val_ids:
        raise ValueError("Train and validation IDs must be nonempty and disjoint.")
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "train_ids.txt").write_text("\n".join(sorted(train_ids)) + "\n")
    (split_dir / "val_ids.txt").write_text("\n".join(sorted(val_ids)) + "\n")


def write_random_splits(train_images, split_dir, val_ratio, seed):
    items = sorted(train_images)
    random.Random(seed).shuffle(items)
    n_val = round(len(items) * val_ratio)
    if not items or n_val <= 0 or n_val >= len(items):
        raise ValueError("The train/validation split must leave both sets nonempty.")
    keys = [f"{path.parent.name}/{path.stem}" for path in items]
    write_split_ids(keys[n_val:], keys[:n_val], split_dir)


def link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        target.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, target)


def dark_face(source, output, test_ratio, val_ratio, seed):
    if not (source / "image").is_dir() or not (source / "label").is_dir():
        raise FileNotFoundError(f"Expected image/ and label/ below {source}")
    images = sorted(path for path in (source / "image").iterdir()
                    if path.suffix in EXTS)
    random.Random(seed).shuffle(images)
    test_names = {path.name for path in images[:round(len(images) * test_ratio)]}
    train_out = []
    for image in images:
        split = "test" if image.name in test_names else "train"
        target = output / "images" / split / "Face" / image.name
        link_or_copy(image, target)
        label = source / "label" / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)
        converted = []
        for line in label.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            x1, y1, x2, y2 = map(float, line.split()[:4])
            if x2 > x1 and y2 > y1:
                converted.append(f"Face {x1} {y1} {x2-x1} {y2-y1}")
        gt = output / "Groundtruth" / "Face" / f"{image.stem}.txt"
        gt.parent.mkdir(parents=True, exist_ok=True)
        gt.write_text("\n".join(converted))
        if split == "train":
            train_out.append(target)
    (output / "classes.txt").write_text("Face\n")
    write_random_splits(train_out, output / "splits", val_ratio, seed)


def llvip(archive, output, val_ratio, seed):
    if not archive.is_file():
        raise FileNotFoundError(archive)
    train_out = []
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        images = [name for name in names
                  if name.startswith("LLVIP/visible/") and Path(name).suffix in EXTS]
        for name in sorted(images):
            parts = Path(name).parts
            split, filename = parts[2], parts[3]
            target = output / "images" / split / "Person" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with zf.open(name) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            xml_name = f"LLVIP/Annotations/{Path(filename).stem}.xml"
            if xml_name not in names:
                raise FileNotFoundError(f"Missing {xml_name} in {archive}")
            root = ET.fromstring(zf.read(xml_name))
            converted = []
            for obj in root.findall("object"):
                box = obj.find("bndbox")
                x1, y1 = float(box.findtext("xmin")), float(box.findtext("ymin"))
                x2, y2 = float(box.findtext("xmax")), float(box.findtext("ymax"))
                if x2 > x1 and y2 > y1:
                    converted.append(f"Person {x1} {y1} {x2-x1} {y2-y1}")
            gt = output / "Groundtruth" / "Person" / f"{Path(filename).stem}.txt"
            gt.parent.mkdir(parents=True, exist_ok=True)
            gt.write_text("\n".join(converted))
            if split == "train":
                train_out.append(target)
    (output / "classes.txt").write_text("Person\n")
    write_random_splits(train_out, output / "splits", val_ratio, seed)


def coco_records(annotation_path):
    data = json.loads(annotation_path.read_text())
    categories = {item["id"]: item["name"] for item in data["categories"]}
    unexpected = set(categories.values()) - set(NOD_CLASSES)
    if unexpected:
        raise ValueError(f"Unexpected NOD classes in {annotation_path}: {sorted(unexpected)}")
    by_image = defaultdict(list)
    for annotation in data["annotations"]:
        name = categories.get(annotation["category_id"])
        if name not in NOD_CLASSES:
            continue
        x, y, width, height = map(float, annotation["bbox"])
        if width > 0 and height > 0:
            by_image[annotation["image_id"]].append(
                f"{name} {x} {y} {width} {height}")
    records = []
    for image in data["images"]:
        boxes = by_image.get(image["id"], [])
        if not boxes:
            raise ValueError(f"Annotated split contains no boxes for {image['file_name']}")
        records.append((Path(image["file_name"]).stem, boxes))
    return records


def nod(source, output):
    """Extract only annotated Nikon/Sony JPEGs using official NOD splits."""
    annotation_root = source / "RAW-NOD" / "annotations"
    cameras = {
        "Nikon": (source / "Nikon750.zip", "rawpy_new_Nikon750"),
        "Sony": (source / "Sony_RX100m7.zip", "rawpy_new_Sony_RX100m7"),
    }
    train_ids, val_ids, test_ids = set(), set(), set()
    image_counts = defaultdict(int)
    box_counts = defaultdict(int)

    for camera, (archive, annotation_prefix) in cameras.items():
        if not archive.is_file():
            raise FileNotFoundError(archive)
        camera_annotations = annotation_root / camera
        paths = {split: camera_annotations / f"{annotation_prefix}_{split}.json"
                 for split in ("train", "val", "test")}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

        with zipfile.ZipFile(archive) as zf:
            members = {}
            for info in zf.infolist():
                path = Path(info.filename)
                if not info.is_dir() and path.suffix in EXTS:
                    if path.stem in members:
                        raise ValueError(f"Duplicate image stem in {archive}: {path.stem}")
                    members[path.stem] = info

            for official_split in ("train", "val", "test"):
                records = coco_records(paths[official_split])
                missing = [stem for stem, _ in records if stem not in members]
                if missing:
                    raise FileNotFoundError(
                        f"{len(missing)} annotated {camera} images are absent from {archive}; "
                        f"first missing stem: {missing[0]}")
                image_pool = "test" if official_split == "test" else "train"
                split_ids = {"train": train_ids, "val": val_ids,
                             "test": test_ids}[official_split]
                for stem, boxes in records:
                    info = members[stem]
                    filename = f"{stem}{Path(info.filename).suffix}"
                    target = output / "images" / image_pool / camera / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.is_file() or target.stat().st_size != info.file_size:
                        with zf.open(info) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    gt = output / "Groundtruth" / camera / f"{stem}.txt"
                    gt.parent.mkdir(parents=True, exist_ok=True)
                    gt.write_text("\n".join(boxes) + "\n")
                    split_ids.add(f"{camera}/{stem}")
                    image_counts[official_split] += 1
                    box_counts[official_split] += len(boxes)

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Official NOD splits overlap after camera-qualified IDs.")
    write_split_ids(train_ids, val_ids, output / "splits")
    (output / "classes.txt").write_text("\n".join(NOD_CLASSES) + "\n")
    manifest = {
        "dataset": "NOD",
        "images": dict(image_counts),
        "annotations": dict(box_counts),
        "classes": list(NOD_CLASSES),
        "source": str(source.resolve()),
        "split_policy": "official RAW-NOD train/val/test; annotated images only",
    }
    (output / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("dark_face", "llvip_visible", "nod"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--val-ratio", type=float, default=.2)
    parser.add_argument("--test-ratio", type=float, default=.15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dataset == "dark_face":
        dark_face(args.source, args.output, args.test_ratio, args.val_ratio, args.seed)
    elif args.dataset == "llvip_visible":
        llvip(args.source, args.output, args.val_ratio, args.seed)
    else:
        nod(args.source, args.output)
    print(f"Prepared {args.dataset} at {args.output}")


if __name__ == "__main__":
    main()
