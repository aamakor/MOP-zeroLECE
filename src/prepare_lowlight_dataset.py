"""Prepare DARK FACE or LLVIP-visible images."""

import argparse
import random
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("dark_face", "llvip_visible"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--val-ratio", type=float, default=.2)
    parser.add_argument("--test-ratio", type=float, default=.15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dataset == "dark_face":
        dark_face(args.source, args.output, args.test_ratio, args.val_ratio, args.seed)
    else:
        llvip(args.source, args.output, args.val_ratio, args.seed)
    print(f"Prepared {args.dataset} at {args.output}")


if __name__ == "__main__":
    main()
