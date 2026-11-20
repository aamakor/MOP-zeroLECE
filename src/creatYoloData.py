## Creating YOLO dataset from ExDark dataset

from pathlib import Path
import shutil
from PIL import Image
import random




## Preparing YOLO dataset directories
classes = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table"
]

# Compact EXDARK class IDs for a 12-class YOLO dataset.
#
# This must match the YAML files:
#   nc: 12
#   names: ['Bicycle', 'Boat', ..., 'Table']
#
# Do not use COCO IDs like Cat=15 or Chair=56 with nc=12.
class_to_id = {class_name: class_id for class_id, class_name in enumerate(classes)}


def configure_classes(names):
    """Configure class IDs before converting a dataset's annotations."""
    global classes, class_to_id
    classes = list(names)
    class_to_id = {name: index for index, name in enumerate(classes)}


def clean_stem(stem):
    for tag in ["_init", "_corr", "_pred"]:
        if stem.endswith(tag):
            return stem[: -len(tag)]
    return stem


def image_id(img_path):
    """Unique ID including class folder."""
    img_path = Path(img_path)
    return f"{img_path.parent.name}/{clean_stem(img_path.stem)}"

def convert_one_annotation(anno_path, img_path, out_label_path):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    yolo_lines = []

    with open(anno_path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("%"):
                continue

            parts = line.split()

            cls_name = parts[0]
            if cls_name not in class_to_id:
                continue

            x, y, w, h = map(float, parts[1:5])

            xc = (x + w / 2) / W
            yc = (y + h / 2) / H
            wn = w / W
            hn = h / H

            yolo_lines.append(
                f"{class_to_id[cls_name]} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"
            )

    out_label_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_label_path, "w") as f:
        f.write("\n".join(yolo_lines))


def find_annotation(anno_root, class_name, img_path):
    anno_root = Path(anno_root)
    img_path = Path(img_path)

    clean_name = clean_stem(img_path.stem)

    exact = anno_root / class_name / f"{clean_name}.txt"
    if exact.is_file():
        return exact
    matches = list((anno_root / class_name).glob(f"{clean_name}.*.txt"))

    if len(matches) > 0:
        return matches[0]

    return None


def make_yolo_dataset(image_root, anno_root, out_root, split="test"):
    image_root = Path(image_root)
    anno_root = Path(anno_root)
    out_root = Path(out_root)

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(image_root.rglob(ext))

    print("Images found:", len(image_paths))

    for img_path in image_paths:
        class_name = img_path.parent.name

        anno_path = find_annotation(
            anno_root=anno_root,
            class_name=class_name,
            img_path=img_path
        )

        if anno_path is None:
            print("Missing annotation for:", img_path)
            continue

        out_img_path = out_root / "images" / split / class_name / img_path.name
        out_lbl_path = out_root / "labels" / split / class_name / f"{img_path.stem}.txt"

        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(img_path, out_img_path)

        convert_one_annotation(
            anno_path=anno_path,
            img_path=img_path,
            out_label_path=out_lbl_path
        )

        print(f"Processed {img_path.name}")


def collect_images(image_root):
    image_root = Path(image_root)

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(image_root.rglob(ext))

    return image_paths


def create_master_split(
    base_root,
    split_dir="datasets/exdark/splits",
    val_ratio=0.375,
    seed=24
):
    base_root = Path(base_root)
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        collect_images(base_root),
        key=lambda p: image_id(p)
    )

    rng = random.Random(seed)
    rng.shuffle(image_paths)

    val_size = int(val_ratio * len(image_paths))

    val_ids = [image_id(p) for p in image_paths[:val_size]]
    train_ids = [image_id(p) for p in image_paths[val_size:]]

    (split_dir / "train_ids.txt").write_text("\n".join(train_ids))
    (split_dir / "val_ids.txt").write_text("\n".join(val_ids))

    print("Train:", len(train_ids))
    print("Val:", len(val_ids))




def copy_yolo_item(img_path, anno_root, out_root, split):
    img_path = Path(img_path)
    anno_root = Path(anno_root)
    out_root = Path(out_root)

    class_name = img_path.parent.name

    anno_path = find_annotation(
        anno_root=anno_root,
        class_name=class_name,
        img_path=img_path
    )

    if anno_path is None:
        print("Missing annotation for:", img_path)
        return False

    out_img_path = out_root / "images" / split / class_name / img_path.name
    out_lbl_path = out_root / "labels" / split / class_name / f"{img_path.stem}.txt"

    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    out_lbl_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy(img_path, out_img_path)

    convert_one_annotation(
        anno_path=anno_path,
        img_path=img_path,
        out_label_path=out_lbl_path
    )
    return True

def make_yolo_train_val_dataset(
    image_root,
    anno_root,
    out_root,
    split_dir="datasets/exdark/splits"
):
    image_root = Path(image_root)
    split_dir = Path(split_dir)

    train_ids = set(
        (split_dir / "train_ids.txt").read_text().splitlines()
    )

    val_ids = set(
        (split_dir / "val_ids.txt").read_text().splitlines()
    )

    train_count = 0
    val_count = 0
    missing = 0

    for img_path in collect_images(image_root):
        img_key = image_id(img_path)

        if img_key in train_ids:
            copy_yolo_item(
                img_path, anno_root, out_root, split="train"
            )
            train_count += 1

        elif img_key in val_ids:
            copy_yolo_item(
                img_path, anno_root, out_root, split="val"
            )
            val_count += 1

        else:
            print("Image not found in master split:", img_path)
            missing += 1

    print("Train copied:", train_count)
    print("Val copied:", val_count)
    print("Unmatched:", missing)

def make_yolo_test_dataset(
    image_root,
    anno_root,
    out_root
):
    image_paths = collect_images(image_root)

    print("Test images:", len(image_paths))

    for img_path in image_paths:
        copy_yolo_item(img_path, anno_root, out_root, split="test")

    


if __name__ == "__main__":
    print("cwd:", Path.cwd())
    dataset = "datasets/exdark"
    pareto = "experiments/exdark/pareto"
    print("image root exists:", Path(f"{dataset}/images/test").exists())
    print("anno root exists:", Path(f"{dataset}/Groundtruth").exists())
    print("annotations found:", len(list(Path(f"{dataset}/Groundtruth").rglob("*.txt"))))

    create_master_split(
        base_root=f"{dataset}/images/train", split_dir=f"{dataset}/splits"
    )

    n = 4 #7

    for i in range(n):
        if i == 0:
            # Init model
            #Train
            make_yolo_train_val_dataset(
                image_root=f"{pareto}/enhancement/train_data/init/",
                anno_root=f"{dataset}/Groundtruth/",
                out_root=f"{pareto}/yolo/enhanced/yolo_enhanced_{i}", split_dir=f"{dataset}/splits"
            )
            #Test
            make_yolo_test_dataset(
                image_root=f"{pareto}/enhancement/train_data/init/",
                anno_root=f"{dataset}/Groundtruth/",
                out_root=f"{pareto}/yolo/enhanced/yolo_enhanced_{i}"
            )

        #Other optimal point train (corrector)
        #Train
        make_yolo_train_val_dataset(
            image_root=f"{pareto}/enhancement/train_data/{i}/corr/",
            anno_root=f"{dataset}/Groundtruth",
            out_root=f"{pareto}/yolo/enhanced/yolo_enhanced_{i+1}", split_dir=f"{dataset}/splits"
        )
        #Test
        make_yolo_test_dataset(
            image_root=f"{pareto}/enhancement/train_data/{i}/corr/",
            anno_root=f"{dataset}/Groundtruth",
            out_root=f"{pareto}/yolo/enhanced/yolo_enhanced_{i+1}"
        )




    print("images found:", len(list(Path(f"{pareto}/yolo/enhanced/yolo_enhanced_0/images/train").rglob("*.*"))))
    print("images found:", len(list(Path(f"{pareto}/yolo/enhanced/yolo_enhanced_0/images/val").rglob("*.*"))))
    print("images found:", len(list(Path(f"{pareto}/yolo/enhanced/yolo_enhanced_0/images/test").rglob("*.*"))))


    # original exdark dataset
    make_yolo_train_val_dataset(
        image_root=f"{dataset}/images/train/",
        anno_root=f"{dataset}/Groundtruth/",
        out_root=f"{pareto}/yolo/raw/",
        split_dir=f"{dataset}/splits",
    )   

    make_yolo_test_dataset(
        image_root=f"{dataset}/images/test/",
        anno_root=f"{dataset}/Groundtruth/", 
        out_root=f"{pareto}/yolo/raw/"
    )


    print("images found:", len(list(Path(f"{pareto}/yolo/raw/images/train").rglob("*.*"))))
    print("images found:", len(list(Path(f"{pareto}/yolo/raw/images/val").rglob("*.*"))))
    print("images found:", len(list(Path(f"{pareto}/yolo/raw/images/test").rglob("*.*"))))
