"""Fuse raw, Pareto, or exposure predictions with WBF, NMS, or Soft-NMS."""
import argparse
import json
from pathlib import Path
import cv2
import torch
from ensemble_boxes import weighted_boxes_fusion
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
from dataset_config import load_classes
from detector_backend import (ARCHITECTURES, architecture_root, load_detector,
                              run_name, training_root)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
CLASSES = []

def arguments():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Weighted box fusion on test views")
    p.add_argument("--data-root", type=Path, default=root / "experiments/exdark/pareto/yolo")
    p.add_argument("--dataset-root", type=Path, default=root / "datasets/exdark")
    p.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    p.add_argument("--mode", choices=("raw", "enhanced", "both", "with_raw", "without_raw"),
                   default="both")
    p.add_argument("--detector", choices=("raw", "raw_enhanced"), default="raw")
    p.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                   default="balanced_schedule")
    p.add_argument("--seed", type=int, default=None,
                   help="Use a detector stored below seeds/seed_<seed>.")
    p.add_argument("--model-path", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--fusion", choices=("wbf", "nms", "soft_nms"), default="wbf")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.55)
    p.add_argument("--skip-box-thr", type=float, default=0.001)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--raw-direct", action="store_true",
                   help="With --mode raw, score detector boxes directly without single-view WBF.")
    return p.parse_args()

def view_name(root, index):
    manifest = root / "export_manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            items = data.get("views", []) if isinstance(data, dict) else data
            for position, item in enumerate(items):
                item_index = item.get("index", position)
                if int(item_index) == index:
                    return str(item.get("view_name", f"view_{index}"))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return "P0" if index == 0 else f"P{index}"

def enhanced_views(root, split="test"):
    result = []
    enhanced_root = root / "enhanced"
    if not enhanced_root.exists():
        enhanced_root = root / "yolo_enhanced"
    for path in enhanced_root.glob("yolo_enhanced_*"):
        try:
            index = int(path.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        folder = path / "images" / split
        if folder.exists():
            result.append((index, view_name(root, index), folder))
    return sorted(result)

def raw_name(path):
    stem = path.stem
    for suffix in ("_init", "_corr"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    return stem + path.suffix

def matching_image(folder, source, index):
    suffix = "_init" if index == 0 else "_corr"
    candidates = [folder / f"{source.stem}{suffix}{source.suffix}"]
    candidates += [folder / f"{source.stem}{suffix}{ext}" for ext in IMAGE_EXTS]
    candidates += [folder / source.name]
    return next((p for p in candidates if p.exists()), None)

def ground_truth(root, image, width, height, class_ids):
    name = Path(raw_name(image))
    class_folder = image.parent.name
    # ExDark annotations retain the image extension (image.jpg.txt), while
    # DARK FACE and LLVIP use image.txt. Support both canonical layouts.
    labels = [
        root / "Groundtruth" / class_folder / f"{name.name}.txt",
        root / "Groundtruth" / class_folder / f"{name.stem}.txt",
    ]
    label = next((path for path in labels if path.exists()), labels[0])
    if not label.exists():
        return [], []
    boxes, labels = [], []
    for line in label.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] not in class_ids:
            continue
        left, top, box_w, box_h = map(float, parts[1:5])
        boxes.append([max(0, left), max(0, top), min(width, left + box_w), min(height, top + box_h)])
        labels.append(class_ids[parts[0]])
    return boxes, labels


def box_iou(box, boxes):
    if not boxes:
        return []
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    values = []
    for other in boxes:
        ox1, oy1, ox2, oy2 = other
        intersection = max(0.0, min(x2, ox2) - max(x1, ox1)) * \
            max(0.0, min(y2, oy2) - max(y1, oy1))
        other_area = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)
        values.append(intersection / max(area + other_area - intersection, 1e-12))
    return values


def flatten_predictions(all_boxes, all_scores, all_labels, threshold):
    items = []
    for boxes, scores, labels in zip(all_boxes, all_scores, all_labels):
        items.extend((list(box), float(score), int(label))
                     for box, score, label in zip(boxes, scores, labels)
                     if score >= threshold)
    return items


def classwise_nms(all_boxes, all_scores, all_labels, iou_threshold, score_threshold):
    items = flatten_predictions(all_boxes, all_scores, all_labels, score_threshold)
    kept = []
    for label in sorted({item[2] for item in items}):
        pending = sorted((item for item in items if item[2] == label),
                         key=lambda item: item[1], reverse=True)
        while pending:
            best = pending.pop(0)
            kept.append(best)
            overlaps = box_iou(best[0], [item[0] for item in pending])
            pending = [item for item, overlap in zip(pending, overlaps)
                       if overlap <= iou_threshold]
    kept.sort(key=lambda item: item[1], reverse=True)
    return ([item[0] for item in kept], [item[1] for item in kept],
            [item[2] for item in kept])


def classwise_soft_nms(all_boxes, all_scores, all_labels, iou_threshold,
                       score_threshold):
    items = flatten_predictions(all_boxes, all_scores, all_labels, score_threshold)
    kept = []
    for label in sorted({item[2] for item in items}):
        pending = [list(item) for item in items if item[2] == label]
        while pending:
            best_index = max(range(len(pending)), key=lambda index: pending[index][1])
            best = pending.pop(best_index)
            kept.append((best[0], best[1], best[2]))
            overlaps = box_iou(best[0], [item[0] for item in pending])
            updated = []
            for item, overlap in zip(pending, overlaps):
                if overlap > iou_threshold:
                    item[1] *= 1.0 - overlap
                if item[1] >= score_threshold:
                    updated.append(item)
            pending = updated
    kept.sort(key=lambda item: item[1], reverse=True)
    return ([item[0] for item in kept], [item[1] for item in kept],
            [item[2] for item in kept])

def main():
    args = arguments()
    root = args.data_root.resolve()
    experiment_root = root.parent
    detector_root = architecture_root(experiment_root, args.architecture)
    dataset_root = args.dataset_root.resolve()
    class_names = load_classes(dataset_root)
    class_ids = {name: index for index, name in enumerate(class_names)}
    training_name = (Path("raw_only") if args.detector == "raw" else
                     Path("raw_enhanced") / args.sampling)
    seed_folder = Path("seeds") / f"seed_{args.seed}" if args.seed is not None else Path()
    model_path = (args.model_path or training_root(experiment_root, args.architecture) /
                  seed_folder / training_name / run_name(args.architecture) /
                  "weights/best.pt").resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"{args.architecture} weights not found: {model_path}")
    enhanced = enhanced_views(root, args.split)
    raw_root = root / "raw" if (root / "raw").exists() else root / "yolo_raw"
    raw = raw_root / "images" / args.split
    mode = {"with_raw": "both", "without_raw": "enhanced"}.get(args.mode, args.mode)
    if args.raw_direct and mode != "raw":
        raise ValueError("--raw-direct requires --mode raw")
    if mode != "raw" and not enhanced:
        raise FileNotFoundError(f"No enhanced test views found below {root / 'enhanced'}")
    if mode == "enhanced":
        selected = enhanced
    elif mode == "raw":
        selected = [(None, "Raw", raw)]
    else:
        if not raw.exists():
            raise FileNotFoundError(f"Raw test images not found: {raw}")
        selected = [(None, "Raw", raw)] + enhanced
    default_output = detector_root / "wbf" / seed_folder / training_name / mode
    if args.split != "test" or args.fusion != "wbf":
        default_output = (detector_root / "fusion_comparison" / args.split /
                          seed_folder / training_name / mode / args.fusion)
    output = (args.output_dir or default_output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = load_detector(args.architecture, model_path)
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", iou_thresholds=[round(x / 100, 2) for x in range(50, 96, 5)])
    base = selected[0][2]
    test_images = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in IMAGE_EXTS)
    updates = complete = 0
    predictions = []
    for image in tqdm(test_images, desc=f"{args.fusion} {mode} {args.split}"):
        sample = cv2.imread(str(image))
        if sample is None:
            continue
        height, width = sample.shape[:2]
        gt_boxes, gt_labels = ground_truth(
            dataset_root, image, width, height, class_ids)
        if not gt_boxes:
            continue
        all_boxes, all_scores, all_labels = [], [], []
        for index, _name, folder in selected:
            if index is None:
                candidate = image
            elif index == selected[0][0]:
                candidate = image
            else:
                candidate = matching_image(folder / image.parent.name, Path(raw_name(image)), index)
            if candidate is None:
                break
            result = model.predict(str(candidate), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            boxes, scores, labels = [], [], []
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxyn[0].tolist()
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2]); scores.append(float(box.conf[0])); labels.append(int(box.cls[0]))
            all_boxes.append(boxes); all_scores.append(scores); all_labels.append(labels)
        if len(all_boxes) != len(selected):
            continue
        complete += 1
        if args.raw_direct:
            fused_boxes, fused_scores, fused_labels = (
                all_boxes[0], all_scores[0], all_labels[0]
            )
        elif args.fusion == "wbf":
            fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(all_boxes, all_scores, all_labels, weights=[1.0] * len(selected), iou_thr=args.iou, skip_box_thr=args.skip_box_thr, conf_type="max") #"box_and_model_avg"
        elif args.fusion == "nms":
            fused_boxes, fused_scores, fused_labels = classwise_nms(
                all_boxes, all_scores, all_labels, args.iou, args.skip_box_thr)
        else:
            fused_boxes, fused_scores, fused_labels = classwise_soft_nms(
                all_boxes, all_scores, all_labels, args.iou, args.skip_box_thr)
        pred_boxes = [[b[0] * width, b[1] * height, b[2] * width, b[3] * height] for b in fused_boxes]
        pred_tensor = torch.tensor(pred_boxes, dtype=torch.float32).reshape(-1, 4)
        metric.update([{"boxes": pred_tensor,
                        "scores": torch.tensor(fused_scores, dtype=torch.float32),
                        "labels": torch.tensor(fused_labels, dtype=torch.int64)}],
                      [{"boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
                        "labels": torch.tensor(gt_labels, dtype=torch.int64)}])
        predictions.append({
            "image": str(image.relative_to(base)),
            "boxes": [[float(value) for value in box] for box in pred_boxes],
            "scores": [float(value) for value in fused_scores],
            "labels": [int(value) for value in fused_labels],
        })
        updates += 1
    if not updates:
        raise RuntimeError("No samples were evaluated; check paths and labels")
    result = metric.compute()
    report = {"mode": mode, "split": args.split,
              "fusion": "none" if args.raw_direct else args.fusion,
              "detector": args.detector, "sampling": args.sampling,
              "seed": args.seed,
              "views": [name for _, name, _ in selected],
              "images": len(test_images), "test_images": len(test_images),
              "complete_inputs": complete, "metric_updates": updates,
              "mAP50": float(result["map_50"]), "mAP50_95": float(result["map"])}
    (output / "wbf_metrics.json").write_text(json.dumps(report, indent=2))
    (output / "wbf_predictions.json").write_text(json.dumps(predictions))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
