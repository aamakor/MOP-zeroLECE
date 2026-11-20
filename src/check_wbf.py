"""Count distinct GT objects recovered by saved WBF predictions."""
import argparse
import json
from pathlib import Path

from dataset_config import load_classes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def ground_truth(dataset_root, relative, class_ids):
    path = dataset_root / "Groundtruth" / relative.parent / f"{relative.stem}.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    objects = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] not in class_ids:
            continue
        x, y, width, height = map(float, parts[1:5])
        if width > 0 and height > 0:
            objects.append((class_ids[parts[0]], [x, y, x + width, y + height]))
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    prediction_file = args.results_dir / "wbf_predictions.json"
    if not prediction_file.is_file():
        raise FileNotFoundError(
            f"Missing {prediction_file}. Run wbf_ensemble.py first.")
    classes = load_classes(args.dataset_root)
    class_ids = {name: index for index, name in enumerate(classes)}
    predictions = json.loads(prediction_file.read_text())
    available = recovered = predictions_kept = 0
    for item in predictions:
        relative = Path(item["image"])
        objects = ground_truth(args.dataset_root, relative, class_ids)
        available += len(objects)
        used = set()
        candidates = sorted(zip(item["scores"], item["boxes"], item["labels"]),
                            reverse=True)
        for score, box, label in candidates:
            if score < args.conf:
                continue
            predictions_kept += 1
            matches = [(iou(box, gt_box), index) for index, (gt_label, gt_box)
                       in enumerate(objects) if index not in used and gt_label == int(label)]
            if matches:
                overlap, index = max(matches)
                if overlap >= args.iou:
                    used.add(index)
        recovered += len(used)
    report = {
        "confidence": args.conf, "iou": args.iou,
        "gt_objects_available": available,
        "gt_objects_recovered": recovered,
        "gt_objects_missed": available - recovered,
        "recovery": recovered / available if available else 0.0,
        "predictions_at_confidence": predictions_kept,
    }
    output = args.results_dir / "wbf_recovery.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
