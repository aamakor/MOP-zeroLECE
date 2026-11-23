"""Evaluate validation-guided shared-detector WBF subsets.

For each shared-detector seed, this script searches every non-empty Pareto and
Exposure view subset on the validation split. It retains the best subset of each
method at every view budget using mAP50:95, chooses one common budget from the
mean Pareto/Exposure validation score, and evaluates the two frozen subsets once
on the test split. Raw is included in every WBF candidate.

This controlled experiment tests whether removing weak or redundant views helps
WBF preserve the complementary detections available in Pareto representations,
while giving the Exposure control the same number of enhanced views. It answers:
Can WBF use Pareto complementarity better after weak or redundant views are
removed, and does Pareto outperform an equally budgeted Exposure control?
"""

import argparse
import gc
import itertools
import json
import os
import re
from pathlib import Path

# Configure the allocator before torch initializes CUDA.  This reduces failures
# caused by fragmented reserved blocks during repeated per-view inference.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pandas as pd
import torch
from ensemble_boxes import weighted_boxes_fusion
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

from dataset_config import load_classes
from detector_backend import ARCHITECTURES, load_detector, run_name
from wbf_ensemble import IMAGE_EXTS, ground_truth, matching_image, view_name


ROOT = Path(__file__).resolve().parent
METHODS = ("pareto", "exposure")


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def enhanced_views(data_root, split):
    views = []
    for path in (data_root / "enhanced").glob("yolo_enhanced_*"):
        try:
            index = int(path.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        folder = path / "images" / split
        if folder.is_dir():
            views.append((index, view_name(data_root, index), folder))
    return sorted(views)


def raw_images(data_root, split):
    root = data_root / "raw/images" / split
    images = sorted(path for path in root.rglob("*")
                    if path.is_file() and path.suffix in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f"No {split} images below {root}")
    return root, images


def predict_view(model, paths, relatives, output, args):
    if output.is_file():
        return json.loads(output.read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.json")
    rows = json.loads(partial.read_text()) if partial.is_file() else []
    if len(paths) != len(relatives):
        raise ValueError("Prediction paths and relative image names must have equal length.")
    if len(rows) > len(paths):
        raise ValueError(f"Partial prediction cache has too many rows: {partial}")
    for position, row in enumerate(rows):
        expected = relatives[position].as_posix()
        if row.get("image") != expected:
            raise ValueError(
                f"Partial cache order mismatch at row {position}: "
                f"expected {expected}, found {row.get('image')}"
            )
    batch_size = max(1, int(args.batch))
    with torch.inference_mode():
        progress = tqdm(total=len(paths), initial=len(rows), desc=f"Predict {output.stem}")
        for start in range(len(rows), len(paths), batch_size):
            chunk_paths = paths[start:start + batch_size]
            chunk_relatives = relatives[start:start + batch_size]
            # Ultralytics can treat a complete Python list as one in-memory
            # source batch.  Explicit chunking makes --batch an actual upper
            # bound instead of passing the full validation split at once.
            results = model.predict(
                [str(path) for path in chunk_paths], conf=args.inference_conf,
                imgsz=args.imgsz, device=args.device, batch=batch_size,
                workers=args.workers, verbose=False, stream=True)
            produced = 0
            for relative, result in zip(chunk_relatives, results):
                height, width = result.orig_shape
                boxes = result.boxes
                rows.append({
                    "image": relative.as_posix(),
                    "height": int(height), "width": int(width),
                    "boxes": boxes.xyxy.cpu().tolist() if boxes is not None else [],
                    "scores": boxes.conf.cpu().tolist() if boxes is not None else [],
                    "labels": boxes.cls.int().cpu().tolist() if boxes is not None else [],
                })
                produced += 1
                progress.update(1)
                if len(rows) % 25 == 0:
                    partial.write_text(json.dumps(rows))
            if produced != len(chunk_paths):
                progress.close()
                raise RuntimeError(
                    f"Detector returned {produced} results for a chunk of "
                    f"{len(chunk_paths)} images."
                )
            del results
        progress.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    output.write_text(json.dumps(rows))
    partial.unlink(missing_ok=True)
    return rows


def release_model(model):
    """Release detector CUDA storage before CPU-only subset evaluation."""
    try:
        model.model.to("cpu")
    except (AttributeError, RuntimeError):
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_split_predictions(model, data_root, method, split, cache, args,
                           selected_views=None):
    raw_root, raw_paths = raw_images(data_root, split)
    relatives = [path.relative_to(raw_root) for path in raw_paths]
    raw_cache = cache / split / "raw.json"
    predictions = {"Raw": predict_view(model, raw_paths, relatives, raw_cache, args)}
    for index, name, folder in enhanced_views(data_root, split):
        if selected_views is not None and name not in selected_views:
            continue
        paths = []
        for raw, relative in zip(raw_paths, relatives):
            candidate = matching_image(folder / relative.parent, raw, index)
            if candidate is None:
                raise FileNotFoundError(
                    f"Missing {method} {name} {split} image for {relative}")
            paths.append(candidate)
        path = cache / split / method / f"{safe_name(name)}.json"
        predictions[name] = predict_view(model, paths, relatives, path, args)
    return predictions, raw_paths, relatives


def load_targets(dataset_root, raw_paths, class_ids):
    targets = []
    for image in raw_paths:
        sample = cv2.imread(str(image))
        if sample is None:
            raise ValueError(f"Cannot decode {image}")
        height, width = sample.shape[:2]
        boxes, labels = ground_truth(dataset_root, image, width, height, class_ids)
        targets.append({"boxes": boxes, "labels": labels})
    return targets


def fuse_image(view_rows, selected, position, wbf_iou, skip_box_thr):
    if selected == ["Raw"]:
        item = view_rows["Raw"][position]
        return {"boxes": item["boxes"], "scores": item["scores"],
                "labels": item["labels"]}
    boxes, scores, labels = [], [], []
    height = view_rows["Raw"][position]["height"]
    width = view_rows["Raw"][position]["width"]
    for name in selected:
        item = view_rows[name][position]
        valid_boxes, valid_scores, valid_labels = [], [], []
        for box, score, label in zip(item["boxes"], item["scores"], item["labels"]):
            normalized = [
                min(1.0, max(0.0, box[0] / width)),
                min(1.0, max(0.0, box[1] / height)),
                min(1.0, max(0.0, box[2] / width)),
                min(1.0, max(0.0, box[3] / height)),
            ]
            if normalized[2] <= normalized[0] or normalized[3] <= normalized[1]:
                continue
            valid_boxes.append(normalized)
            valid_scores.append(score)
            valid_labels.append(label)
        boxes.append(valid_boxes)
        scores.append(valid_scores)
        labels.append(valid_labels)
    if not any(boxes):
        return {"boxes": [], "scores": [], "labels": []}
    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes, scores, labels, iou_thr=wbf_iou, skip_box_thr=skip_box_thr)
    absolute = [[box[0] * width, box[1] * height,
                 box[2] * width, box[3] * height] for box in fused_boxes]
    return {"boxes": absolute, "scores": fused_scores.tolist(),
            "labels": fused_labels.astype(int).tolist()}


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def recovery(predictions, targets, confidence, iou_threshold):
    recovered, fp = set(), 0
    for image_index, (prediction, target) in enumerate(zip(predictions, targets)):
        used = set()
        candidates = sorted(zip(prediction["scores"], prediction["boxes"],
                                prediction["labels"]), reverse=True)
        for score, box, label in candidates:
            if score < confidence:
                continue
            matches = [(box_iou(box, gt_box), index)
                       for index, (gt_box, gt_label) in enumerate(
                           zip(target["boxes"], target["labels"]))
                       if index not in used and int(gt_label) == int(label)]
            if matches and max(matches)[0] >= iou_threshold:
                _, gt_index = max(matches)
                used.add(gt_index)
                recovered.add((image_index, gt_index))
            else:
                fp += 1
    return recovered, fp


def evaluate(view_rows, targets, selected, args):
    predictions = [fuse_image(view_rows, selected, position,
                              args.wbf_iou, args.skip_box_thr)
                   for position in range(len(targets))]
    metric = MeanAveragePrecision(
        box_format="xyxy", iou_type="bbox",
        iou_thresholds=[round(value / 100, 2) for value in range(50, 96, 5)])
    metric.update(
        [{"boxes": torch.tensor(item["boxes"], dtype=torch.float32).reshape(-1, 4),
          "scores": torch.tensor(item["scores"], dtype=torch.float32),
          "labels": torch.tensor(item["labels"], dtype=torch.int64)}
         for item in predictions],
        [{"boxes": torch.tensor(item["boxes"], dtype=torch.float32).reshape(-1, 4),
          "labels": torch.tensor(item["labels"], dtype=torch.int64)}
         for item in targets])
    values = metric.compute()
    recovered, fp = recovery(predictions, targets, args.confidence, args.match_iou)
    total_gt = sum(len(target["labels"]) for target in targets)
    true_positives = len(recovered)
    return {
        "mAP50": float(values["map_50"]),
        "mAP50_95": float(values["map"]),
        "precision": true_positives / max(true_positives + fp, 1),
        "recall": true_positives / max(total_gt, 1),
        "recovered_GT": true_positives, "false_positives": fp,
    }, recovered


def select_on_validation(view_rows, targets, method, seed, args):
    enhanced = [name for name in view_rows if name != "Raw"]
    raw_metrics, raw_recovered = evaluate(view_rows, targets, ["Raw"], args)
    diagnostics, searches, best = [], [], {}
    for name in enhanced:
        metrics, recovered = evaluate(view_rows, targets, ["Raw", name], args)
        diagnostics.append({
            "seed": seed, "method": method.title(), "view": name,
            "raw_included": True, "fusion_views": f"Raw;{name}",
            **metrics, "additional_GT_over_raw": len(recovered - raw_recovered),
            "delta_mAP50_95_over_raw": metrics["mAP50_95"] - raw_metrics["mAP50_95"],
        })
    for budget in range(1, len(enhanced) + 1):
        candidates = []
        subsets = list(itertools.combinations(enhanced, budget))
        for subset in tqdm(subsets, desc=f"{method} seed {seed} budget {budget}"):
            metrics, _ = evaluate(view_rows, targets, ["Raw", *subset], args)
            row = {"seed": seed, "method": method.title(), "budget": budget,
                   "views": ";".join(subset), "raw_included": True,
                   "fusion_views": ";".join(("Raw", *subset)), **metrics}
            searches.append(row)
            candidates.append(row)
        best[budget] = max(candidates, key=lambda row: row["mAP50_95"])
    return diagnostics, searches, best


def summarize(table, group_columns, metrics):
    rows = []
    for key, group in table.groupby(group_columns, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key))
        row["runs"] = len(group)
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True)
    parser.add_argument("--exposure-root", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--inference-conf", type=float, default=0.001)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--skip-box-thr", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output = args.output_dir or args.shared_root / "view_selection"
    output.mkdir(parents=True, exist_ok=True)
    classes = load_classes(args.dataset_root)
    class_ids = {name: index for index, name in enumerate(classes)}
    roots = {"pareto": args.pareto_root, "exposure": args.exposure_root}
    view_rows, search_rows, selected_rows, test_rows = [], [], [], []

    for seed in args.seeds:
        checkpoint = (args.shared_root / "yolo/training/seeds" / f"seed_{seed}" /
                      "raw_pareto_exposure/balanced_families" /
                      run_name(args.architecture) / "weights/best.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = load_detector(args.architecture, checkpoint)
        validation = {}
        for method in METHODS:
            data_root = roots[method] / "yolo"
            rows, raw_paths, _ = load_split_predictions(
                model, data_root, method, "val",
                output / "prediction_cache" / f"seed_{seed}", args)
            targets = load_targets(args.dataset_root, raw_paths, class_ids)
            validation[method] = (rows, targets)

        # All validation inference is now cached as CPU data.  Free the detector
        # before the exhaustive WBF/COCO metric search, which does not use CUDA.
        release_model(model)
        best_by_method = {}
        for method in METHODS:
            rows, targets = validation[method]
            diagnostics, searches, best = select_on_validation(
                rows, targets, method, seed, args)
            view_rows.extend(diagnostics)
            search_rows.extend(searches)
            best_by_method[method] = best

        budgets = sorted(set(best_by_method["pareto"]) & set(best_by_method["exposure"]))
        common_budget = max(
            budgets,
            key=lambda budget: ((best_by_method["pareto"][budget]["mAP50_95"] +
                                 best_by_method["exposure"][budget]["mAP50_95"]) / 2,
                                -budget))
        # Reload only for the selected test views.  Test inference remains a
        # single held-out evaluation and completed JSON caches are reused.
        model = load_detector(args.architecture, checkpoint)
        for method in METHODS:
            chosen = best_by_method[method][common_budget]
            selected = chosen["views"].split(";")
            selected_rows.append({
                "dataset": args.dataset_root.name, "seed": seed,
                "method": method.title(), "common_budget": common_budget,
                "selected_views": chosen["views"],
                "raw_included": True,
                "fusion_views": f"Raw;{chosen['views']}",
                "validation_mAP50": chosen["mAP50"],
                "validation_mAP50_95": chosen["mAP50_95"],
            })
            data_root = roots[method] / "yolo"
            test_predictions, raw_paths, _ = load_split_predictions(
                model, data_root, method, "test",
                output / "prediction_cache" / f"seed_{seed}", args,
                selected_views=set(selected))
            test_targets = load_targets(args.dataset_root, raw_paths, class_ids)
            metrics, _ = evaluate(test_predictions, test_targets,
                                  ["Raw", *selected], args)
            test_rows.append({
                "dataset": args.dataset_root.name, "seed": seed,
                "method": method.title(), "common_budget": common_budget,
                "selected_views": chosen["views"], "raw_included": True,
                "fusion_views": f"Raw;{chosen['views']}", **metrics,
            })
        release_model(model)

    view_table = pd.DataFrame(view_rows)
    view_table.insert(0, "dataset", args.dataset_root.name)
    search_table = pd.DataFrame(search_rows)
    search_table.insert(0, "dataset", args.dataset_root.name)
    view_table.to_csv(output / "validation_view_diagnostics.csv", index=False)
    search_table.to_csv(output / "validation_subset_search.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(output / "selected_subsets.csv", index=False)
    tests = pd.DataFrame(test_rows)
    tests.to_csv(output / "test_selected_wbf_by_seed.csv", index=False)
    summary = summarize(tests, ["dataset", "method"],
                        ["mAP50", "mAP50_95", "recovered_GT", "false_positives"])
    summary.insert(2, "raw_included", True)
    summary.to_csv(output / "test_selected_wbf_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved validation-guided view selection to {output}")


if __name__ == "__main__":
    main()
