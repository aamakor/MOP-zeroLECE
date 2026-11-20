"""Diagnose oracle-to-WBF losses, confidence ranking, and localization."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_config import load_classes


KEYS = ["sub_folder", "image_id", "gt_id"]
METHODS = ("pareto", "exposure")


def iou(box_a, box_b):
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_gt(path, class_ids):
    frame = pd.read_csv(path)
    missing = [column for column in [*KEYS, "class", "x1", "y1", "x2", "y2", "raw"]
               if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing GT columns in {path}: {missing}")
    view_columns = list(frame.columns[frame.columns.get_loc("raw") + 1:])
    if not view_columns:
        raise ValueError(f"No enhanced-view columns in {path}")
    unknown = sorted(set(frame["class"]) - set(class_ids))
    if unknown:
        raise ValueError(f"Unknown classes in {path}: {unknown}")
    frame = frame.copy()
    frame["class_id"] = frame["class"].map(class_ids)
    frame["oracle_recovered"] = (
        frame["raw"].astype(bool) | frame[view_columns].astype(bool).any(axis=1))
    return frame, view_columns


def prediction_rows(path):
    rows = []
    for item in json.loads(path.read_text()):
        relative = Path(item["image"])
        if len(item["boxes"]) != len(item["scores"]) or len(item["boxes"]) != len(item["labels"]):
            raise ValueError(f"Mismatched prediction arrays in {path}: {item['image']}")
        for box, score, label in zip(item["boxes"], item["scores"], item["labels"]):
            rows.append({
                "sub_folder": relative.parent.as_posix(),
                "image_id": relative.name,
                "box": [float(value) for value in box],
                "score": float(score),
                "class_id": int(label),
            })
    return rows


def match_predictions(gt, predictions, iou_threshold, confidence=None):
    """Greedily match predictions by confidence within image and class."""
    groups = {}
    for (folder, image), group in gt.groupby(["sub_folder", "image_id"], sort=False):
        by_class = {}
        for class_id, objects in group.groupby("class_id", sort=False):
            by_class[int(class_id)] = {
                "boxes": objects[["x1", "y1", "x2", "y2"]].to_numpy(float),
                "keys": [(str(row.sub_folder), str(row.image_id), int(row.gt_id))
                         for row in objects.itertuples()],
            }
        groups[(str(folder), str(image))] = by_class
    by_image = {}
    for prediction in predictions:
        if confidence is not None and prediction["score"] < confidence:
            continue
        by_image.setdefault((prediction["sub_folder"], prediction["image_id"]), []).append(prediction)
    records, matched_keys = [], set()
    for image_key, image_predictions in by_image.items():
        objects = groups.get(image_key, {})
        used = {class_id: np.zeros(len(items["boxes"]), dtype=bool)
                for class_id, items in objects.items()}
        for prediction in sorted(image_predictions, key=lambda item: item["score"], reverse=True):
            class_id = prediction["class_id"]
            class_objects = objects.get(class_id)
            best_overlap, best_index = 0.0, None
            if class_objects is not None:
                available = ~used[class_id]
                if available.any():
                    boxes = class_objects["boxes"]
                    box = np.asarray(prediction["box"], dtype=float)
                    x1 = np.maximum(box[0], boxes[:, 0])
                    y1 = np.maximum(box[1], boxes[:, 1])
                    x2 = np.minimum(box[2], boxes[:, 2])
                    y2 = np.minimum(box[3], boxes[:, 3])
                    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
                    pred_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                    gt_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * \
                        np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
                    overlaps = intersection / np.maximum(pred_area + gt_area - intersection, 1e-12)
                    overlaps[~available] = -1.0
                    best_index = int(np.argmax(overlaps))
                    best_overlap = float(overlaps[best_index])
            matched = best_index is not None and best_overlap >= iou_threshold
            record = {**prediction, "tp": int(matched), "fp": int(not matched),
                      "matched_iou": best_overlap if matched else np.nan, "gt_key": None}
            if matched:
                used[class_id][best_index] = True
                key = class_objects["keys"][best_index]
                matched_keys.add(key)
                record["gt_key"] = key
            records.append(record)
    return records, matched_keys


def interpolated_curve(records, total_gt, recall_grid):
    if not records:
        return np.zeros_like(recall_grid), 0.0
    ordered = sorted(records, key=lambda item: item["score"], reverse=True)
    tp = np.cumsum([item["tp"] for item in ordered], dtype=float)
    fp = np.cumsum([item["fp"] for item in ordered], dtype=float)
    recall = tp / total_gt if total_gt else np.zeros_like(tp)
    precision = tp / np.maximum(tp + fp, 1.0)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    interpolated = np.array([
        envelope[recall >= level].max() if np.any(recall >= level) else 0.0
        for level in recall_grid
    ])
    return interpolated, float(interpolated.mean())


def ranking_diagnostic(gt, predictions, iou_threshold, class_names, recall_grid):
    records, _ = match_predictions(gt, predictions, iou_threshold)
    curves, aps = [], []
    for class_id, class_name in enumerate(class_names):
        class_records = [item for item in records if item["class_id"] == class_id]
        total_gt = int((gt["class_id"] == class_id).sum())
        if total_gt == 0:
            continue
        curve, ap = interpolated_curve(class_records, total_gt, recall_grid)
        curves.append(curve)
        aps.append(ap)
    macro_curve = np.mean(curves, axis=0) if curves else np.zeros_like(recall_grid)
    true_records = [item for item in records if item["tp"]]
    false_records = [item for item in records if item["fp"]]
    return {
        "AP": float(np.mean(aps)) if aps else 0.0,
        "curve": macro_curve,
        "tp": len(true_records),
        "fp": len(false_records),
        "tp_score_mean": float(np.mean([item["score"] for item in true_records]))
        if true_records else np.nan,
        "fp_score_mean": float(np.mean([item["score"] for item in false_records]))
        if false_records else np.nan,
        "matched_iou_mean": float(np.mean([item["matched_iou"] for item in true_records]))
        if true_records else np.nan,
        "matched_iou_median": float(np.median([item["matched_iou"] for item in true_records]))
        if true_records else np.nan,
    }


def sample_std(series):
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    class_names = load_classes(args.dataset_root)
    class_ids = {name: index for index, name in enumerate(class_names)}
    output = args.output_dir or args.shared_root / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    recall_grid = np.linspace(0.0, 1.0, 101)
    recovery_rows, quality_rows, curve_rows, lost_rows = [], [], [], []

    for seed in args.seeds:
        for method in METHODS:
            gt_path = (args.shared_root / "cross_method_exclusivity" / f"seed_{seed}" /
                       method / "per_object_complementarity.csv")
            prediction_path = (args.shared_root / "wbf" / f"seed_{seed}" /
                               method / "wbf_predictions.json")
            if not gt_path.is_file():
                raise FileNotFoundError(gt_path)
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            gt, view_columns = load_gt(gt_path, class_ids)
            predictions = prediction_rows(prediction_path)

            threshold_records, recovered = match_predictions(
                gt, predictions, args.iou, args.confidence)
            oracle = {tuple(item) for item in gt.loc[gt.oracle_recovered, KEYS].itertuples(index=False, name=None)}
            retained = oracle & recovered
            lost = oracle - recovered
            novel = recovered - oracle
            tp = sum(item["tp"] for item in threshold_records)
            fp = sum(item["fp"] for item in threshold_records)
            recovery_rows.append({
                "dataset": args.dataset_root.name, "seed": seed,
                "method": method.title(), "confidence": args.confidence,
                "iou": args.iou, "N_GT": len(gt), "views": len(view_columns),
                "oracle_recovered": len(oracle), "wbf_recovered": len(recovered),
                "oracle_retained_by_wbf": len(retained),
                "oracle_lost_after_wbf": len(lost),
                "wbf_recovered_outside_oracle": len(novel),
                "oracle_retention_pct": 100.0 * len(retained) / len(oracle) if oracle else 0.0,
                "wbf_tp": tp, "wbf_fp": fp,
                "wbf_precision": tp / (tp + fp) if tp + fp else 0.0,
                "wbf_recall": len(recovered) / len(gt) if len(gt) else 0.0,
            })
            lost_frame = gt.set_index(KEYS).loc[list(lost)].reset_index() if lost else gt.iloc[0:0]
            for _, row in lost_frame.iterrows():
                lost_rows.append({
                    "dataset": args.dataset_root.name, "seed": seed,
                    "method": method.title(), "sub_folder": row.sub_folder,
                    "image_id": row.image_id, "gt_id": int(row.gt_id),
                    "class": row["class"], "raw_recovered": int(bool(row.raw)),
                    "enhanced_recovered": int(bool(row[view_columns].astype(bool).any())),
                    "x1": row.x1, "y1": row.y1, "x2": row.x2, "y2": row.y2,
                })

            diagnostics = {}
            for threshold in (0.50, 0.75):
                diagnostic = ranking_diagnostic(
                    gt, predictions, threshold, class_names, recall_grid)
                diagnostics[threshold] = diagnostic
                for recall, precision in zip(recall_grid, diagnostic["curve"]):
                    curve_rows.append({
                        "dataset": args.dataset_root.name, "seed": seed,
                        "method": method.title(), "iou": threshold,
                        "recall": recall, "precision": precision,
                    })
            at_50 = diagnostics[0.50]
            quality_rows.append({
                "dataset": args.dataset_root.name, "seed": seed,
                "method": method.title(), "AP50": diagnostics[0.50]["AP"],
                "AP75": diagnostics[0.75]["AP"],
                "AP50_minus_AP75": diagnostics[0.50]["AP"] - diagnostics[0.75]["AP"],
                "TP_all_scores_at_IoU50": at_50["tp"],
                "FP_all_scores_at_IoU50": at_50["fp"],
                "TP_score_mean": at_50["tp_score_mean"],
                "FP_score_mean": at_50["fp_score_mean"],
                "matched_IoU_mean": at_50["matched_iou_mean"],
                "matched_IoU_median": at_50["matched_iou_median"],
            })

    recovery = pd.DataFrame(recovery_rows)
    quality = pd.DataFrame(quality_rows)
    curves = pd.DataFrame(curve_rows)
    recovery.to_csv(output / "oracle_vs_wbf_by_seed.csv", index=False)
    pd.DataFrame(lost_rows).to_csv(output / "oracle_objects_lost_after_wbf.csv", index=False)
    quality.to_csv(output / "wbf_ap_localization_by_seed.csv", index=False)
    curves.to_csv(output / "wbf_pr_curves_by_seed.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
        for axis, threshold in zip(axes, (0.50, 0.75)):
            selected = curves[curves["iou"] == threshold]
            for method, group in selected.groupby("method", sort=False):
                mean_curve = group.groupby("recall", sort=True)["precision"].mean()
                axis.plot(mean_curve.index, mean_curve.values, label=method)
            axis.set_title(f"IoU = {threshold:.2f}")
            axis.set_xlabel("Recall")
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Interpolated precision")
        axes[1].legend()
        figure.suptitle(args.dataset_root.name)
        figure.tight_layout()
        figure.savefig(output / "wbf_pr_curves.png", dpi=200)
        plt.close(figure)
    except ImportError:
        print("matplotlib is unavailable; skipping wbf_pr_curves.png")

    summary_rows = []
    combined = recovery.merge(quality, on=["dataset", "seed", "method"])
    metrics = ["oracle_recovered", "wbf_recovered", "oracle_lost_after_wbf",
               "oracle_retention_pct", "wbf_fp", "wbf_precision", "wbf_recall",
               "AP50", "AP75", "AP50_minus_AP75", "TP_score_mean",
               "FP_score_mean", "matched_IoU_mean", "matched_IoU_median"]
    for method, group in combined.groupby("method", sort=False):
        row = {"dataset": args.dataset_root.name, "method": method,
               "runs": len(group), "confidence": args.confidence, "iou": args.iou}
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = sample_std(group[metric])
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(output / "wbf_diagnostics_summary.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"Saved WBF diagnostics to {output}")


if __name__ == "__main__":
    main()
