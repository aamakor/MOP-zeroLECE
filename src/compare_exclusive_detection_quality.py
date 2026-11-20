"""Compare false positives and localization of Pareto-only vs Exposure-only GT recoveries."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from check import classify_objects
from check_wbf import iou
from wbf_ensemble import IMAGE_EXTS, enhanced_views, matching_image
from dataset_config import load_classes
from detector_backend import (ARCHITECTURES, architecture_root, load_detector,
                              run_name, training_root)


ROOT = Path(__file__).resolve().parent


def evaluate_condition(condition, prefix, experiment, seeds, sampling,
                       confidence, iou_threshold, imgsz, device, classes,
                       architecture):
    conf_name = f"conf_{confidence:.2f}".replace(".", "p")
    detector_experiment = architecture_root(experiment, architecture)
    summaries, details = [], []
    for seed in seeds:
        csv_path = (detector_experiment / "complementarity/seeds" / f"seed_{seed}" /
                    "raw_enhanced" / sampling / "both" / conf_name /
                    "per_object_complementarity.csv")
        model_path = (training_root(experiment, architecture) / "seeds" /
                      f"seed_{seed}" / "raw_enhanced" / sampling /
                      run_name(architecture) / "weights/best.pt")
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing complementarity CSV: {csv_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing {architecture} checkpoint: {model_path}")

        objects, _view_columns, only_name = classify_objects(pd.read_csv(csv_path))
        enhanced_only = objects[objects.recovery_group == only_name]
        groups = {(str(folder), str(image)): frame for (folder, image), frame in
                  objects.groupby(["sub_folder", "image_id"])}
        exclusive_keys = {(str(row.sub_folder), str(row.image_id), int(row.gt_id))
                          for _, row in enhanced_only.iterrows()}
        best = {}
        tp = fp = prediction_count = image_views = 0
        model = load_detector(architecture, model_path)
        data_root = experiment / "yolo"
        raw_root = data_root / "raw/images/test"
        views = enhanced_views(data_root)

        raw_images = sorted(path for path in raw_root.rglob("*")
                            if path.is_file() and path.suffix in IMAGE_EXTS)
        for raw_image in tqdm(raw_images, desc=f"{prefix}-seed{seed}", unit="image"):
            image_key = (raw_image.parent.name, raw_image.name)
            image_objects = groups.get(image_key)
            if image_objects is None:
                continue
            for index, view_name, folder in views:
                candidate = matching_image(folder / raw_image.parent.name, raw_image, index)
                if candidate is None:
                    continue
                result = model.predict(str(candidate), conf=0.001, imgsz=imgsz,
                                       device=device, verbose=False)[0]
                image_views += 1
                if result.boxes is None:
                    continue
                predictions = sorted(zip(result.boxes.conf.tolist(),
                                         result.boxes.xyxy.tolist(),
                                         result.boxes.cls.int().tolist()), reverse=True)
                used = set()
                for score, box, label in predictions:
                    if score < confidence:
                        continue
                    prediction_count += 1
                    matches = []
                    for row_index, row in image_objects.iterrows():
                        if row_index in used or str(row["class"]) != classes[int(label)]:
                            continue
                        overlap = iou(box, [row.x1, row.y1, row.x2, row.y2])
                        matches.append((overlap, row_index))
                    if not matches:
                        fp += 1
                        continue
                    overlap, row_index = max(matches)
                    if overlap < iou_threshold:
                        fp += 1
                        continue
                    tp += 1
                    used.add(row_index)
                    row = image_objects.loc[row_index]
                    key = (image_key[0], image_key[1], int(row.gt_id))
                    if key in exclusive_keys and (key not in best or overlap > best[key][0]):
                        best[key] = (overlap, float(score), view_name, str(row["class"]))

        for key in sorted(exclusive_keys):
            match = best.get(key)
            details.append({"condition": condition, "seed": seed,
                            "label": f"{prefix}-seed{seed}", "sub_folder": key[0],
                            "image_id": key[1], "gt_id": key[2],
                            "matched_after_rerun": int(match is not None),
                            "best_iou": match[0] if match else np.nan,
                            "confidence": match[1] if match else np.nan,
                            "best_view": match[2] if match else "",
                            "class": match[3] if match else ""})
        ious = [value[0] for value in best.values()]
        summaries.append({
            "condition": condition, "seed": seed, "label": f"{prefix}-seed{seed}",
            "enhanced_view_predictions": prediction_count,
            "enhanced_view_true_positives": tp,
            "enhanced_view_false_positives": fp,
            "enhanced_view_precision": tp / prediction_count if prediction_count else 0.0,
            "false_positives_per_image_view": fp / image_views if image_views else 0.0,
            "enhanced_only_objects": len(exclusive_keys),
            "enhanced_only_matched": len(best),
            "enhanced_only_iou_mean": float(np.mean(ious)) if ious else np.nan,
            "enhanced_only_iou_median": float(np.median(ious)) if ious else np.nan,
            "enhanced_only_iou_std": float(np.std(ious, ddof=1)) if len(ious) > 1 else 0.0,
        })
    return summaries, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--pareto-root", type=Path,
                        default=ROOT / "experiments/exdark/pareto")
    parser.add_argument("--exposure-root", type=Path,
                        default=ROOT / "experiments/exdark/exposure")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dataset-root", type=Path,
                        default=ROOT / "datasets/exdark")
    args = parser.parse_args()
    args.output_dir = args.output_dir or (
        args.pareto_root.parent /
        ("seed_summary" if args.architecture == "yolo11n"
         else f"{args.architecture}/seed_summary"))
    classes = load_classes(args.dataset_root)

    summaries, details = [], []
    for condition, prefix, experiment in (("Pareto", "P", args.pareto_root),
                                           ("Exposure", "E", args.exposure_root)):
        condition_summary, condition_details = evaluate_condition(
            condition, prefix, experiment, args.seeds, args.sampling,
            args.confidence, args.iou, args.imgsz, args.device, classes,
            args.architecture)
        summaries.extend(condition_summary)
        details.extend(condition_details)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    conf_name = f"conf_{args.confidence:.2f}".replace(".", "p")
    summary = pd.DataFrame(summaries)
    detail = pd.DataFrame(details)
    summary.to_csv(args.output_dir / f"exclusive_detection_quality_{conf_name}.csv", index=False)
    detail.to_csv(args.output_dir / f"exclusive_detection_details_{conf_name}.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    summary.boxplot(column="enhanced_view_precision", by="condition", ax=axes[0])
    detail.dropna(subset=["best_iou"]).boxplot(column="best_iou", by="condition", ax=axes[1])
    axes[0].set_title("Enhanced-view precision across seeds")
    axes[1].set_title("Enhanced-only matched IoU")
    axes[0].set_ylabel("Precision")
    axes[1].set_ylabel("IoU")
    figure.suptitle("")
    figure.tight_layout()
    figure.savefig(args.output_dir / f"exclusive_detection_quality_{conf_name}.png", dpi=300)
    plt.close(figure)

    columns = ["label", "enhanced_view_precision", "enhanced_view_false_positives",
               "enhanced_only_objects", "enhanced_only_iou_mean",
               "enhanced_only_iou_median"]
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
