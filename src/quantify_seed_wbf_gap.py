"""Match WBF detections to complementarity GT IDs and quantify per-seed gaps."""

import argparse
import json
from pathlib import Path

import pandas as pd

from check import classify_objects
from check_wbf import iou
from dataset_config import load_classes


ROOT = Path(__file__).resolve().parent


def gt_key(row):
    return str(row.sub_folder), str(row.image_id), int(row.gt_id)


def recovered_ids(objects, prediction_file, confidence, iou_threshold, classes):
    predictions = json.loads(prediction_file.read_text())
    recovered = set()
    true_positives = false_positives = 0
    matched_ious = []
    for item in predictions:
        relative = Path(item["image"])
        image_objects = objects[
            (objects["sub_folder"].astype(str) == relative.parent.as_posix()) &
            (objects["image_id"].astype(str) == relative.name)
        ]
        if image_objects.empty:
            continue
        used = set()
        candidates = sorted(zip(item["scores"], item["boxes"], item["labels"]),
                            reverse=True)
        for score, box, label in candidates:
            if score < confidence:
                continue
            class_name = classes[int(label)]
            matches = []
            for index, row in image_objects.iterrows():
                if index in used or str(row["class"]) != class_name:
                    continue
                gt_box = [row.x1, row.y1, row.x2, row.y2]
                matches.append((iou(box, gt_box), index))
            if matches:
                best_iou, index = max(matches)
                if best_iou >= iou_threshold:
                    used.add(index)
                    recovered.add(gt_key(image_objects.loc[index]))
                    true_positives += 1
                    matched_ious.append(best_iou)
                    continue
            false_positives += 1
    total_gt = len(objects)
    false_negatives = total_gt - true_positives
    return recovered, {
        "wbf_tp": true_positives,
        "wbf_fp": false_positives,
        "wbf_fn": false_negatives,
        "wbf_precision": (true_positives / (true_positives + false_positives)
                          if true_positives + false_positives else 0.0),
        "wbf_recall": true_positives / total_gt if total_gt else 0.0,
        "wbf_mean_iou": (sum(matched_ious) / len(matched_ious)
                         if matched_ious else 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--pareto-root", type=Path,
                        default=ROOT / "experiments/exdark/pareto")
    parser.add_argument("--exposure-root", type=Path,
                        default=ROOT / "experiments/exdark/exposure")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments/exdark/seed_summary")
    parser.add_argument("--dataset-root", type=Path,
                        default=ROOT / "datasets/exdark")
    args = parser.parse_args()
    classes = load_classes(args.dataset_root)

    conf_name = f"conf_{args.confidence:.2f}".replace(".", "p")
    conditions = (("P", "Pareto", args.pareto_root),
                  ("E", "Exposure", args.exposure_root))
    rows = []
    for prefix, condition, experiment in conditions:
        for seed in args.seeds:
            complementarity = (experiment / "complementarity/seeds" / f"seed_{seed}" /
                               "raw_enhanced" / args.sampling / "both" / conf_name /
                               "per_object_complementarity.csv")
            predictions = (experiment / "wbf/seeds" / f"seed_{seed}" /
                           "raw_enhanced" / args.sampling / "both" /
                           "wbf_predictions.json")
            if not complementarity.is_file():
                raise FileNotFoundError(f"Missing complementarity CSV: {complementarity}")
            if not predictions.is_file():
                raise FileNotFoundError(f"Missing WBF predictions: {predictions}")

            objects, _views, only_name = classify_objects(pd.read_csv(complementarity))
            object_keys = pd.Series([gt_key(row) for _, row in objects.iterrows()],
                                    index=objects.index)
            oracle = set(object_keys[objects.recovery_group != "Neither"])
            enhanced_only = set(object_keys[objects.recovery_group == only_name])
            wbf, detection_metrics = recovered_ids(
                objects, predictions, args.confidence, args.iou, classes)
            survived = enhanced_only & wbf
            row = {
                "condition": condition,
                "seed": seed,
                "label": f"{prefix}-seed{seed}",
                "oracle_union": len(oracle),
                "wbf_recovered": len(wbf),
                "oracle_recovered_by_wbf": len(oracle & wbf),
                "oracle_missed_by_wbf": len(oracle - wbf),
                "wbf_not_in_oracle": len(wbf - oracle),
                "enhanced_only_before_wbf": len(enhanced_only),
                "enhanced_only_survived_wbf": len(survived),
                "enhanced_only_lost_wbf": len(enhanced_only - wbf),
                "enhanced_only_retention_pct":
                    100.0 * len(survived) / len(enhanced_only) if enhanced_only else 0.0,
                "confidence": args.confidence,
                "iou": args.iou,
            }
            row.update(detection_metrics)
            rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"seed_wbf_gap_{conf_name}"
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / f"{stem}.csv", index=False)
    (args.output_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2))
    columns = ["label", "wbf_tp", "wbf_fp", "wbf_precision", "wbf_recall",
               "wbf_mean_iou", "oracle_union", "wbf_recovered",
               "enhanced_only_before_wbf", "enhanced_only_survived_wbf",
               "enhanced_only_retention_pct"]
    print(frame[columns].to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"Saved per-seed WBF gap results to {args.output_dir / (stem + '.csv')}")


if __name__ == "__main__":
    main()
