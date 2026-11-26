"""Evaluate one frozen validation-selected Pareto subset on the test split.

This script never performs preference selection.  It reads the selection made
by ``select_pareto_preferences.py``, uses the same frozen detector and WBF
settings, and evaluates that configuration once on the held-out test split.
"""

import argparse
import json
from pathlib import Path

from dataset_config import load_classes
from detector_backend import ARCHITECTURES, load_detector
from select_pareto_preferences import pareto_yolo_root
from validation_guided_view_selection import (
    evaluate,
    load_split_predictions,
    load_targets,
    release_model,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True,
                        help="Frozen selected_preference_subset.json file.")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Defaults to model_path recorded in the selection file.")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--inference-conf", type=float, default=0.001)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--compare-all-views", action="store_true",
        help=("Also evaluate Raw plus the complete Pareto view set using the "
              "same frozen detector and WBF settings."),
    )
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    selection = json.loads(selection_path.read_text())
    if selection.get("selection_split") != "validation":
        raise ValueError("The supplied selection was not created on validation.")
    if selection.get("test_split_accessed") is not False:
        raise ValueError("The supplied selection is not marked test-blind.")
    selected = list(selection.get("selected_views", []))
    if not selected:
        raise ValueError("The frozen selection contains no Pareto view.")

    architecture = args.architecture or selection["architecture"]
    model_path = (args.model_path or Path(selection["model_path"])).resolve()
    recorded_wbf = selection.get("wbf", {})
    args.wbf_iou = float(recorded_wbf.get("iou", 0.55))
    args.skip_box_thr = float(recorded_wbf.get("candidate_score", 0.001))

    data_root = pareto_yolo_root(args.pareto_root)
    output = (args.output_dir.resolve() if args.output_dir else
              selection_path.parent / "held_out_test")
    output.mkdir(parents=True, exist_ok=True)

    classes = load_classes(args.dataset_root.resolve())
    class_ids = {name: index for index, name in enumerate(classes)}
    model = load_detector(architecture, model_path)
    predictions, raw_paths, _ = load_split_predictions(
        model, data_root, "pareto", "test", output / "prediction_cache", args,
        selected_views=None if args.compare_all_views else set(selected),
    )
    release_model(model)
    missing = sorted(set(selected) - set(predictions))
    if missing:
        raise FileNotFoundError(f"Selected test views were not exported: {missing}")
    targets = load_targets(args.dataset_root.resolve(), raw_paths, class_ids)

    raw_metrics, _ = evaluate(predictions, targets, ["Raw"], args)
    selected_metrics, _ = evaluate(predictions, targets, ["Raw", *selected], args)
    all_views = sorted(name for name in predictions if name != "Raw")
    all_view_metrics = None
    if args.compare_all_views:
        all_view_metrics, _ = evaluate(
            predictions, targets, ["Raw", *all_views], args
        )
    result = {
        "selection_file": str(selection_path),
        "selection_split": "validation",
        "evaluation_split": "test",
        "architecture": architecture,
        "model_path": str(model_path),
        "selected_views": selected,
        "fusion_views": ["Raw", *selected],
        "wbf": {
            "iou": args.wbf_iou,
            "candidate_score": args.skip_box_thr,
            "equal_weights": True,
            "class_wise": True,
        },
        "raw_test_metrics": raw_metrics,
        "selected_test_metrics": selected_metrics,
        "all_pareto_views": all_views if args.compare_all_views else None,
        "all_view_test_metrics": all_view_metrics,
    }
    (output / "selected_test_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    print(f"Saved held-out selected-subset result to {output}")


if __name__ == "__main__":
    main()
