"""Select Pareto preferences and a Raw-plus-view subset on validation only.

The script performs detector inference once per Raw/Pareto view, caches those
predictions, evaluates every Raw-plus-Pareto subset with WBF, and writes the
smallest subset within epsilon of the best validation score.  It never reads
or evaluates the test split.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_config import load_classes
from detector_backend import ARCHITECTURES, load_detector
from evaluate_shared_detector_wbf_subsets import (
    evaluate,
    load_split_predictions,
    load_targets,
    release_model,
)


ROOT = Path(__file__).resolve().parent
OBJECTIVES = ("TV", "SPA", "COL", "EXP", "CONT", "DET")
DEFAULT_PREFERENCES = [
    [0, -1, 0, -1, 0, -1],
    [-1, 0, -1, 0, 0, -1],
    [0, 0, 0, 0, -1, -1],
    [-1, -1, 0, 0, 0, -1],
]


def parse_preferences(value):
    stripped = value.lstrip()
    if stripped.startswith(("[", "{")):
        data = json.loads(value)
    else:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"Preference-library JSON not found: {path}")
        data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("preferences", data.get("candidate_preferences"))
    if not isinstance(data, list) or not data:
        raise ValueError("The preference library must be a non-empty JSON list.")
    preferences = []
    for index, preference in enumerate(data, start=1):
        if not isinstance(preference, list) or len(preference) != len(OBJECTIVES):
            raise ValueError(
                f"Preference {index} must contain {len(OBJECTIVES)} values "
                f"ordered as {OBJECTIVES}."
            )
        values = [float(item) for item in preference]
        if not any(item < 0 for item in values):
            raise ValueError(f"Preference {index} selects no objective: {values}")
        preferences.append(values)
    return preferences


def pareto_yolo_root(path):
    path = path.resolve()
    if (path / "enhanced").is_dir() and (path / "raw").is_dir():
        return path
    if (path / "yolo/enhanced").is_dir() and (path / "yolo/raw").is_dir():
        return path / "yolo"
    raise FileNotFoundError(
        f"Expected Raw and enhanced YOLO exports below {path} or {path / 'yolo'}"
    )


def view_sort_key(name):
    return (0, int(name[1:])) if name.startswith("P") and name[1:].isdigit() else (1, name)


def preference_metadata(views, preferences, data_root):
    ordered = sorted(views, key=view_sort_key)
    if len(ordered) != len(preferences) + 1:
        raise ValueError(
            f"Found {len(ordered)} Pareto views but {len(preferences)} assigned "
            "preference vectors. Expected one initial P0 view plus one view per vector."
        )
    manifest_path = data_root / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else []
    if isinstance(manifest, dict):
        manifest = manifest.get("views", [])
    checkpoints = {
        str(item.get("view_name", item.get("solution"))): item.get("checkpoint")
        for item in manifest
    }
    metadata = {
        ordered[0]: {"solution_role": "initial Pareto-critical solution",
                     "preference": None, "selected_objectives": [],
                     "checkpoint": checkpoints.get(ordered[0])}
    }
    for view, preference in zip(ordered[1:], preferences):
        metadata[view] = {
            "solution_role": "PPE preference branch",
            "preference": preference,
            "selected_objectives": [
                objective for objective, value in zip(OBJECTIVES, preference)
                if value < 0
            ],
            "checkpoint": checkpoints.get(view),
        }
    return metadata


def flatten_metadata(row, metadata):
    views = row["views"].split(";") if row["views"] else []
    return {
        **row,
        "preferences": json.dumps([metadata[view]["preference"] for view in views]),
        "selected_objectives": json.dumps(
            [metadata[view]["selected_objectives"] for view in views]
        ),
        "checkpoints": json.dumps([metadata[view]["checkpoint"] for view in views]),
    }


def marginal_contributions(search, views, metric):
    lookup = {frozenset(row.views.split(";") if row.views else []): getattr(row, metric)
              for row in search.itertuples()}
    rows = []
    for view in views:
        contributions = []
        others = [item for item in views if item != view]
        for budget in range(len(others) + 1):
            for subset in itertools.combinations(others, budget):
                base = frozenset(subset)
                contributions.append(lookup[base | {view}] - lookup[base])
        rows.append({
            "view": view,
            f"mean_marginal_{metric}": float(np.mean(contributions)),
            f"std_marginal_{metric}": float(np.std(contributions, ddof=1)),
            "positive_marginal_fraction": float(np.mean(np.asarray(contributions) > 0)),
            "comparisons": len(contributions),
        })
    return pd.DataFrame(rows)


def json_scalars(row):
    result = {}
    for key, value in row.items():
        if isinstance(value, np.generic):
            value = value.item()
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True,
                        help="Pareto experiment root or its yolo export directory.")
    parser.add_argument("--model-path", type=Path, required=True,
                        help="Frozen Raw-trained detector used for cheap screening.")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--preferences", default=json.dumps(DEFAULT_PREFERENCES),
                        help="JSON list or JSON file containing assigned preference vectors.")
    parser.add_argument("--selection-metric", choices=("mAP50", "mAP50_95"),
                        default="mAP50")
    parser.add_argument("--epsilon", type=float, default=0.001)
    parser.add_argument("--max-views", type=int, default=None,
                        help="Maximum enhanced views in the selected subset.")
    parser.add_argument(
        "--allow-raw-only", action="store_true",
        help=("Allow Raw alone to win selection. By default Raw is reported as "
              "a baseline, but preference selection requires at least one "
              "Pareto view."),
    )
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--skip-box-thr", type=float, default=0.001)
    parser.add_argument("--inference-conf", type=float, default=0.001)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.epsilon < 0:
        raise ValueError("--epsilon must be non-negative.")
    preferences = parse_preferences(args.preferences)
    data_root = pareto_yolo_root(args.pareto_root)
    output = (args.output_dir.resolve() if args.output_dir else
              data_root.parent / "preference_selection")
    output.mkdir(parents=True, exist_ok=True)

    classes = load_classes(args.dataset_root.resolve())
    class_ids = {name: index for index, name in enumerate(classes)}
    model = load_detector(args.architecture, args.model_path.resolve())
    predictions, raw_paths, _ = load_split_predictions(
        model, data_root, "pareto", "val", output / "prediction_cache", args
    )
    release_model(model)
    targets = load_targets(args.dataset_root.resolve(), raw_paths, class_ids)
    views = sorted((name for name in predictions if name != "Raw"), key=view_sort_key)
    metadata = preference_metadata(views, preferences, data_root)
    maximum = min(args.max_views or len(views), len(views))

    rows = []
    for budget in range(maximum + 1):
        for subset in itertools.combinations(views, budget):
            metrics, _ = evaluate(predictions, targets, ["Raw", *subset], args)
            rows.append({
                "budget": budget,
                "views": ";".join(subset),
                "fusion_views": ";".join(("Raw", *subset)),
                **metrics,
            })
    search = pd.DataFrame(rows)
    if maximum < len(views):
        all_metrics, _ = evaluate(predictions, targets, ["Raw", *views], args)
        all_row = {"budget": len(views), "views": ";".join(views),
                   "fusion_views": ";".join(("Raw", *views)), **all_metrics}
        search = pd.concat([search, pd.DataFrame([all_row])], ignore_index=True)

    metric = args.selection_metric
    selection_pool = search if args.allow_raw_only else search.loc[search["budget"] > 0]
    if selection_pool.empty:
        raise ValueError(
            "No non-empty Pareto subset is available for selection. Increase "
            "--max-views or pass --allow-raw-only."
        )
    best_value = float(selection_pool[metric].max())
    eligible = selection_pool.loc[
        selection_pool[metric] >= best_value - args.epsilon
    ].copy()
    selected = eligible.sort_values(
        ["budget", metric, "false_positives"], ascending=[True, False, True]
    ).iloc[0].to_dict()
    selected_views = selected["views"].split(";") if selected["views"] else []

    enriched = pd.DataFrame([
        flatten_metadata(row, metadata) for row in search.to_dict("records")
    ])
    enriched.to_csv(output / "validation_subset_search.csv", index=False)
    individuals = enriched.loc[enriched["budget"] <= 1].copy()
    individuals.to_csv(output / "validation_individual_preferences.csv", index=False)

    if maximum == len(views):
        marginals = marginal_contributions(search, views, metric)
        marginals["preference"] = marginals["view"].map(
            lambda view: json.dumps(metadata[view]["preference"])
        )
        marginals["selected_objectives"] = marginals["view"].map(
            lambda view: ";".join(metadata[view]["selected_objectives"])
        )
    else:
        marginals = pd.DataFrame(columns=[
            "view", f"mean_marginal_{metric}", f"std_marginal_{metric}",
            "positive_marginal_fraction", "comparisons", "preference",
            "selected_objectives",
        ])
    marginals.to_csv(output / "validation_marginal_contributions.csv", index=False)

    result = {
        "selection_split": "validation",
        "test_split_accessed": False,
        "architecture": args.architecture,
        "model_path": str(args.model_path.resolve()),
        "objectives": list(OBJECTIVES),
        "candidate_preferences": preferences,
        "initial_solution": views[0],
        "selection_metric": metric,
        "epsilon": args.epsilon,
        "raw_only_eligible": args.allow_raw_only,
        "selection_requires_pareto": not args.allow_raw_only,
        "best_validation_value": best_value,
        "selected_validation_value": float(selected[metric]),
        "selected_views": selected_views,
        "fusion_views": ["Raw", *selected_views],
        "selected_preferences": [metadata[view]["preference"] for view in selected_views],
        "selected_objectives": [metadata[view]["selected_objectives"]
                                for view in selected_views],
        "selected_checkpoints": [metadata[view]["checkpoint"]
                                 for view in selected_views],
        "marginal_contributions_available": maximum == len(views),
        "all_view_metrics": json_scalars(
            search.loc[search["budget"].idxmax()].to_dict()
        ),
        "raw_baseline_metrics": json_scalars(
            search.loc[search["budget"] == 0].iloc[0].to_dict()
        ),
        "wbf": {"iou": args.wbf_iou, "candidate_score": args.skip_box_thr,
                "equal_weights": True, "class_wise": True},
    }
    (output / "selected_preference_subset.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    print(f"Saved validation-only preference selection to {output}")


if __name__ == "__main__":
    main()
