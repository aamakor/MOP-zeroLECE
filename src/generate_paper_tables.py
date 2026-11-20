"""Generate standardized cross-dataset CSV files used in the paper."""

import argparse
import ast
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
LOSS_NAMES = ("TV", "SPA", "COL", "EXP", "CONT", "DET")
METHOD_ROOTS = {"Pareto": "pareto", "Exposure": "exposure"}
DISPLAY_NAMES = {
    "exdark": "ExDark",
    "dark_face": "DarkFace",
    "llvip_visible": "LLVIP",
    "nod": "NOD",
}


def sample_std(series):
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


def require(path, description):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def method_root(experiments, dataset, method, architecture):
    root = experiments / dataset / METHOD_ROOTS[method]
    return root if architecture == "yolo11n" else root / architecture


def summary_root(experiments, dataset, architecture):
    root = experiments / dataset
    return ((root / "seed_summary") if architecture == "yolo11n"
            else (root / architecture / "seed_summary"))


def completed_dataset(experiments, dataset, confidences, principal_confidence,
                      sampling, seeds, architecture):
    base = experiments / dataset
    summaries = summary_root(experiments, dataset, architecture)
    required = [
        base / "pareto/enhancement/losses/solutions.csv",
        summaries / "seed_wbf_summary.csv",
        summaries / "seed_wbf_gap_conf_0p25.csv",
    ]
    required.extend(
        summaries /
        (f"seed_complementarity_conf_{confidence:.2f}".replace(".", "p") + ".csv")
        for confidence in confidences
    )
    principal = f"conf_{principal_confidence:.2f}".replace(".", "p")
    for method in METHOD_ROOTS:
        for seed in seeds:
            result = (method_root(experiments, dataset, method, architecture) /
                      "complementarity/seeds" / f"seed_{seed}" /
                      "raw_enhanced" / sampling / "both" / principal)
            required.extend((result / "individual_view_metrics.csv",
                             result / "pairwise_detection_overlap.csv"))
    missing = [path for path in required if not path.is_file()]
    return not missing, missing


def objective_rows(experiments, dataset):
    source = require(
        experiments / dataset / "pareto/enhancement/losses/solutions.csv",
        "Pareto solutions",
    )
    table = pd.read_csv(source)
    if table.empty or table.iloc[0]["solution"] != "P0":
        raise ValueError(f"Expected P0 as the first solution in {source}")
    p0 = table.iloc[0]
    rows = []
    for _, point in table.iloc[1:].iterrows():
        preference = ast.literal_eval(point["preference"])
        selected = [i for i, value in enumerate(preference) if float(value) < 0]
        if not selected:
            raise ValueError(f"No negative target objective for {point['solution']} in {source}")
        val_deltas = [float(point[f"loss_{LOSS_NAMES[i]}"] - p0[f"loss_{LOSS_NAMES[i]}"])
                      for i in selected]
        test_deltas = [float(point[f"test_loss_{LOSS_NAMES[i]}"] -
                             p0[f"test_loss_{LOSS_NAMES[i]}"])
                       for i in selected]
        row = {
            "dataset": DISPLAY_NAMES.get(dataset, dataset),
            "point": point["solution"],
            "preference": point["preference"],
            "target_objectives": ",".join(LOSS_NAMES[i] for i in selected),
            "target_delta_validation": ";".join(
                f"{LOSS_NAMES[i]}={delta:.10g}" for i, delta in zip(selected, val_deltas)),
            "target_delta_test": ";".join(
                f"{LOSS_NAMES[i]}={delta:.10g}" for i, delta in zip(selected, test_deltas)),
            "satisfied_validation": all(value <= 0 for value in val_deltas)
            and any(value < 0 for value in val_deltas),
            "satisfied_test": all(value <= 0 for value in test_deltas)
            and any(value < 0 for value in test_deltas),
            "selected_from": point["selected_from"],
        }
        for name in LOSS_NAMES:
            row[f"P0_validation_{name}"] = p0[f"loss_{name}"]
            row[f"point_validation_{name}"] = point[f"loss_{name}"]
            row[f"P0_test_{name}"] = p0[f"test_loss_{name}"]
            row[f"point_test_{name}"] = point[f"test_loss_{name}"]
        rows.append(row)
    return rows


def complementarity_rows(experiments, dataset, confidences, architecture):
    rows = []
    for confidence in confidences:
        label = f"conf_{confidence:.2f}".replace(".", "p")
        source = require(
            summary_root(experiments, dataset, architecture) /
            f"seed_complementarity_{label}.csv",
            "seed complementarity summary",
        )
        table = pd.read_csv(source)
        for _, item in table.iterrows():
            raw = int(item["Raw-only"])
            enhanced = int(item["Enhanced-only"])
            both = int(item["Both"])
            neither = int(item["Neither"])
            n_gt = raw + enhanced + both + neither
            rows.append({
                "dataset": DISPLAY_NAMES.get(dataset, dataset),
                "method": item["condition"],
                "detector_protocol": "method_specific_raw_enhanced",
                "seed": int(item["seed"]),
                "confidence": float(item["confidence"]),
                "N_GT": n_gt,
                "raw_only": raw,
                "enhanced_only": enhanced,
                "both": both,
                "neither": neither,
                "enhanced_only_rate_pct": 100.0 * enhanced / n_gt,
                "oracle_rate_pct": 100.0 * (raw + enhanced + both) / n_gt,
            })
    return rows


def cross_dataset_rows(complementarity, principal_confidence):
    principal = complementarity[
        complementarity["confidence"].sub(principal_confidence).abs() < 1e-9]
    rows = []
    for dataset, group in principal.groupby("dataset", sort=False):
        row = {"dataset": dataset,
               "detector_protocol": "method_specific_raw_enhanced",
               "confidence": principal_confidence}
        for method in ("Pareto", "Exposure"):
            selected = group[group["method"] == method]
            if selected.empty:
                raise ValueError(f"Missing {method} complementarity rows for {dataset}")
            prefix = method.lower()
            row[f"{prefix}_enhanced_only_mean_pct"] = selected["enhanced_only_rate_pct"].mean()
            row[f"{prefix}_enhanced_only_std_pct"] = sample_std(selected["enhanced_only_rate_pct"])
            row[f"{prefix}_oracle_mean_pct"] = selected["oracle_rate_pct"].mean()
            row[f"{prefix}_oracle_std_pct"] = sample_std(selected["oracle_rate_pct"])
        row["pareto_minus_exposure_enhanced_only_pp"] = (
            row["pareto_enhanced_only_mean_pct"] - row["exposure_enhanced_only_mean_pct"])
        rows.append(row)
    return rows


def view_diversity_rows(experiments, dataset, principal_confidence, sampling,
                        architecture):
    rows = []
    conf = f"conf_{principal_confidence:.2f}".replace(".", "p")
    for method in METHOD_ROOTS:
        pattern = (method_root(experiments, dataset, method, architecture) /
                   "complementarity/seeds").glob(
            f"seed_*/raw_enhanced/{sampling}/both/{conf}/individual_view_metrics.csv")
        per_seed = []
        for metrics_path in sorted(pattern):
            seed = int(next(part for part in metrics_path.parts if part.startswith("seed_")).split("_")[1])
            metrics = pd.read_csv(metrics_path)
            overlap_path = metrics_path.with_name("pairwise_detection_overlap.csv")
            overlaps = pd.read_csv(require(overlap_path, "pairwise overlap"))
            for _, view in metrics.iterrows():
                involved = overlaps[(overlaps["view_a"] == view["view"]) |
                                    (overlaps["view_b"] == view["view"])]
                per_seed.append({
                    "dataset": DISPLAY_NAMES.get(dataset, dataset),
                    "method": method,
                    "seed": seed,
                    "view": view["view"],
                    "mAP50": view["mAP50"],
                    "mAP50_95": view["mAP50_95"],
                    "correct_GT": view["correct_gt_objects"],
                    "unique_GT": view["unique_gt_objects"],
                    "mean_pairwise_jaccard": involved["jaccard"].mean(),
                })
        if not per_seed:
            raise FileNotFoundError(f"No {method} view metrics found for {dataset} at {conf}")
        seed_table = pd.DataFrame(per_seed)
        for view, group in seed_table.groupby("view", sort=False):
            row = {"dataset": group.iloc[0]["dataset"], "method": method,
                   "view": view, "seeds": len(group)}
            for column in ("mAP50", "mAP50_95", "correct_GT", "unique_GT",
                           "mean_pairwise_jaccard"):
                row[f"{column}_mean"] = group[column].mean()
                row[f"{column}_std"] = sample_std(group[column])
            rows.append(row)
    return rows


def fusion_rows(experiments, dataset, architecture):
    source = require(summary_root(experiments, dataset, architecture) /
                     "seed_wbf_summary.csv",
                     "seed WBF summary")
    table = pd.read_csv(source)
    rows = []
    for _, item in table.iterrows():
        rows.append({
            "dataset": DISPLAY_NAMES.get(dataset, dataset),
            "system": item["condition"],
            # Historical seed summaries predate the explicit fusion column;
            # summarize_seed_wbf.py generated all of those rows through WBF.
            "fusion": item.get("fusion", "WBF"),
            "runs": int(item["runs"]),
            "mAP50_mean": item["mAP50_mean"],
            "mAP50_std": item["mAP50_std"],
            "mAP50_95_mean": item["mAP50_95_mean"],
            "mAP50_95_std": item["mAP50_95_std"],
        })
    return rows


def retention_rows(experiments, dataset, architecture):
    source = require(summary_root(experiments, dataset, architecture) /
                     "seed_wbf_gap_conf_0p25.csv",
                     "seed WBF gap summary")
    table = pd.read_csv(source)
    rows = []
    metrics = {
        "retention_pct": "enhanced_only_retention_pct",
        "precision": "wbf_precision",
        "recall": "wbf_recall",
        "FP": "wbf_fp",
        "mean_IoU": "wbf_mean_iou",
    }
    for method, group in table.groupby("condition", sort=False):
        row = {"dataset": DISPLAY_NAMES.get(dataset, dataset), "method": method,
               "seeds": len(group), "confidence": group["confidence"].iloc[0],
               "iou": group["iou"].iloc[0]}
        for output, source_column in metrics.items():
            row[f"{output}_mean"] = group[source_column].mean()
            row[f"{output}_std"] = sample_std(group[source_column])
        rows.append(row)
    return rows


def cross_method_exclusivity_rows(experiments, datasets, architecture):
    """Collect the direct P-versus-E GT-set comparison when it has been run."""
    rows = []
    for dataset in datasets:
        source = summary_root(experiments, dataset, architecture) / \
            "cross_method_exclusivity.csv"
        if not source.is_file():
            print(f"Cross-method exclusivity not yet available for {dataset}: {source}")
            continue
        table = pd.read_csv(source)
        if len(table) != 1:
            raise ValueError(f"Expected one aggregate row in {source}, found {len(table)}")
        row = table.iloc[0].to_dict()
        row["dataset"] = DISPLAY_NAMES.get(dataset, dataset)
        rows.append(row)
    return rows


def shared_detector_rows(experiments, datasets, architecture):
    exclusivity, wbf, diagnostics, selected_wbf = [], [], [], []
    for dataset in datasets:
        shared = experiments / dataset / "shared"
        if architecture != "yolo11n":
            shared = shared / architecture
        summary = shared / "seed_summary"
        exclusive_path = summary / "cross_method_exclusivity.csv"
        wbf_path = summary / "shared_wbf_summary.csv"
        if exclusive_path.is_file():
            table = pd.read_csv(exclusive_path)
            if len(table) != 1:
                raise ValueError(f"Expected one row in {exclusive_path}")
            row = table.iloc[0].to_dict()
            row["dataset"] = DISPLAY_NAMES.get(dataset, dataset)
            exclusivity.append(row)
        if wbf_path.is_file():
            table = pd.read_csv(wbf_path)
            table.insert(0, "dataset", DISPLAY_NAMES.get(dataset, dataset))
            wbf.extend(table.to_dict("records"))
        diagnostics_path = shared / "diagnostics/wbf_diagnostics_summary.csv"
        if diagnostics_path.is_file():
            table = pd.read_csv(diagnostics_path)
            table["dataset"] = DISPLAY_NAMES.get(dataset, dataset)
            diagnostics.extend(table.to_dict("records"))
        selection_path = shared / "view_selection/test_selected_wbf_summary.csv"
        if selection_path.is_file():
            table = pd.read_csv(selection_path)
            table["dataset"] = DISPLAY_NAMES.get(dataset, dataset)
            selected_wbf.extend(table.to_dict("records"))
    return exclusivity, wbf, diagnostics, selected_wbf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=ROOT / "experiments")
    parser.add_argument("--datasets", nargs="+",
                        default=["exdark", "dark_face", "llvip_visible", "nod"])
    parser.add_argument("--confidences", type=float, nargs="+",
                        default=[0.10, 0.25, 0.40, 0.50])
    parser.add_argument("--principal-confidence", type=float, default=0.25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--architecture", choices=("yolo11n", "rtdetr_l", "rtdetr_x"),
                        default="yolo11n")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--require-all", action="store_true",
                        help="Fail instead of skipping datasets with incomplete results.")
    args = parser.parse_args()
    args.output_dir = args.output_dir or (
        ROOT / "experiments/results_package/tables" / args.architecture)

    included = []
    for dataset in args.datasets:
        complete, missing = completed_dataset(
            args.experiments_root, dataset, args.confidences,
            args.principal_confidence, args.sampling, args.seeds,
            args.architecture)
        if complete:
            included.append(dataset)
        elif args.require_all:
            raise FileNotFoundError(f"Incomplete results for {dataset}: {missing}")
        else:
            print(f"Skipping incomplete dataset {dataset}; missing {len(missing)} required files")
    if not included:
        raise RuntimeError("No dataset has all inputs required for the six paper tables.")

    objective = []
    complementarity = []
    diversity = []
    fusion = []
    retention = []
    for dataset in included:
        objective.extend(objective_rows(args.experiments_root, dataset))
        complementarity.extend(complementarity_rows(
            args.experiments_root, dataset, args.confidences, args.architecture))
        diversity.extend(view_diversity_rows(
            args.experiments_root, dataset, args.principal_confidence,
            args.sampling, args.architecture))
        fusion.extend(fusion_rows(args.experiments_root, dataset, args.architecture))
        retention.extend(retention_rows(args.experiments_root, dataset, args.architecture))

    complementarity_table = pd.DataFrame(complementarity)
    outputs = {
        "objective_verification.csv": pd.DataFrame(objective),
        "complementarity_summary.csv": complementarity_table,
        "complementarity_cross_dataset.csv": pd.DataFrame(
            cross_dataset_rows(complementarity_table, args.principal_confidence)),
        "view_diversity.csv": pd.DataFrame(diversity),
        "fusion_summary.csv": pd.DataFrame(fusion),
        "fusion_retention.csv": pd.DataFrame(retention),
    }
    cross_method = cross_method_exclusivity_rows(
        args.experiments_root, included, args.architecture)
    if cross_method:
        outputs["cross_method_exclusivity.csv"] = pd.DataFrame(cross_method)
    shared_exclusivity, shared_wbf, shared_diagnostics, selected_wbf = shared_detector_rows(
        args.experiments_root, included, args.architecture)
    if shared_exclusivity:
        outputs["shared_detector_exclusivity.csv"] = pd.DataFrame(shared_exclusivity)
    if shared_wbf:
        outputs["shared_detector_wbf.csv"] = pd.DataFrame(shared_wbf)
    if shared_diagnostics:
        outputs["shared_wbf_diagnostics.csv"] = pd.DataFrame(shared_diagnostics)
    if selected_wbf:
        outputs["validation_selected_wbf.csv"] = pd.DataFrame(selected_wbf)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    optional_outputs = {
        "cross_method_exclusivity.csv",
        "shared_detector_exclusivity.csv",
        "shared_detector_wbf.csv",
        "shared_wbf_diagnostics.csv",
        "validation_selected_wbf.csv",
    }
    for filename in optional_outputs - outputs.keys():
        stale = args.output_dir / filename
        if stale.is_file():
            stale.unlink()
            print(f"Removed stale optional output: {stale}")
    for filename, table in outputs.items():
        path = args.output_dir / filename
        table.to_csv(path, index=False)
        print(f"Saved {len(table):>3} rows: {path}")
    print("Included datasets:", ", ".join(DISPLAY_NAMES.get(d, d) for d in included))


if __name__ == "__main__":
    main()
