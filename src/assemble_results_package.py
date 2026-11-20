"""Assemble current experiment summaries into a compact paper-results folder.

This reads existing experiment summaries only; it does not train models or
modify source result files. Incomplete input rows remain visibly incomplete.
"""

from pathlib import Path

import pandas as pd

from plot_quality_utility import load_quality


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
PACKAGE = EXPERIMENTS / "results_package"
DATASETS = ("exdark", "dark_face", "llvip_visible")
DISPLAY = {"exdark": "ExDark", "dark_face": "DarkFace",
           "llvip_visible": "LLVIP"}


def read_optional(path):
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def main():
    quality_rows = []
    for dataset in DATASETS:
        quality = load_quality(EXPERIMENTS / dataset)
        if quality is not None and not quality.empty:
            quality.insert(0, "dataset", DISPLAY[dataset])
            quality_rows.append(quality)

    if quality_rows:
        quality_table = pd.concat(quality_rows, ignore_index=True, sort=False)
        out = PACKAGE / "tables/image_quality_metrics.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        quality_table.to_csv(out, index=False)
        print(f"Saved image-quality summaries: {out}")

    protocol_rows = []
    for architecture in ("yolo11n", "rtdetr_l"):
        table_dir = PACKAGE / "tables" / architecture
        method_specific = read_optional(table_dir / "fusion_summary.csv")
        if not method_specific.empty:
            for _, row in method_specific.iterrows():
                protocol_rows.append({
                    "dataset": row["dataset"], "architecture": architecture,
                    "training_protocol": ("Raw-only detector" if row["system"] == "Raw"
                                           else str(row["system"]) + " detector"),
                    "test_prediction_set": row["system"],
                    "fusion": (row.get("fusion", "unknown")
                               if "fusion" in method_specific.columns else
                               ("legacy single-view WBF" if row["system"] == "Raw" else "WBF")),
                    "runs": row["runs"], "mAP50_mean": row["mAP50_mean"],
                    "mAP50_std": row["mAP50_std"],
                    "mAP50_95_mean": row["mAP50_95_mean"],
                    "mAP50_95_std": row["mAP50_95_std"],
                })
        shared = read_optional(table_dir / "shared_detector_wbf.csv")
        if not shared.empty:
            for _, row in shared.iterrows():
                protocol_rows.append({
                    "dataset": row["dataset"], "architecture": architecture,
                    "training_protocol": "Shared Raw+Pareto+Exposure detector",
                    "test_prediction_set": f"Raw+{row['method']} views",
                    "fusion": "WBF", "runs": row["runs"],
                    "mAP50_mean": row["mAP50_mean"],
                    "mAP50_std": row["mAP50_std"],
                    "mAP50_95_mean": row["mAP50_95_mean"],
                    "mAP50_95_std": row["mAP50_95_std"],
                })
    if protocol_rows:
        protocol = pd.DataFrame(protocol_rows)
        protocol_path = PACKAGE / "tables/downstream_protocol_comparison.csv"
        protocol.to_csv(protocol_path, index=False)
        transfer = protocol[protocol["dataset"].isin(
            set(protocol.groupby("dataset")["architecture"].nunique().loc[lambda x: x == 2].index))]
        transfer_keys = ["dataset", "training_protocol", "test_prediction_set", "fusion"]
        transfer = transfer.pivot(index=transfer_keys, columns="architecture",
                                  values=["mAP50_mean", "mAP50_std",
                                          "mAP50_95_mean", "mAP50_95_std"])
        transfer.columns = [f"{arch}_{metric}" for metric, arch in transfer.columns]
        transfer = transfer.reset_index()
        transfer["yolo11n_minus_rtdetr_l_mAP50"] = (
            transfer["yolo11n_mAP50_mean"] - transfer["rtdetr_l_mAP50_mean"])
        transfer_path = PACKAGE / "tables/cross_detector_transfer.csv"
        transfer.to_csv(transfer_path, index=False)
        print(f"Saved downstream protocol comparison: {protocol_path}")
        print(f"Saved cross-detector subset: {transfer_path}")


if __name__ == "__main__":
    main()
