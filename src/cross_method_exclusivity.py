"""Compare Pareto and exposure GT recovery using one frozen Raw detector."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from detector_backend import ARCHITECTURES, run_name, training_root


ROOT = Path(__file__).resolve().parent
KEYS = ["sub_folder", "image_id", "gt_id"]


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True, cwd=ROOT.parent)


def analyse(data_root, output, dataset_root, checkpoint, architecture, confidence):
    source = output / "per_object_complementarity.csv"
    if source.is_file():
        print(f"Reusing {source}")
        return source
    run([
        sys.executable, str(ROOT / "pareto_analysis.py"),
        "--confidence", str(confidence),
        "--output-dir", str(output),
        "--data-root", str(data_root),
        "--dataset-root", str(dataset_root),
        "--model-path", str(checkpoint),
        "--architecture", architecture,
    ])
    return source


def recovered_sets(path):
    frame = pd.read_csv(path)
    missing = [column for column in [*KEYS, "raw"] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    enhanced_columns = list(frame.columns[frame.columns.get_loc("raw") + 1:])
    if not enhanced_columns:
        raise ValueError(f"No enhanced-view columns found in {path}")
    keyed = frame.set_index(KEYS, verify_integrity=True)
    raw = keyed["raw"].astype(bool)
    enhanced = keyed[enhanced_columns].astype(bool).any(axis=1)
    return keyed, raw, enhanced, enhanced_columns


def sample_std(values):
    return float(pd.Series(values).std(ddof=1)) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True)
    parser.add_argument("--exposure-root", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument(
        "--model-pattern", default=None,
        help="Optional shared checkpoint path containing {seed}; overrides the Raw-only checkpoint.")
    parser.add_argument("--detector-protocol", default=None,
                        help="Protocol label stored in the output CSV.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    dataset_experiment = args.pareto_root.parent
    architecture_root = (dataset_experiment if args.architecture == "yolo11n"
                         else dataset_experiment / args.architecture)
    output_dir = args.output_dir or architecture_root / "seed_summary"
    cache_root = ((args.output_dir.parent / "cross_method_exclusivity")
                  if args.output_dir else
                  dataset_experiment / args.architecture / "cross_method_exclusivity")
    rows = []
    protocol = args.detector_protocol or (
        "shared_representation_aware" if args.model_pattern else "shared_raw_only")
    for seed in args.seeds:
        checkpoint = (Path(args.model_pattern.format(seed=seed)) if args.model_pattern else
                      training_root(args.pareto_root, args.architecture) / "seeds" /
                      f"seed_{seed}" / "raw_only" / run_name(args.architecture) /
                      "weights/best.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing frozen Raw detector: {checkpoint}")
        seed_root = cache_root / f"seed_{seed}"
        pareto_csv = analyse(args.pareto_root / "yolo", seed_root / "pareto",
                             args.dataset_root, checkpoint, args.architecture,
                             args.confidence)
        exposure_csv = analyse(args.exposure_root / "yolo", seed_root / "exposure",
                               args.dataset_root, checkpoint, args.architecture,
                               args.confidence)
        p_frame, raw_p, pareto, p_views = recovered_sets(pareto_csv)
        e_frame, raw_e, exposure, e_views = recovered_sets(exposure_csv)
        if not p_frame.index.equals(e_frame.index):
            raise ValueError(
                f"Pareto and exposure GT identities/order differ for seed {seed}.")
        if not raw_p.equals(raw_e):
            different = int((raw_p != raw_e).sum())
            raise ValueError(
                f"The frozen detector produced inconsistent Raw sets for seed {seed}: "
                f"{different} GT flags differ.")

        raw = raw_p
        p_exclusive = pareto & ~raw & ~exposure
        e_exclusive = exposure & ~raw & ~pareto
        shared = pareto & exposure & ~raw
        pareto_beyond_raw = pareto & ~raw
        exposure_beyond_raw = exposure & ~raw
        pareto_oracle = raw | pareto
        exposure_oracle = raw | exposure
        neither_enhancement = ~raw & ~pareto & ~exposure
        n_gt = len(raw)
        categorized = p_frame.reset_index()[KEYS].copy()
        categorized["raw"] = raw.to_numpy(dtype=int)
        categorized["pareto"] = pareto.to_numpy(dtype=int)
        categorized["exposure"] = exposure.to_numpy(dtype=int)
        categorized["cross_method_group"] = "Other"
        categorized.loc[p_exclusive.to_numpy(), "cross_method_group"] = "Pareto-exclusive"
        categorized.loc[e_exclusive.to_numpy(), "cross_method_group"] = "Exposure-exclusive"
        categorized.loc[shared.to_numpy(), "cross_method_group"] = "Shared-beyond-Raw"
        categorized.loc[neither_enhancement.to_numpy(), "cross_method_group"] = "Neither"
        categorized.to_csv(seed_root / "cross_method_objects.csv", index=False)

        rows.append({
            "seed": seed,
            "detector_protocol": protocol,
            "common_raw_reference": True,
            "checkpoint": str(checkpoint),
            "confidence": args.confidence,
            "N_GT": n_gt,
            "raw_recovered": int(raw.sum()),
            "pareto_views": len(p_views),
            "exposure_views": len(e_views),
            "pareto_exclusive": int(p_exclusive.sum()),
            "exposure_exclusive": int(e_exclusive.sum()),
            "shared_beyond_raw": int(shared.sum()),
            "pareto_beyond_raw": int(pareto_beyond_raw.sum()),
            "exposure_beyond_raw": int(exposure_beyond_raw.sum()),
            "pareto_oracle": int(pareto_oracle.sum()),
            "exposure_oracle": int(exposure_oracle.sum()),
            "pareto_exclusive_pct": 100.0 * p_exclusive.sum() / n_gt,
            "exposure_exclusive_pct": 100.0 * e_exclusive.sum() / n_gt,
            "shared_beyond_raw_pct": 100.0 * shared.sum() / n_gt,
            "pareto_beyond_raw_pct": 100.0 * pareto_beyond_raw.sum() / n_gt,
            "exposure_beyond_raw_pct": 100.0 * exposure_beyond_raw.sum() / n_gt,
            "pareto_oracle_pct": 100.0 * pareto_oracle.sum() / n_gt,
            "exposure_oracle_pct": 100.0 * exposure_oracle.sum() / n_gt,
            "pareto_identity_residual": int(
                pareto_beyond_raw.sum() - p_exclusive.sum() - shared.sum()),
            "exposure_identity_residual": int(
                exposure_beyond_raw.sum() - e_exclusive.sum() - shared.sum()),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(rows)
    per_seed.insert(0, "dataset", args.dataset_root.name)
    per_seed.insert(1, "architecture", args.architecture)
    per_seed.to_csv(output_dir / "cross_method_exclusivity_by_seed.csv", index=False)

    summary = {
        "dataset": args.dataset_root.name,
        "architecture": args.architecture,
        "detector_protocol": protocol,
        "common_raw_reference": True,
        "confidence": args.confidence,
        "seeds": ",".join(map(str, args.seeds)),
        "runs": len(rows),
    }
    for metric in ("pareto_exclusive", "exposure_exclusive", "shared_beyond_raw",
                   "pareto_beyond_raw", "exposure_beyond_raw",
                   "pareto_oracle", "exposure_oracle",
                   "pareto_exclusive_pct", "exposure_exclusive_pct",
                   "shared_beyond_raw_pct", "pareto_beyond_raw_pct",
                   "exposure_beyond_raw_pct", "pareto_oracle_pct",
                   "exposure_oracle_pct"):
        values = per_seed[metric]
        summary[f"{metric}_mean"] = values.mean()
        summary[f"{metric}_std"] = sample_std(values)
    pd.DataFrame([summary]).to_csv(
        output_dir / "cross_method_exclusivity.csv", index=False)
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Saved cross-method exclusivity results to {output_dir}")


if __name__ == "__main__":
    main()
