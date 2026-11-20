"""Create Raw-only/Enhanced-only/Both/Neither tables across detector seeds."""

import argparse
import json
from pathlib import Path

import pandas as pd

from check import classify_objects, make_plots


ROOT = Path(__file__).resolve().parent
GROUPS = ["Raw-only", "Enhanced-only", "Both", "Neither"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confidences", type=float, nargs="+", default=[0.25])
    parser.add_argument("--sampling", choices=("balanced_random", "balanced_schedule"),
                        default="balanced_schedule")
    parser.add_argument("--pareto-root", type=Path,
                        default=ROOT / "experiments/exdark/pareto")
    parser.add_argument("--exposure-root", type=Path,
                        default=ROOT / "experiments/exdark/exposure")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments/exdark/seed_summary")
    args = parser.parse_args()

    conditions = (("P", "Pareto", args.pareto_root),
                  ("E", "Exposure", args.exposure_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for confidence in args.confidences:
        conf_name = f"conf_{confidence:.2f}".replace(".", "p")
        combined = []
        for prefix, condition, experiment_root in conditions:
            for seed in args.seeds:
                results = (experiment_root / "complementarity" / "seeds" /
                           f"seed_{seed}" / "raw_enhanced" / args.sampling /
                           "both" / conf_name)
                source = results / "per_object_complementarity.csv"
                if not source.is_file():
                    raise FileNotFoundError(
                        f"Missing complementarity results for {condition}, seed {seed}: {source}")

                objects, _views, only_name = classify_objects(pd.read_csv(source))
                analysis = results / "recovery_analysis"
                analysis.mkdir(parents=True, exist_ok=True)
                objects.to_csv(analysis / "categorized_objects.csv", index=False)
                make_plots(objects, analysis, only_name)

                counts = objects["recovery_group"].value_counts()
                row = {"condition": condition, "seed": seed,
                       "label": f"{prefix}-seed{seed}", "confidence": confidence}
                row["Raw-only"] = int(counts.get("Raw-only", 0))
                row["Enhanced-only"] = int(counts.get(only_name, 0))
                row["Both"] = int(counts.get("Both", 0))
                row["Neither"] = int(counts.get("Neither", 0))
                combined.append(row)

                local = pd.DataFrame([{"recovery_group": group,
                                       "objects": row[group]} for group in GROUPS])
                local.to_csv(analysis / "recovery_summary.csv", index=False)

        table = pd.DataFrame(combined)
        csv_path = args.output_dir / f"seed_complementarity_{conf_name}.csv"
        json_path = args.output_dir / f"seed_complementarity_{conf_name}.json"
        table.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(combined, indent=2))
        print(f"\nConfidence {confidence:.2f}")
        print(table[["label", *GROUPS]].to_string(index=False))
        print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
