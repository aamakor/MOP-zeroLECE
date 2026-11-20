"""Evaluate direct RT-DETR-L Raw baselines and refresh paper-facing tables."""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS = ("exdark", "dark_face", "llvip_visible")


def run(command):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], check=True, cwd=ROOT.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    experiments = ROOT / "experiments"
    for dataset in args.datasets:
        dataset_root = ROOT / "datasets" / dataset
        pareto = experiments / dataset / "pareto"
        exposure = experiments / dataset / "exposure"
        pareto_detector = pareto / "rtdetr_l"
        exposure_detector = exposure / "rtdetr_l"
        for seed in args.seeds:
            output = pareto_detector / "raw_direct_control" / f"seed_{seed}"
            metrics = output / "wbf_metrics.json"
            if args.skip_existing and metrics.is_file():
                print(f"Keeping existing direct Raw result: {metrics}")
                continue
            checkpoint = (pareto_detector / "training/seeds" / f"seed_{seed}" /
                          "raw_only/rtdetr_l/weights/best.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing RT-DETR-L Raw-only checkpoint: {checkpoint}")
            run([
                sys.executable, ROOT / "wbf_ensemble.py",
                "--dataset-root", dataset_root,
                "--data-root", pareto / "yolo",
                "--architecture", "rtdetr_l",
                "--model-path", checkpoint,
                "--mode", "raw", "--raw-direct",
                "--seed", seed, "--conf", args.conf,
                "--output-dir", output,
            ])

        run([
            sys.executable, ROOT / "summarize_seed_wbf.py",
            "--seeds", *args.seeds,
            "--sampling", "balanced_schedule",
            "--raw-mode", "raw", "--multi-view-mode", "both",
            "--pareto-root", pareto_detector,
            "--exposure-root", exposure_detector,
            "--output-dir", experiments / dataset / "rtdetr_l/seed_summary",
            "--require-raw-direct",
        ])

    run([
        sys.executable, ROOT / "generate_paper_tables.py",
        "--architecture", "rtdetr_l", "--datasets", *args.datasets,
    ])
    run([sys.executable, ROOT / "assemble_results_package.py"])


if __name__ == "__main__":
    main()
