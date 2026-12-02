#!/usr/bin/env python3
"""Train and test detectors configured by validation-selected Pareto views.

The validation selection remains frozen.  For each dataset and seed, this
script trains YOLO11n on a balanced two-view schedule containing Raw and the
selected Pareto representation, then evaluates Raw and Raw+selected-view WBF
once on the held-out test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

from dataset_config import load_classes
from detector_backend import load_detector, model_source
from main_yolo import IMAGE_EXTS, enhanced_image, replace_link

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DEFAULT_SELECTIONS = {
    "exdark": "P4",
    "dark_face": "P1",
    "llvip_visible": "P4",
}
METRICS = ("mAP50", "mAP50_95", "precision", "recall", "recovered_GT", "false_positives")


def prepare_compact_data(dataset: str, dataset_root: Path, pareto_root: Path,
                         selected_view: str, seed: int):
    if not selected_view.startswith("P") or not selected_view[1:].isdigit():
        raise ValueError(f"Unsupported Pareto view: {selected_view}")
    view_index = int(selected_view[1:])
    data_root = pareto_root / "yolo"
    raw_root = data_root / "raw"
    enhanced_root = data_root / "enhanced" / f"yolo_enhanced_{view_index}"
    if not enhanced_root.is_dir():
        raise FileNotFoundError(enhanced_root)

    mixed_root = data_root / "mixed" / "compact_selected" / selected_view / f"seed_{seed}"
    slots = []
    for raw_image in sorted((raw_root / "images/train").rglob("*")):
        if not raw_image.is_file() or raw_image.suffix not in IMAGE_EXTS:
            continue
        selected_image = enhanced_image(enhanced_root / "images/train", raw_image, view_index)
        if selected_image is None:
            raise FileNotFoundError(f"Missing {selected_view} image corresponding to {raw_image}")
        destination = mixed_root / "images/train" / raw_image.parent.name / raw_image.name
        source_label = raw_root / "labels/train" / raw_image.parent.name / f"{raw_image.stem}.txt"
        destination_label = mixed_root / "labels/train" / raw_image.parent.name / f"{raw_image.stem}.txt"
        replace_link(source_label, destination_label)
        slots.append((destination, (raw_image, selected_image)))
    if not slots:
        raise FileNotFoundError(f"No training images found below {raw_root}")

    schedules = []
    for position in range(len(slots)):
        schedule = [0, 1]
        random.Random(seed + position).shuffle(schedule)
        schedules.append(schedule)

    def select_epoch(epoch):
        for position, (destination, candidates) in enumerate(slots):
            replace_link(candidates[schedules[position][epoch % 2]], destination)

    select_epoch(0)
    classes = load_classes(dataset_root)
    yaml_path = mixed_root / f"{dataset}_raw_{selected_view}_seed_{seed}.yaml"
    yaml_path.write_text(
        f"path: {mixed_root.resolve()}\n"
        "train: images/train\n"
        f"val: {(raw_root / 'images/val').resolve()}\n"
        f"test: {(raw_root / 'images/test').resolve()}\n"
        "names:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(classes)) + "\n"
    )
    (mixed_root / "sampling.json").write_text(json.dumps({
        "strategy": "balanced_selected_schedule",
        "dataset": dataset,
        "seed": seed,
        "views": ["Raw", selected_view],
        "samples_per_epoch": len(slots),
        "cycle_epochs": 2,
    }, indent=2) + "\n")
    return yaml_path, select_epoch


def completed_checkpoint(run_dir: Path, epochs: int):
    best = run_dir / "weights/best.pt"
    results = run_dir / "results.csv"
    if not best.is_file() or not results.is_file():
        return None
    try:
        with results.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        epoch_key = next(k for k in rows[-1] if k.strip() == "epoch")
        if int(float(rows[-1][epoch_key])) + 1 < epochs:
            return None
    except (IndexError, KeyError, ValueError):
        return None
    return best


def evaluate(dataset_root, pareto_root, selection, checkpoint, output, args):
    command = [
        sys.executable, str(SCRIPT_DIR / "evaluate_selected_pareto_test.py"),
        "--dataset-root", str(dataset_root),
        "--pareto-root", str(pareto_root),
        "--selection", str(selection),
        "--model-path", str(checkpoint),
        "--architecture", "yolo11n",
        "--imgsz", str(args.imgsz),
        "--batch", str(args.eval_batch),
        "--workers", str(args.workers),
        "--device", str(args.device),
        "--output-dir", str(output),
    ]
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT.parent, check=True)


def aggregate(records, output_root):
    if not records:
        return
    by_seed = output_root / "compact_trained_test_by_seed.csv"
    fields = list(records[0])
    with by_seed.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)

    summaries = []
    keys = sorted({(r["dataset"], r["configuration"], r["selected_view"]) for r in records})
    for dataset, configuration, selected_view in keys:
        group = [r for r in records if (r["dataset"], r["configuration"], r["selected_view"]) ==
                 (dataset, configuration, selected_view)]
        row = {"dataset": dataset, "configuration": configuration,
               "selected_view": selected_view, "seeds": len(group)}
        for metric in METRICS:
            values = [float(r[metric]) for r in group]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summaries.append(row)
    summary_path = output_root / "compact_trained_test_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    print(f"Saved {by_seed}\nSaved {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_SELECTIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    records = []
    output_root = ROOT / "experiments" / "compact_selected_detectors"
    for dataset in args.datasets:
        selected_view = DEFAULT_SELECTIONS[dataset]
        dataset_root = ROOT / "datasets" / dataset
        pareto_root = ROOT / "experiments" / dataset / "pareto"
        selection = pareto_root / "preference_selection/selected_preference_subset.json"
        frozen = json.loads(selection.read_text())
        recorded = frozen.get("selected_views", [])
        if recorded != [selected_view]:
            raise ValueError(f"{dataset}: expected {[selected_view]}, selection records {recorded}")

        for seed in args.seeds:
            run_dir = (pareto_root / "yolo/training/compact_selected" /
                       f"seeds/seed_{seed}/raw_{selected_view}/balanced_schedule/yolo11")
            checkpoint = completed_checkpoint(run_dir, args.epochs)
            if checkpoint is None and not args.skip_training:
                yaml_path, epoch_selector = prepare_compact_data(
                    dataset, dataset_root, pareto_root, selected_view, seed)
                last = run_dir / "weights/last.pt"
                if args.resume and last.is_file():
                    model = load_detector("yolo11n", last)
                    model.add_callback("on_train_epoch_start",
                                       lambda trainer, selector=epoch_selector: selector(trainer.epoch))
                    result = model.train(resume=True, device=args.device)
                else:
                    source = model_source("yolo11n", args.model, ROOT.parent)
                    model = load_detector("yolo11n", source)
                    model.add_callback("on_train_epoch_start",
                                       lambda trainer, selector=epoch_selector: selector(trainer.epoch))
                    result = model.train(
                        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
                        batch=args.batch, workers=args.workers, device=args.device,
                        seed=seed, deterministic=True, amp=True,
                        project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
                    )
                candidate = Path(result.save_dir) / "weights/best.pt"
                checkpoint = candidate if candidate.is_file() else completed_checkpoint(run_dir, args.epochs)
            if checkpoint is None:
                raise FileNotFoundError(f"No completed compact checkpoint: {run_dir}")

            eval_dir = (pareto_root / "preference_selection/compact_trained" /
                        f"seeds/seed_{seed}")
            result_path = eval_dir / "selected_test_metrics.json"
            if not result_path.is_file():
                evaluate(dataset_root, pareto_root, selection, checkpoint, eval_dir, args)
            result = json.loads(result_path.read_text())
            for configuration, metrics in (("Raw", result["raw_test_metrics"]),
                                           ("Raw+selected", result["selected_test_metrics"])):
                row = {"dataset": dataset, "seed": seed,
                       "configuration": configuration, "selected_view": selected_view,
                       "model_path": str(checkpoint)}
                row.update({metric: metrics[metric] for metric in METRICS})
                records.append(row)
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate(records, output_root)


if __name__ == "__main__":
    main()
