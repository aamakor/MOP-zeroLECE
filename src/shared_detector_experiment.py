"""Train one detector on balanced Raw, Pareto, and Exposure families."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from dataset_config import load_classes
from detector_backend import (ARCHITECTURES, architecture_root, load_detector,
                              model_source, run_name)


ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def saved_amp_setting(run_dir):
    """Read the AMP setting stored by Ultralytics for an interrupted run."""
    args_file = run_dir / "args.yaml"
    if not args_file.is_file():
        return None
    for line in args_file.read_text().splitlines():
        if line.startswith("amp:"):
            value = line.split(":", 1)[1].strip().lower()
            if value in {"true", "false"}:
                return value == "true"
    return None


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True, cwd=ROOT.parent)


def replace_link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        temporary.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def enhanced_views(data_root, split="train"):
    views = []
    for path in (data_root / "enhanced").glob("yolo_enhanced_*"):
        try:
            index = int(path.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        images = path / "images" / split
        if images.is_dir():
            views.append((index, images))
    return sorted(views)


def matching_enhanced(view_root, raw_relative, index):
    suffix = "_init" if index == 0 else "_corr"
    folder = view_root / raw_relative.parent
    candidates = [folder / f"{raw_relative.stem}{suffix}{raw_relative.suffix}"]
    candidates += [folder / f"{raw_relative.stem}{suffix}{ext}" for ext in IMAGE_EXTS]
    return next((path for path in candidates if path.is_file()), None)


def prepare_balanced_data(pareto_data, exposure_data, shared_root, seed, classes):
    """Create one slot per image with equal Raw/Pareto/Exposure family use."""
    raw_root = pareto_data / "raw"
    raw_train = raw_root / "images/train"
    pareto_views = enhanced_views(pareto_data)
    exposure_views = enhanced_views(exposure_data)
    if not pareto_views or not exposure_views:
        raise FileNotFoundError("Both Pareto and Exposure training views are required.")

    mixed = shared_root / "yolo/mixed/balanced_families"
    slots = []
    for raw_image in sorted(raw_train.rglob("*")):
        if not raw_image.is_file() or raw_image.suffix not in IMAGE_EXTS:
            continue
        relative = raw_image.relative_to(raw_train)
        pareto = [matching_enhanced(folder, relative, index)
                  for index, folder in pareto_views]
        exposure = [matching_enhanced(folder, relative, index)
                    for index, folder in exposure_views]
        if any(path is None for path in pareto + exposure):
            raise FileNotFoundError(f"Incomplete enhanced family for {relative}")
        destination = mixed / "images/train" / relative
        label_source = raw_root / "labels/train" / relative.with_suffix(".txt")
        label_destination = mixed / "labels/train" / relative.with_suffix(".txt")
        replace_link(label_source, label_destination)
        slots.append((destination, raw_image, pareto, exposure))
    if not slots:
        raise FileNotFoundError(f"No Raw training images found below {raw_train}")

    def select_epoch(epoch):
        rng = random.Random(seed + epoch)
        families = [position % 3 for position in range(len(slots))]
        rng.shuffle(families)
        family_members = {1: [], 2: []}
        for position, family in enumerate(families):
            if family in family_members:
                family_members[family].append(position)
        view_choice = {}
        for family, members in family_members.items():
            count = len(pareto_views if family == 1 else exposure_views)
            choices = [position % count for position in range(len(members))]
            rng.shuffle(choices)
            view_choice.update({slot: choice for slot, choice in zip(members, choices)})
        for position, (destination, raw, pareto, exposure) in enumerate(slots):
            family = families[position]
            source = raw if family == 0 else (
                pareto[view_choice[position]] if family == 1
                else exposure[view_choice[position]])
            replace_link(source, destination)
        counts = [families.count(index) for index in range(3)]
        (mixed / "current_epoch.json").write_text(json.dumps({
            "epoch": epoch, "seed": seed,
            "raw": counts[0], "pareto": counts[1], "exposure": counts[2],
        }, indent=2))

    select_epoch(0)
    yaml_path = shared_root / "yolo/shared_raw_pareto_exposure.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        f"path: {mixed.resolve()}\n"
        "train: images/train\n"
        f"val: {(raw_root / 'images/val').resolve()}\n"
        f"test: {(raw_root / 'images/test').resolve()}\n"
        "names:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(classes)) + "\n")
    (mixed / "sampling.json").write_text(json.dumps({
        "strategy": "balanced_families",
        "families": ["Raw", "Pareto", "Exposure"],
        "samples_per_epoch": len(slots),
        "pareto_views": len(pareto_views),
        "exposure_views": len(exposure_views),
        "seed": seed,
    }, indent=2))
    return yaml_path, select_epoch


def summarize_wbf(shared_root, seeds):
    rows = []
    for seed in seeds:
        for method in ("Pareto", "Exposure"):
            path = shared_root / "wbf" / f"seed_{seed}" / method.lower() / "wbf_metrics.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            metrics = json.loads(path.read_text())
            rows.append({"seed": seed, "method": method,
                         "mAP50": metrics["mAP50"],
                         "mAP50_95": metrics["mAP50_95"]})
    runs = pd.DataFrame(rows)
    output = shared_root / "seed_summary"
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "shared_wbf_by_seed.csv", index=False)
    summary = []
    for method, group in runs.groupby("method", sort=False):
        summary.append({
            "method": method, "runs": len(group),
            "mAP50_mean": group.mAP50.mean(), "mAP50_std": group.mAP50.std(ddof=1),
            "mAP50_95_mean": group.mAP50_95.mean(),
            "mAP50_95_std": group.mAP50_95.std(ddof=1),
        })
    pd.DataFrame(summary).to_csv(output / "shared_wbf_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pareto-root", type=Path, required=True)
    parser.add_argument("--exposure-root", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable automatic mixed precision for fresh training runs.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip completed seeds and resume partial seeds from last.pt.")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--skip-wbf", action="store_true")
    args = parser.parse_args()
    # Preserve the established YOLO11n layout while isolating every additional
    # architecture below shared/<architecture>/.
    args.shared_root = architecture_root(args.shared_root, args.architecture)

    classes = load_classes(args.dataset_root)
    checkpoints = {}
    for seed in args.seeds:
        run_dir = (args.shared_root / "yolo/training/seeds" / f"seed_{seed}" /
                   "raw_pareto_exposure/balanced_families" /
                   run_name(args.architecture))
        checkpoint = run_dir / "weights/best.pt"
        last_checkpoint = run_dir / "weights/last.pt"
        results_csv = run_dir / "results.csv"
        checkpoints[seed] = checkpoint
        if args.skip_training:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            continue
        completed = False
        if results_csv.is_file() and checkpoint.is_file():
            results = pd.read_csv(results_csv)
            if not results.empty:
                epoch_column = results.columns[0]
                completed = int(float(results.iloc[-1][epoch_column])) >= args.epochs
        if args.resume and completed:
            print(f"Seed {seed} already completed {args.epochs} epochs; reusing {checkpoint}")
            continue
        yaml_path, selector = prepare_balanced_data(
            args.pareto_root / "yolo", args.exposure_root / "yolo",
            args.shared_root, seed, classes)
        resume_seed = args.resume and last_checkpoint.is_file()
        checkpoint_amp = saved_amp_setting(run_dir) if resume_seed else None
        if resume_seed and args.no_amp and checkpoint_amp is not False:
            raise ValueError(
                f"Cannot disable AMP while resuming {last_checkpoint}: "
                "Ultralytics restores the checkpoint's training settings. "
                f"The saved AMP setting is {checkpoint_amp!r}. Start a fresh "
                "run from a valid checkpoint instead."
            )
        model = load_detector(
            args.architecture,
            last_checkpoint if resume_seed else
            model_source(args.architecture, args.model, ROOT),
        )
        model.add_callback("on_train_epoch_start",
                           lambda trainer, choose=selector: choose(trainer.epoch))
        if resume_seed:
            print(f"Resuming seed {seed} from {last_checkpoint}")
            model.train(resume=True, device=args.device)
        else:
            model.train(
                data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, workers=args.workers, device=args.device,
                amp=not args.no_amp,
                seed=seed, deterministic=args.architecture == "yolo11n",
                project=str((args.shared_root / "yolo/training/seeds" / f"seed_{seed}" /
                             "raw_pareto_exposure/balanced_families").resolve()),
                name=run_name(args.architecture), exist_ok=True)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Training did not create {checkpoint}")

    model_pattern = str(checkpoints[args.seeds[0]]).replace(
        f"seed_{args.seeds[0]}", "seed_{seed}")
    if not args.skip_analysis:
        run([sys.executable, str(ROOT / "cross_method_exclusivity.py"),
             "--dataset-root", args.dataset_root,
             "--pareto-root", args.pareto_root,
             "--exposure-root", args.exposure_root,
             "--architecture", args.architecture,
             "--seeds", *map(str, args.seeds),
             "--confidence", str(args.confidence),
             "--model-pattern", model_pattern,
             "--detector-protocol", "shared_representation_aware",
             "--output-dir", args.shared_root / "seed_summary"])

    if not args.skip_wbf:
        for seed, checkpoint in checkpoints.items():
            for method, experiment in (("pareto", args.pareto_root),
                                       ("exposure", args.exposure_root)):
                run([sys.executable, str(ROOT / "wbf_ensemble.py"),
                     "--data-root", experiment / "yolo",
                     "--dataset-root", args.dataset_root,
                     "--architecture", args.architecture,
                     "--model-path", checkpoint,
                     "--mode", "both",
                     "--seed", str(seed),
                     "--output-dir", args.shared_root / "wbf" / f"seed_{seed}" / method])
        summarize_wbf(args.shared_root, args.seeds)


if __name__ == "__main__":
    main()
