"""Train and export cumulative or noise-awareness LE-CE ablations."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_config import load_classes
from detection_objective import (DetectionLowlightDataset, FrozenYoloObjective,
                                 detection_collate)
from extract_enhanced import (export_dataset, prepare_items, write_yaml)
from func import compute_losses_so, configure_detector_objective, move_batch
from ablation_model import AblationDCE_LE_CE, weights_init
from multi_exposure import shared_train_val


ROOT = Path(__file__).resolve().parent
VARIANTS = AblationDCE_LE_CE.VARIANTS
ARCHITECTURE_VARIANTS = ("le_only", "le_ce_no_gate", "le_ce_gated", "full")
NOISE_VARIANTS = (
    "le_ce_gated",
    "le_ce_gated_noise_le",
    "le_ce_gated_noise_ce",
    "le_ce_gated_noise_loss",
    "full",
)
NOISE_LOSS_VARIANTS = {"le_ce_gated_noise_loss", "full"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loaders(args):
    dataset = DetectionLowlightDataset(args.train_dir, args.dataset_root)
    train_set, val_set = shared_train_val(dataset, args.dataset_root / "splits")
    test_set = DetectionLowlightDataset(args.test_dir, args.dataset_root)
    generator = torch.Generator().manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, num_workers=args.workers,
                  collate_fn=detection_collate)
    return (
        DataLoader(train_set, shuffle=True, generator=generator, **common),
        DataLoader(val_set, shuffle=False, **common),
        DataLoader(test_set, shuffle=False, **common),
    )


def objective(model, images, targets, args, variant):
    return compute_losses_so(
        model, images, targets, args.exposure,
        noise_aware_loss=(variant in NOISE_LOSS_VARIANTS),
    )[0]


@torch.no_grad()
def evaluate(model, loader, args, variant, device):
    model.eval()
    total = count = 0
    for batch in loader:
        images, targets = move_batch(batch, device)
        loss = objective(model, images, targets, args, variant)
        total += float(loss) * len(images)
        count += len(images)
    return total / max(count, 1)


def train_variant(variant, args, device):
    seed_everything(args.seed)
    train_loader, val_loader, test_loader = loaders(args)
    model = AblationDCE_LE_CE(variant=variant).to(device)
    model.apply(weights_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = args.output_root / "checkpoints" / variant / "best_model.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    stale = 0
    rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = count = 0
        for batch in train_loader:
            images, targets = move_batch(batch, device)
            loss = objective(model, images, targets, args, variant)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            count += len(images)
        train_loss = total / max(count, 1)
        val_loss = evaluate(model, val_loader, args, variant, device)
        test_loss = evaluate(model, test_loader, args, variant, device)
        rows.append({"variant": variant, "epoch": epoch, "train_loss": train_loss,
                     "val_loss": val_loss, "test_loss": test_loss})
        print(f"{variant} epoch={epoch} train={train_loss:.6f} "
              f"val={val_loss:.6f} test={test_loss:.6f}")
        if val_loss < best - args.min_delta:
            best, stale = val_loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
        if not args.no_patience and stale >= args.patience:
            print(f"Early stopping {variant} at epoch {epoch}")
            break
    (checkpoint.parent / "training_complete.json").write_text(json.dumps({
        "variant": variant, "epochs_requested": args.epochs,
        "epochs_completed": rows[-1]["epoch"], "best_val_loss": best,
        "exposure": args.exposure, "seed": args.seed,
    }, indent=2))
    return checkpoint, rows


def export_variants(args, checkpoints, device):
    class_names = load_classes(args.dataset_root)
    items = prepare_items(args.source_train_dir, args.source_test_dir,
                          args.dataset_root / "Groundtruth",
                          args.dataset_root / "splits", 0.375, args.seed,
                          class_names)
    yolo_root = args.output_root / "yolo"
    exported = []
    for index, variant in enumerate(args.variants):
        model = AblationDCE_LE_CE(variant=variant).to(device).eval()
        model.load_state_dict(torch.load(checkpoints[variant], map_location=device))
        view_root = yolo_root / "enhanced" / f"yolo_enhanced_{index}"
        counts = export_dataset(items, view_root, model, tag="corr", resume=args.resume)
        write_yaml(yolo_root / f"ablation_{index}.yaml", view_root, class_names)
        exported.append({"index": index, "solution": variant, "view_name": variant,
                         "checkpoint": str(checkpoints[variant].resolve()),
                         "dataset": str(view_root.resolve()), **counts})
    raw_root = yolo_root / "raw"
    export_dataset(items, raw_root, resume=args.resume)
    write_yaml(yolo_root / "ablation_raw.yaml", raw_root, class_names)
    (yolo_root / "classes.txt").write_text("\n".join(class_names) + "\n")
    (yolo_root / "export_manifest.json").write_text(json.dumps(exported, indent=2))
    print(f"Exported ablation datasets to {yolo_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--detector-checkpoint", type=Path, default=None)
    parser.add_argument("--study", choices=("architecture", "noise"),
                        default="architecture",
                        help="Select the default variant set; --variants overrides it")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=None)
    parser.add_argument("--exposure", type=float, default=0.60)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--det-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--no-patience", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.variants is None:
        args.variants = list(NOISE_VARIANTS if args.study == "noise"
                             else ARCHITECTURE_VARIANTS)

    args.dataset_root = args.dataset_root.resolve()
    args.output_root = args.output_root.resolve()
    args.source_train_dir = args.dataset_root / "images/train"
    args.source_test_dir = args.dataset_root / "images/test"
    args.train_dir, args.test_dir = args.source_train_dir, args.source_test_dir
    cache = args.dataset_root / "enhancement_cache"
    if (cache / "cache_manifest.json").is_file():
        args.train_dir, args.test_dir = cache / "train", cache / "test"
        print(f"Using lossless enhancement cache: {cache}")
    if args.detector_checkpoint is None:
        args.detector_checkpoint = (args.output_root.parent / "raw_detector/yolo/training/"
                                    "raw_only/yolo11/weights/best.pt")
    if not args.skip_training and not args.detector_checkpoint.is_file():
        raise FileNotFoundError(f"Raw-trained guidance detector not found: {args.detector_checkpoint}")

    device = torch.device(args.device)
    checkpoints = {variant: args.output_root / "checkpoints" / variant / "best_model.pth"
                   for variant in args.variants}
    all_rows = []
    if not args.skip_training:
        configure_detector_objective(
            FrozenYoloObjective(args.detector_checkpoint, device,
                                len(load_classes(args.dataset_root))),
            args.det_weight,
        )
        for variant in args.variants:
            complete = checkpoints[variant].parent / "training_complete.json"
            if args.resume and checkpoints[variant].is_file() and complete.is_file():
                print(f"Reusing completed {variant} checkpoint")
                continue
            checkpoints[variant], rows = train_variant(variant, args, device)
            all_rows.extend(rows)
        if all_rows:
            loss_csv = args.output_root / "ablation_losses.csv"
            loss_csv.parent.mkdir(parents=True, exist_ok=True)
            previous = []
            if args.resume and loss_csv.is_file():
                with loss_csv.open(newline="") as handle:
                    previous = list(csv.DictReader(handle))
                trained = {row["variant"] for row in all_rows}
                previous = [row for row in previous if row["variant"] not in trained]
            with loss_csv.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
                writer.writeheader()
                writer.writerows(previous + all_rows)
            print(f"Saved {loss_csv}")

    missing = [path for path in checkpoints.values() if not path.is_file()]
    if not args.skip_export and missing:
        raise FileNotFoundError(f"Missing ablation checkpoints: {missing}")
    if not args.skip_export:
        export_variants(args, checkpoints, device)


if __name__ == "__main__":
    main()
