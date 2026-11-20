import argparse
import json
import time
import os
from pathlib import Path
import pandas as pd
from utilr import *

import torch
from torch.utils.data import DataLoader, random_split
from detection_objective import (DetectionLowlightDataset, FrozenYoloObjective,
                                 detection_collate)
from dataset_config import load_classes

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "exdark"
PARETO_ROOT = PROJECT_ROOT / "experiments" / "exdark" / "pareto"
DEFAULT_PREFERENCES = [
    [0, -1, 0, -1, 0, -1],
    [-1, 0, -1, 0, 0, -1],
    [0, 0, 0, 0, -1, -1],
    [-1, -1, 0, 0, 0, -1],
]


def preference_argument(value):
    """Accept an inline JSON list or a JSON library file."""
    stripped = value.lstrip()
    if stripped.startswith(("[", "{")):
        data = json.loads(value)
    else:
        path = Path(value)
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"Preference JSON not found: {path}")
        data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("preferences", data.get("candidate_preferences"))
    if not isinstance(data, list) or not data:
        raise argparse.ArgumentTypeError(
            "Preferences must be a JSON list or an object containing 'preferences'."
        )
    return data

def get_args():
    parser = argparse.ArgumentParser(
        description="Train DCE-LE-CE low-light enhancement model"
    )

    # Training schedule
    parser.add_argument("--initial_epoch", type=int, default=50, help="Number of epochs for initial training.")
    parser.add_argument(
        "--initial_checkpoint",
        type=Path,
        default=None,
        help="Load this model checkpoint instead of retraining the initial model.",
    )
    parser.add_argument("--pred_epoch", type=int, default=7, help="Number of epochs for predictor step.") #5
    parser.add_argument("--corr_epoch", type=int, default=5, help="Number of epochs for corrector step.") #2
    parser.add_argument("--patience", type=int, default=10,
                        help="Validation epochs without sufficient improvement before stopping.")
    parser.add_argument("--min_delta", type=float, default=1e-4,
                        help="Minimum validation improvement for resetting patience.")
    parser.add_argument("--no_patience", action="store_true",
                        help="Train the initial solution for all initial epochs.")

    # Optimization
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)

    # Dataset
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DATASET_ROOT / "images/train")
    )
    parser.add_argument(
        "--test_data_dir",
        type=str,
        default=None,
        help="Optional separate test dataset used only for loss logging; no enhanced images are generated yet."
    )
    parser.add_argument("--test_only", action="store_true",
                        help="Evaluate a saved checkpoint on --test_data_dir without training.")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Checkpoint used with --test_only.")
    parser.add_argument("--val_ratio", type=float, default=0.375, help="Ratio of validation set size to training set size.") #0.2
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--detector-checkpoint", type=Path, required=True,
                        help="Dataset-specific Raw-only YOLO11n best.pt.")
    parser.add_argument("--det-weight", type=float, default=1.0)

    # Output
    parser.add_argument(
        "--snapshot_dir",
        type=str,
        default=str(PARETO_ROOT / "enhancement/checkpoints")
    )
    parser.add_argument(
        "--img_dir",
        type=str,
        default=str(PARETO_ROOT / "enhancement")
    )
    parser.add_argument("--loss_dir", type=Path, default=None,
                        help="CSV directory (default: snapshot_dir/../loss_logs).")
    parser.add_argument("--num_points", type=int, default=5,
                        help="Total solutions: initial point plus predictor/corrector branches.")
    parser.add_argument(
        "--preferences",
        type=preference_argument,
        default=DEFAULT_PREFERENCES,
        help="JSON list of six-objective preference vectors.",
    )

    # Device
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--num_workers", type=int, default=0)

    return parser.parse_args()



if __name__ == "__main__":
    args = get_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    #os.environ['CUDA_VISIBLE_DEVICES']='0'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_detector_objective(
        FrozenYoloObjective(args.detector_checkpoint, device,
                            len(load_classes(args.dataset_root))),
        args.det_weight)

    if args.test_only:
        if args.test_data_dir is None or args.checkpoint is None:
            raise ValueError("--test_only requires both --test_data_dir and --checkpoint.")
        testset = DetectionLowlightDataset(
            args.test_data_dir, args.dataset_root)
        testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False,
                                drop_last=False, num_workers=args.num_workers,
                                collate_fn=detection_collate)
        model = DCE_LE_CE().to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        test_total, test_losses = validate(model, testloader)
        loss_dir = args.loss_dir or Path(args.snapshot_dir).parent / "loss_logs"
        loss_dir.mkdir(parents=True, exist_ok=True)
        row = {"checkpoint": str(args.checkpoint.resolve()), "split": "test",
               "n_images": len(testset), "test_total": test_total}
        row.update({f"test_{name}": float(value)
                    for name, value in zip(LOSS_NAMES, test_losses)})
        pd.DataFrame([row]).to_csv(loss_dir / "test_only.csv", index=False)
        print("Test losses:", " | ".join(
            f"{name}:{value:.6f}" for name, value in zip(LOSS_NAMES, test_losses)))
        print(f"Saved test losses to {loss_dir / 'test_only.csv'}")
        raise SystemExit(0)

    # Dataset
    trainset = DetectionLowlightDataset(args.data_dir, args.dataset_root)

    train_size = int((1.0 - args.val_ratio) * len(trainset))
    val_size = len(trainset) - train_size

    train_set, val_set = random_split(
        trainset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    # Keep the exact enhancement train/validation membership for YOLO.
    split_dir = Path(args.data_dir).resolve().parents[1] / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    def split_id(path):
        path = Path(path)
        return f"{path.parent.name}/{path.stem}"

    train_ids = [split_id(trainset.data_list[i]) for i in train_set.indices]
    val_ids = [split_id(trainset.data_list[i]) for i in val_set.indices]
    (split_dir / "train_ids.txt").write_text("\n".join(train_ids) + "\n")
    (split_dir / "val_ids.txt").write_text("\n".join(val_ids) + "\n")
    print(f"Saved enhancement split IDs to {split_dir}")

    trainloader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        collate_fn=detection_collate
    )

    valloader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        collate_fn=detection_collate
    )

    hvp_loader = DataLoader(
        trainloader.dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=detection_collate
    )

    testloader = None
    if args.test_data_dir is not None:
        testset = DetectionLowlightDataset(args.test_data_dir, args.dataset_root)
        testloader = DataLoader(
            testset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            collate_fn=detection_collate
        )

    print("Training set size:", len(trainloader.dataset))
    print("Validation set size:", len(valloader.dataset))
    if testloader is not None:
        print("Test set size:", len(testloader.dataset))
    else:
        print("Test set was not evaluated. Pass --test_data_dir to evaluate it during training.")
    print("HVP loader size:", len(hvp_loader.dataset))

    # Model
    model = DCE_LE_CE().to(device)
    #model = DCE_LE_CE().cuda()
    model.apply(weights_init)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)
    
    """torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )"""

    # Output folders
    snapshot_dir = Path(args.snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    args.loss_dir = args.loss_dir or snapshot_dir.parent / "losses"
    args.loss_dir = Path(args.loss_dir)

    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    # Train
    """run(
        args.initial_epoch,
        args.pred_epoch,
        args.corr_epoch,
        optimizer,
        model,
        trainloader,
        valloader,
        hvp_loader,
        snapshot_dir,
        img_dir
    )"""


    start_time = time.perf_counter()
    runr(
        args.initial_epoch,
        args.pred_epoch,
        args.corr_epoch,
        optimizer,
        model,
        trainloader,
        valloader,
        hvp_loader,
        snapshot_dir,
        img_dir,
        num_points=args.num_points,
        loss_dir=args.loss_dir,
        preferences=args.preferences,
        initial_checkpoint=args.initial_checkpoint,
        testloader=testloader,
        patience=args.patience,
        min_delta=args.min_delta,
        use_patience=not args.no_patience,
    )
    elapsed = time.perf_counter() - start_time
    args.loss_dir.mkdir(parents=True, exist_ok=True)
    (args.loss_dir / "training_time.json").write_text(json.dumps({
        "training_seconds": elapsed,
        "training_minutes": elapsed / 60.0,
    }, indent=2))
    print(f"Pareto enhancement training time: {elapsed / 60.0:.2f} minutes")
