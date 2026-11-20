"""Compare enhancement outputs on the same Raw images, with resumable IQA."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from evaluate_enhancement_quality import (
    IMAGE_EXTS,
    LearnedQualityMetrics,
    matching_image,
    metrics,
    read_rgb,
)


CORE_METRICS = (
    "mean_luminance", "entropy_bits", "dark_pixels_pct",
    "saturated_pixels_pct", "color_cast_rgb_mean_gap", "loe_pct",
    "dark_flat_noise_delta", "dark_flat_noise_ratio", "dark_flat_pixels",
)


def parse_method(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use METHOD=OUTPUT_DIRECTORY")
    label, folder = value.split("=", 1)
    if not label or not folder:
        raise argparse.ArgumentTypeError("Use METHOD=OUTPUT_DIRECTORY")
    return label, Path(folder)


def output_image(folder, relative, raw_path):
    exact = folder / relative
    if exact.is_file():
        return exact
    # LE-CE exports append _init or _corr; they may also use a different
    # extension from the Raw image. matching_image checks both suffixes.
    candidate = matching_image(folder / relative.parent, raw_path, 0)
    if candidate is not None:
        return candidate
    for extension in IMAGE_EXTS:
        candidate = folder / relative.parent / f"{raw_path.stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No output for {relative} below {folder}")


def read_checkpoint(path, wanted_fields):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not {"method", "image", *wanted_fields}.issubset(fields):
            raise ValueError(
                f"Checkpoint {path} lacks fields required by this run. "
                "Use a different --output-csv or --checkpoint-csv."
            )
        rows = {(row["method"], row["image"]): row for row in reader}
    return fields, rows


def summarize(rows, methods, fields):
    output = []
    for method in methods:
        items = [row for (label, _), row in rows.items() if label == method]
        if not items:
            continue
        record = {"method": method, "images": len(items)}
        for field in fields:
            values = np.asarray(
                [float(row[field]) if row.get(field) not in (None, "")
                 else np.nan for row in items], dtype=float)
            valid = values[np.isfinite(values)]
            record[f"{field}_mean"] = float(valid.mean()) if valid.size else float("nan")
            record[f"{field}_std"] = (
                float(valid.std(ddof=1)) if valid.size > 1 else
                0.0 if valid.size == 1 else float("nan")
            )
        output.append(record)
    return output


def merge_summaries(previous, current):
    methods = {}
    for row in previous:
        methods[row["method"]] = dict(row)
    for row in current:
        existing = methods.setdefault(row["method"], {"method": row["method"]})
        existing.update({key: value for key, value in row.items()
                         if value not in (None, "")})
    return list(methods.values())


def write_summary(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", type=parse_method, required=True,
                        metavar="METHOD=OUTPUT_DIRECTORY")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--checkpoint-csv", type=Path,
                        help="Per-image checkpoint CSV (defaults beside output CSV).")
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Flush the checkpoint every N new rows (default: 25).")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed method/image evaluations from the checkpoint.")
    parser.add_argument("--merge-existing", action="store_true",
                        help="Merge new summary columns into an existing output CSV by method.")
    parser.add_argument("--disable-brisque", action="store_true")
    parser.add_argument("--disable-niqe", action="store_true")
    parser.add_argument("--only-niqe", action="store_true",
                        help="Compute NIQE only, omitting BRISQUE and diagnostics.")
    parser.add_argument("--require-brisque", action="store_true")
    parser.add_argument("--require-niqe", action="store_true")
    parser.add_argument("--iqa-device", default="cpu")
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")
    if args.only_niqe and args.disable_niqe:
        parser.error("--only-niqe cannot be combined with --disable-niqe")
    if args.only_niqe and args.require_brisque:
        parser.error("--only-niqe cannot be combined with --require-brisque")
    if not args.raw_dir.is_dir():
        raise FileNotFoundError(f"Raw image directory not found: {args.raw_dir}")
    labels = [label for label, _ in args.methods]
    if "Raw" in labels or len(labels) != len(set(labels)):
        parser.error("Method labels must be unique and must not include Raw")
    for label, folder in args.methods:
        if not folder.is_dir():
            raise FileNotFoundError(f"{label}: output directory not found: {folder}")

    use_brisque = not (args.only_niqe or args.disable_brisque)
    use_niqe = args.only_niqe or not args.disable_niqe
    learned = LearnedQualityMetrics(
        use_brisque=use_brisque, use_niqe=use_niqe, device=args.iqa_device,
        require_brisque=args.require_brisque,
        require_niqe=args.require_niqe or args.only_niqe,
    )
    metric_fields = (["niqe"] if args.only_niqe else
                     [*CORE_METRICS] +
                     (["brisque"] if learned.brisque is not None else []) +
                     (["niqe"] if learned.niqe is not None else []))

    raw_files = sorted(path for path in args.raw_dir.rglob("*")
                       if path.is_file() and path.suffix.lower() in
                       {extension.lower() for extension in IMAGE_EXTS})
    if not raw_files:
        raise RuntimeError(f"No Raw images found in {args.raw_dir}")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint_csv or args.output_csv.with_name(
        args.output_csv.stem + ".per_image.csv")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        if not args.resume:
            raise FileExistsError(f"Checkpoint exists: {checkpoint}; use --resume")
        checkpoint_fields, done = read_checkpoint(checkpoint, metric_fields)
    else:
        checkpoint_fields = ["method", "image", *metric_fields]
        done = {}
    expected = {(label, str(path.relative_to(args.raw_dir)))
                for path in raw_files for label in ["Raw", *labels]}
    completed = len(expected.intersection(done))
    if completed:
        print(f"Resuming from {completed} completed evaluations")

    with checkpoint.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=checkpoint_fields)
        if handle.tell() == 0:
            writer.writeheader()
        newly_recorded = 0
        with tqdm(total=len(expected), initial=completed,
                  desc="Quality metrics", unit="image-method") as progress:
            for raw_path in raw_files:
                relative = raw_path.relative_to(args.raw_dir)
                relative_name = str(relative)
                needed = [label for label in ["Raw", *labels]
                          if (label, relative_name) not in done]
                if not needed:
                    continue
                raw = read_rgb(raw_path)
                for label in needed:
                    image = raw if label == "Raw" else read_rgb(
                        output_image(dict(args.methods)[label], relative, raw_path))
                    if image.shape != raw.shape:
                        image = cv2.resize(image, (raw.shape[1], raw.shape[0]),
                                           interpolation=cv2.INTER_AREA)
                    scores = (learned.score(image) if args.only_niqe else
                              metrics(raw, image, .20, 250 / 255, 48, learned))
                    row = {"method": label, "image": relative_name, **scores}
                    writer.writerow(row)
                    done[(label, relative_name)] = row
                    newly_recorded += 1
                    progress.update(1)
                    progress.set_postfix_str(label)
                    if newly_recorded % args.checkpoint_every == 0:
                        handle.flush()
        handle.flush()

    summary = summarize(done, ["Raw", *labels], metric_fields)
    if args.merge_existing and args.output_csv.is_file():
        with args.output_csv.open(newline="") as handle:
            summary = merge_summaries(list(csv.DictReader(handle)), summary)
    write_summary(args.output_csv, summary)
    print(f"Saved {len(summary)} method summaries to {args.output_csv}")
    for name, count in learned.failures.items():
        if count:
            print(f"{name} failed for {count} images; those scores are NaN in the checkpoint")


if __name__ == "__main__":
    main()
