"""Validate and deduplicate a finished image-quality checkpoint without rescoring."""

import argparse
import csv
import shutil
from pathlib import Path

from compare_external_quality import summarize, write_summary
from evaluate_enhancement_quality import IMAGE_EXTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args()

    with args.summary_csv.open(newline="") as handle:
        methods = [row["method"] for row in csv.DictReader(handle)]
    if not methods or "Raw" not in methods or len(methods) != len(set(methods)):
        raise ValueError("Summary must contain unique method rows including Raw")
    raw_names = {str(path.relative_to(args.raw_dir)) for path in args.raw_dir.rglob("*")
                 if path.is_file() and path.suffix.lower() in
                 {suffix.lower() for suffix in IMAGE_EXTS}}
    if not raw_names:
        raise ValueError(f"No Raw images found in {args.raw_dir}")

    with args.checkpoint_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not {"method", "image", "niqe"}.issubset(fields):
            raise ValueError("Checkpoint must contain method, image, and niqe fields")
        scores = {}
        duplicates = malformed = 0
        for row in reader:
            method, image = row.get("method"), row.get("image")
            if not image or not row.get("niqe"):
                malformed += 1
                continue
            if method not in methods or image not in raw_names:
                raise ValueError(f"Unexpected valid checkpoint row: {method}, {image}")
            key = method, image
            if key in scores:
                if row != scores[key]:
                    raise ValueError(f"Conflicting duplicate scores for {method}, {image}")
                duplicates += 1
            else:
                scores[key] = row
    expected = {(method, image) for method in methods for image in raw_names}
    if set(scores) != expected:
        missing = sorted(expected - set(scores))
        raise ValueError(f"Checkpoint incomplete: {len(missing)} missing scores, first={missing[:3]}")

    args.archive_dir.mkdir(parents=True, exist_ok=True)
    for source in (args.checkpoint_csv, args.summary_csv):
        archived = args.archive_dir / source.name
        if archived.exists():
            raise FileExistsError(f"Archive already exists: {archived}")
        shutil.copy2(source, archived)

    temporary = args.checkpoint_csv.with_suffix(args.checkpoint_csv.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scores[key] for key in sorted(scores))
    temporary.replace(args.checkpoint_csv)
    metric_fields = [field for field in fields if field not in {"method", "image"}]
    write_summary(args.summary_csv, summarize(scores, methods, metric_fields))
    print(f"Validated {len(raw_names)} Raw images and {len(methods)} methods")
    print(f"Retained {len(scores)} unique scores; removed {duplicates} duplicates "
          f"and {malformed} malformed rows")
    print(f"Archived originals in {args.archive_dir}")


if __name__ == "__main__":
    main()
