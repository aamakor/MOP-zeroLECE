"""Merge image-quality summary CSV files by method, including partial inputs."""

import argparse
import csv
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--add", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = read_csv(args.base)
    additions = read_csv(args.add)
    if not base and not additions:
        raise RuntimeError("Both CSV files are empty")
    if not all("method" in row for row in base + additions):
        raise RuntimeError("Both CSV files must contain a 'method' column")
    for label, rows in (("base", base), ("additions", additions)):
        methods = [row["method"] for row in rows]
        if len(methods) != len(set(methods)):
            raise RuntimeError(f"Duplicate method rows in {label} CSV")

    fields = list(dict.fromkeys(
        [key for row in base for key in row] +
        [key for row in additions for key in row]
    ))
    merged_by_method = {
        row["method"]: {field: row.get(field, "") for field in fields}
        for row in base
    }
    for extra in additions:
        method = extra["method"]
        row = merged_by_method.setdefault(method, {field: "" for field in fields})
        row["method"] = method
        for key, value in extra.items():
            if value not in (None, ""):
                row[key] = value
    merged = list(merged_by_method.values())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(merged[0]))
        writer.writeheader()
        writer.writerows(merged)
    print(f"Merged {len(additions)} incoming rows across {len(merged)} methods into {args.output}")


if __name__ == "__main__":
    main()
