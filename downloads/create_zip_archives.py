#!/usr/bin/env python3
"""Create upload-ready Zip64 archives for the MOP-ZeroLECE release."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile


ARCHIVES = {
    "checkpoints": ("mop-zerolece-checkpoints.zip", "checkpoints.txt", False),
    "enhanced-images": (
        "mop-zerolece-enhanced-images.zip",
        "enhanced-image-directories.txt",
        False,
    ),
    "prediction-cache": (
        "mop-zerolece-prediction-cache.zip",
        "prediction-cache-directories.txt",
        True,
    ),
    "baseline-outputs": (
        "mop-zerolece-baseline-outputs.zip",
        "baseline-output-directories.txt",
        False,
    ),
}


def manifest_files(source_root: Path, manifest: Path):
    seen: set[str] = set()
    for raw_line in manifest.read_text().splitlines():
        relative = raw_line.strip()
        if not relative:
            continue
        source = source_root / relative
        if source.is_dir():
            candidates = (path for path in source.rglob("*") if path.is_file())
        elif source.is_file():
            candidates = iter((source,))
        else:
            raise FileNotFoundError(source)
        for path in candidates:
            archive_name = path.relative_to(source_root).as_posix()
            if archive_name not in seen:
                seen.add(archive_name)
                yield path, archive_name


def write_archive(
    archive_path: Path,
    files,
    compress: bool,
) -> None:
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    kwargs = {"compression": compression, "allowZip64": True}
    if compress:
        kwargs["compresslevel"] = 1
    with zipfile.ZipFile(archive_path, mode="w", **kwargs) as output:
        for index, (path, archive_name) in enumerate(files, start=1):
            output.write(path, archive_name)
            if index % 10_000 == 0:
                print(f"  archived {index:,} files", flush=True)
    print(f"  completed {archive_path.name}", flush=True)


def write_checksum(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    checksum_path = path.with_suffix(path.suffix + ".sha256")
    checksum_path.write_text(f"{digest.hexdigest()}  {path.name}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--only",
        choices=[*ARCHIVES, "paper-results"],
        nargs="+",
        help="Create only the selected archives; the default creates all five.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest_root = repo_root / "downloads" / "manifests"
    args.output_root.mkdir(parents=True, exist_ok=True)
    selected = args.only or [*ARCHIVES, "paper-results"]

    for key in selected:
        if key == "paper-results":
            archive_path = args.output_root / "mop-zerolece-paper-results.zip"
            roots = [repo_root / "results", repo_root / "data" / "splits"]
            files = (
                (path, path.relative_to(repo_root).as_posix())
                for root in roots
                for path in root.rglob("*")
                if path.is_file()
            )
            print(f"Creating {archive_path.name}", flush=True)
            write_archive(archive_path, files, compress=True)
            write_checksum(archive_path)
            continue

        archive_name, manifest_name, compress = ARCHIVES[key]
        archive_path = args.output_root / archive_name
        print(f"Creating {archive_path.name}", flush=True)
        files = manifest_files(args.source_root, manifest_root / manifest_name)
        write_archive(archive_path, files, compress=compress)
        write_checksum(archive_path)


if __name__ == "__main__":
    main()

