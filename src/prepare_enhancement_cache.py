"""Create a lossless 256x256 cache for enhancement-model data loading."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def cache_one(item):
    source = Path(item[0])
    target = Path(item[1])
    size = item[2]
    if target.is_file():
        try:
            with Image.open(target) as cached:
                if cached.mode == "RGB" and cached.size == (size, size):
                    return "existing"
        except OSError:
            pass

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with Image.open(source) as image:
        image = image.convert("RGB")
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        image.save(temporary, format="PNG", optimize=False)
    temporary.replace(target)
    return "created"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    image_root = args.dataset_root / "images"
    cache_root = args.dataset_root / "enhancement_cache"
    items = []
    split_counts = {}
    for split in ("train", "test"):
        source_root = image_root / split
        sources = sorted(path for path in source_root.rglob("*")
                         if path.is_file() and path.suffix in EXTENSIONS)
        if not sources:
            raise FileNotFoundError(f"No images found below {source_root}")
        split_counts[split] = len(sources)
        for source in sources:
            relative = source.relative_to(source_root).with_suffix(".png")
            items.append((str(source), str(cache_root / split / relative), args.size))

    counts = {"created": 0, "existing": 0}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, status in enumerate(executor.map(cache_one, items, chunksize=8), 1):
            counts[status] += 1
            if index % 250 == 0 or index == len(items):
                print(f"Cached {index}/{len(items)} images", flush=True)

    manifest = {
        "source": str(image_root.resolve()),
        "cache": str(cache_root.resolve()),
        "size": args.size,
        "format": "lossless RGB PNG",
        "resize": "Pillow Image.Resampling.LANCZOS",
        "splits": split_counts,
        "files_created": counts["created"],
        "files_reused": counts["existing"],
    }
    (cache_root / "cache_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
