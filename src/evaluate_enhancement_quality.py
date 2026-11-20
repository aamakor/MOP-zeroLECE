"""Evaluate Raw, Pareto, Exposure, or ablation images without reference images."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


class LearnedQualityMetrics:
    """Load optional official-model IQA implementations once per run."""

    def __init__(self, use_brisque=True, use_niqe=True, device="cpu",
                 require_brisque=False, require_niqe=False):
        self.brisque = None
        self.niqe = None
        self.failures = {"BRISQUE": 0, "NIQE": 0}
        errors = {}
        if use_brisque:
            try:
                from imquality import brisque
                self.brisque = brisque
            except Exception as error:
                errors["BRISQUE"] = str(error)
        if use_niqe:
            try:
                import pyiqa
                self.niqe = pyiqa.create_metric("niqe", device=device)
            except Exception as error:
                errors["NIQE"] = str(error)
        if require_brisque and self.brisque is None:
            raise RuntimeError(f"BRISQUE is required but unavailable: {errors.get('BRISQUE')}")
        if require_niqe and self.niqe is None:
            raise RuntimeError(f"NIQE is required but unavailable: {errors.get('NIQE')}")
        for name, error in errors.items():
            print(f"Warning: {name} disabled: {error}")

    def brisque_score(self, image):
        """Run image-quality 1.2.7 with modern scikit-image/SciPy."""
        if self.brisque is None:
            return None
        import scipy

        # image-quality 1.2.7 calls removed APIs. Reproduce its published
        # two-scale calculation while adapting only those compatibility points.
        if not hasattr(scipy, "ndarray"):
            scipy.ndarray = np.ndarray
        module = self.brisque
        pil = Image.fromarray(np.round(image * 255).astype(np.uint8))
        first = module.Brisque(pil)
        downscaled = module.skimage.transform.rescale(
            first.image, 0.5, order=2, mode="constant", anti_aliasing=False,
            channel_axis=None,
        )
        downscaled_rgb = np.repeat(downscaled[..., None], 3, axis=2)
        second = module.Brisque(downscaled_rgb)
        features = np.concatenate([first.features, second.features])
        return float(module.predict(module.scale_features(features)))

    def niqe_score(self, image):
        if self.niqe is None:
            return None
        import torch

        tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)
        with torch.inference_mode():
            return float(self.niqe(tensor).reshape(-1)[0].cpu())

    def score(self, image):
        result = {}
        try:
            brisque = self.brisque_score(image)
        except Exception as error:
            self.failures["BRISQUE"] += 1
            if self.failures["BRISQUE"] == 1:
                print(f"Warning: BRISQUE failed for an image; storing NaN and continuing: {error}")
            brisque = float("nan")
        try:
            niqe = self.niqe_score(image)
        except Exception as error:
            self.failures["NIQE"] += 1
            if self.failures["NIQE"] == 1:
                print(f"Warning: NIQE failed for an image; storing NaN and continuing: {error}")
            niqe = float("nan")
        if brisque is not None:
            result["brisque"] = brisque
        if niqe is not None:
            result["niqe"] = niqe
        return result


def view_name(root, index):
    manifest = root / "export_manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        entries = data.get("views", []) if isinstance(data, dict) else data
        for position, item in enumerate(entries):
            if int(item.get("index", position)) == index:
                return str(item.get("view_name", f"view_{index}"))
    return "P0" if index == 0 else f"P{index}"


def enhanced_views(root):
    enhanced_root = root / "enhanced"
    if not enhanced_root.exists():
        enhanced_root = root / "yolo_enhanced"
    result = []
    for path in enhanced_root.glob("yolo_enhanced_*"):
        try:
            index = int(path.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        folder = path / "images" / "test"
        if folder.exists():
            result.append((index, view_name(root, index), folder))
    return sorted(result)


def matching_image(folder, source, index):
    suffix = "_init" if index == 0 else "_corr"
    suffixes = [suffix, "_corr", "_init"]
    candidates = []
    for item in dict.fromkeys(suffixes):
        candidates.append(folder / f"{source.stem}{item}{source.suffix}")
        candidates.extend(folder / f"{source.stem}{item}{ext}" for ext in IMAGE_EXTS)
    candidates.append(folder / source.name)
    return next((path for path in candidates if path.exists()), None)


def parse_root(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use LABEL=PATH, for example Pareto=experiments/exdark/pareto/yolo")
    label, path = value.split("=", 1)
    return label, Path(path)


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def luminance(image):
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def entropy(gray):
    hist = np.histogram(gray, bins=256, range=(0.0, 1.0))[0].astype(np.float64)
    probabilities = hist[hist > 0] / max(hist.sum(), 1.0)
    return float(-(probabilities * np.log2(probabilities)).sum())


def lightness_order_error(raw, enhanced, size=48, block=128):
    """Percentage of pixel pairs whose relative lightness order is reversed."""
    raw_l = cv2.resize(raw.max(axis=2), (size, size), interpolation=cv2.INTER_AREA).reshape(-1)
    out_l = cv2.resize(enhanced.max(axis=2), (size, size), interpolation=cv2.INTER_AREA).reshape(-1)
    disagreements = valid = 0
    for start in range(0, raw_l.size, block):
        raw_diff = raw_l[start:start + block, None] - raw_l[None, :]
        out_diff = out_l[start:start + block, None] - out_l[None, :]
        usable = (np.abs(raw_diff) > 1 / 255) | (np.abs(out_diff) > 1 / 255)
        disagreements += np.count_nonzero((raw_diff * out_diff < 0) & usable)
        valid += np.count_nonzero(usable)
    return 100.0 * disagreements / max(valid, 1)


def noise_statistics(raw_gray, out_gray):
    raw_blur = cv2.GaussianBlur(raw_gray, (5, 5), 0)
    out_blur = cv2.GaussianBlur(out_gray, (5, 5), 0)
    gx = cv2.Sobel(raw_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(raw_blur, cv2.CV_32F, 0, 1, ksize=3)
    mask = (raw_gray < 0.30) & (np.hypot(gx, gy) < 0.08)
    if np.count_nonzero(mask) < 32:
        return float("nan"), float("nan"), int(mask.sum())
    raw_sigma = float(np.std((raw_gray - raw_blur)[mask]))
    out_sigma = float(np.std((out_gray - out_blur)[mask]))
    return out_sigma - raw_sigma, out_sigma / max(raw_sigma, 1e-6), int(mask.sum())


def metrics(raw, image, dark_threshold, saturated_threshold, loe_size,
            learned_metrics):
    gray = luminance(image)
    raw_gray = luminance(raw)
    channel_means = image.mean(axis=(0, 1))
    pairs = [abs(channel_means[0] - channel_means[1]),
             abs(channel_means[0] - channel_means[2]),
             abs(channel_means[1] - channel_means[2])]
    noise_delta, noise_ratio, noise_pixels = noise_statistics(raw_gray, gray)
    result = {
        "mean_luminance": float(gray.mean()),
        "entropy_bits": entropy(gray),
        "dark_pixels_pct": float(100 * np.mean(gray < dark_threshold)),
        "saturated_pixels_pct": float(100 * np.mean(image.max(axis=2) >= saturated_threshold)),
        "color_cast_rgb_mean_gap": float(np.mean(pairs)),
        "loe_pct": lightness_order_error(raw, image, loe_size),
        "dark_flat_noise_delta": noise_delta,
        "dark_flat_noise_ratio": noise_ratio,
        "dark_flat_pixels": noise_pixels,
    }
    result.update(learned_metrics.score(image))
    return result


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["view"]), []).append(row)
    result = []
    metric_names = [key for key in rows[0] if key not in {"family", "view", "image"}]
    for (family, view), items in sorted(groups.items()):
        summary = {"family": family, "view": view, "images": len(items)}
        for name in metric_names:
            values = np.asarray([item[name] for item in items], dtype=np.float64)
            summary[f"{name}_mean"] = float(np.nanmean(values))
            summary[f"{name}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        result.append(summary)
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=parse_root, nargs="+", required=True,
                        metavar="LABEL=PATH", help="YOLO export roots to compare.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dark-threshold", type=float, default=0.20)
    parser.add_argument("--saturated-threshold", type=float, default=250 / 255)
    parser.add_argument("--loe-size", type=int, default=48)
    parser.add_argument("--iqa-device", default="cpu",
                        help="Device used by optional pyiqa NIQE (default: cpu).")
    parser.add_argument("--disable-brisque", action="store_true")
    parser.add_argument("--disable-niqe", action="store_true")
    parser.add_argument("--require-brisque", action="store_true")
    parser.add_argument("--require-niqe", action="store_true",
                        help="Fail instead of silently omitting NIQE when pyiqa is unavailable.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume completed image-view pairs from the per-image checkpoint.")
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Save the per-image checkpoint after this many new pairs (default: 25).")
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")

    learned_metrics = LearnedQualityMetrics(
        use_brisque=not args.disable_brisque,
        use_niqe=not args.disable_niqe,
        device=args.iqa_device,
        require_brisque=args.require_brisque,
        require_niqe=args.require_niqe,
    )

    checkpoint_path = args.output_dir / "quality_per_image.checkpoint.csv"
    final_per_image_path = args.output_dir / "quality_per_image.csv"
    rows = read_csv(checkpoint_path) if args.resume else []
    if args.resume and not rows:
        rows = read_csv(final_per_image_path)
    required_learned = set()
    if learned_metrics.brisque is not None:
        required_learned.add("brisque")
    if learned_metrics.niqe is not None:
        required_learned.add("niqe")
    rows = [row for row in rows if required_learned.issubset(row)]
    completed = {
        (row["family"], row["view"], row["image"])
        for row in rows
        if required_learned.issubset(row)
    }
    if args.resume:
        print(f"Resuming from {len(completed)} completed image-view pairs")

    plans = []
    raw_signatures = set()
    total = 0
    for family, root in args.roots:
        root = root.resolve()
        raw_folder = root / "raw" / "images" / args.split
        if not raw_folder.exists():
            raw_folder = root / "yolo_raw" / "images" / args.split
        if not raw_folder.exists():
            raise FileNotFoundError(f"Raw {args.split} images not found below {root}")
        raw_images = sorted(path for path in raw_folder.rglob("*") if path.suffix in IMAGE_EXTS)
        views = [(index, name, folder.parent / args.split)
                 for index, name, folder in enhanced_views(root)]
        raw_key = tuple(str(path.relative_to(raw_folder)) for path in raw_images)
        if raw_key not in raw_signatures:
            total += len(raw_images)
            raw_signatures.add(raw_key)
        total += len(raw_images) * len(views)
        plans.append((family, raw_folder, raw_images, views, raw_key))

    raw_done = set()
    missing = []
    new_since_checkpoint = 0
    progress = tqdm(total=total, initial=min(len(completed), total),
                    desc="Image quality", unit="image-view")
    for family, raw_folder, raw_images, views, raw_key in plans:
        if raw_key not in raw_done:
            for path in raw_images:
                image_name = str(path.relative_to(raw_folder))
                key = ("Raw", "Raw", image_name)
                if key in completed:
                    continue
                image = read_rgb(path)
                rows.append({"family": "Raw", "view": "Raw",
                             "image": image_name,
                             **metrics(image, image, args.dark_threshold,
                                       args.saturated_threshold, args.loe_size,
                                       learned_metrics)})
                completed.add(key)
                new_since_checkpoint += 1
                progress.update()
                if new_since_checkpoint >= args.checkpoint_every:
                    write_csv(checkpoint_path, rows)
                    new_since_checkpoint = 0
            raw_done.add(raw_key)

        for index, view, folder in views:
            for raw_path in raw_images:
                image_name = str(raw_path.relative_to(raw_folder))
                key = (family, view, image_name)
                if key in completed:
                    continue
                candidate_folder = folder / raw_path.parent.name
                enhanced_path = matching_image(candidate_folder, raw_path, index)
                if enhanced_path is None:
                    missing.append(f"{family}/{view}: {image_name}")
                    continue
                raw = read_rgb(raw_path)
                enhanced = read_rgb(enhanced_path)
                if enhanced.shape != raw.shape:
                    enhanced = cv2.resize(enhanced, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
                rows.append({"family": family, "view": view,
                             "image": image_name,
                             **metrics(raw, enhanced, args.dark_threshold,
                                       args.saturated_threshold, args.loe_size,
                                       learned_metrics)})
                completed.add(key)
                new_since_checkpoint += 1
                progress.update()
                if new_since_checkpoint >= args.checkpoint_every:
                    write_csv(checkpoint_path, rows)
                    new_since_checkpoint = 0

    progress.close()
    if rows:
        write_csv(checkpoint_path, rows)

    if not rows:
        raise RuntimeError("No images were evaluated")
    if missing:
        sample = "\n".join(missing[:5])
        raise FileNotFoundError(f"Missing {len(missing)} enhanced images. First entries:\n{sample}")
    summaries = summarize(rows)
    write_csv(final_per_image_path, rows)
    write_csv(args.output_dir / "quality_summary.csv", summaries)
    metadata = {
        "metrics": {
            "loe_pct": "Lower is better; approximate lightness-order reversal percentage.",
            "dark_flat_noise_ratio": "Lower is better; residual-noise ratio versus Raw in dark, low-texture pixels.",
            "color_cast_rgb_mean_gap": "Lower means more balanced channel means; scene colour can affect it.",
            "entropy_bits": "Descriptive information/spread measure; higher is not always perceptually better.",
            "brisque": "Lower is better; computed with image-quality's pretrained BRISQUE model.",
            "niqe": "Lower is better; computed with pyiqa when installed.",
        },
        "availability": {
            "brisque": learned_metrics.brisque is not None,
            "niqe": learned_metrics.niqe is not None,
        },
        "recommended_main_table": [
            "niqe_or_brisque", "loe_pct", "dark_pixels_pct",
            "saturated_pixels_pct", "color_cast_rgb_mean_gap",
            "dark_flat_noise_ratio",
        ],
        "diagnostic_or_appendix": ["mean_luminance", "entropy_bits", "dark_flat_noise_delta"],
    }
    (args.output_dir / "quality_metrics.json").write_text(json.dumps(metadata, indent=2))
    print(f"Evaluated {len(rows)} image-view pairs")
    print(f"Saved {args.output_dir / 'quality_summary.csv'}")


if __name__ == "__main__":
    main()
