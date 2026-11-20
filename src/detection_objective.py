"""Differentiable frozen-YOLO objective and annotation-aware enhancement data."""

from pathlib import Path

import torch
from PIL import Image

from creatYoloData import find_annotation
from dataset_config import load_classes
from func import lowloader


class DetectionLowlightDataset(lowloader):
    """Return the existing 256x256 enhancement input with normalized GT boxes."""

    def __init__(self, image_root, dataset_root, size=256):
        super().__init__(image_root, size=size)
        self.dataset_root = Path(dataset_root)
        self.annotation_root = self.dataset_root / "Groundtruth"
        self.class_to_id = {name: index for index, name in enumerate(
            load_classes(self.dataset_root))}

    def _original_image(self, path):
        """Resolve a cached PNG back to its full-resolution source image."""
        split = path.parent.parent.name
        source_dir = self.dataset_root / "images" / split / path.parent.name
        exact = source_dir / path.name
        if exact.is_file():
            return exact

        matches = [candidate for candidate in source_dir.glob(f"{path.stem}.*")
                   if candidate.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one original image for {path}, found {len(matches)}: {matches}")
        return matches[0]

    def __getitem__(self, index):
        image = super().__getitem__(index)
        path = Path(self.data_list[index])
        annotation = find_annotation(self.annotation_root, path.parent.name, path)
        if annotation is None:
            raise FileNotFoundError(f"Missing annotation for enhancement image: {path}")

        # Groundtruth coordinates describe the original image. Normalized xywh
        # remains correct after the enhancement loader resizes to 256x256.
        with Image.open(self._original_image(path)) as source:
            width, height = source.size
        classes, boxes = [], []
        for line in annotation.read_text(errors="ignore").splitlines():
            parts = line.split()
            if not parts or parts[0].startswith("%") or len(parts) < 5:
                continue
            if parts[0] not in self.class_to_id:
                continue
            x, y, w, h = map(float, parts[1:5])
            if w <= 0 or h <= 0:
                continue
            classes.append(self.class_to_id[parts[0]])
            boxes.append(((x + w / 2) / width, (y + h / 2) / height,
                          w / width, h / height))
        return image, torch.tensor(classes, dtype=torch.float32).reshape(-1, 1), \
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def detection_collate(samples):
    images, classes, boxes, batch_indices = [], [], [], []
    for index, (image, sample_classes, sample_boxes) in enumerate(samples):
        images.append(image)
        classes.append(sample_classes)
        boxes.append(sample_boxes)
        batch_indices.append(torch.full((len(sample_classes),), index, dtype=torch.long))
    return {
        "images": torch.stack(images),
        "cls": torch.cat(classes) if classes else torch.empty((0, 1)),
        "bboxes": torch.cat(boxes) if boxes else torch.empty((0, 4)),
        "batch_idx": torch.cat(batch_indices) if batch_indices else torch.empty((0,), dtype=torch.long),
    }


def move_targets(targets, device):
    return {key: value.to(device) for key, value in targets.items()}


class FrozenYoloObjective:
    """Keep detector weights/statistics fixed while retaining input gradients."""

    def __init__(self, checkpoint, device, expected_classes=None):
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Raw-only detector checkpoint not found: {checkpoint}")
        self.model = YOLO(str(checkpoint)).model.to(device)
        if expected_classes is not None and int(self.model.nc) != int(expected_classes):
            raise ValueError(
                f"Detector has {self.model.nc} classes, but the dataset has "
                f"{expected_classes}. Use its dataset-specific Raw-only checkpoint.")
        # Direct loss evaluation needs the complete training hyperparameters;
        # weights loaded outside Trainer may contain only checkpoint overrides.
        self.model.args = get_cfg(DEFAULT_CFG_DICT, overrides=self.model.args)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()

    def __call__(self, enhanced, targets):
        if targets is None:
            raise ValueError("Detection-aware loss requires bounding boxes and class labels.")
        batch = {
            "img": enhanced,
            "cls": targets["cls"],
            "bboxes": targets["bboxes"],
            "batch_idx": targets["batch_idx"],
        }
        loss, _ = self.model.loss(batch)
        return loss.sum() / max(enhanced.shape[0], 1)
