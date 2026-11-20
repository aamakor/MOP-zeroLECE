"""Shared Ultralytics detector construction and output-path helpers."""

from pathlib import Path


ARCHITECTURES = ("yolo11n", "rtdetr_l", "rtdetr_x")
DEFAULT_MODELS = {
    "yolo11n": "yolo11n.pt",
    "rtdetr_l": "rtdetr-l.pt",
    "rtdetr_x": "rtdetr-x.pt",
}


def model_source(architecture, requested=None, project_root=None):
    if requested is not None:
        return str(requested)
    name = DEFAULT_MODELS[architecture]
    if architecture == "yolo11n" and project_root is not None:
        local = Path(project_root) / name
        if local.is_file():
            return str(local)
    return name


def load_detector(architecture, checkpoint):
    if architecture == "yolo11n":
        from ultralytics import YOLO
        return YOLO(str(checkpoint))
    if architecture in ("rtdetr_l", "rtdetr_x"):
        from ultralytics import RTDETR
        return RTDETR(str(checkpoint))
    raise ValueError(f"Unsupported detector architecture: {architecture}")


def architecture_root(results_root, architecture):
    results_root = Path(results_root)
    return results_root if architecture == "yolo11n" else results_root / architecture


def training_root(results_root, architecture):
    root = architecture_root(results_root, architecture)
    return root / ("yolo/training" if architecture == "yolo11n" else "training")


def run_name(architecture):
    """Preserve the established YOLO folder while naming RT-DETR explicitly."""
    return "yolo11" if architecture == "yolo11n" else architecture
