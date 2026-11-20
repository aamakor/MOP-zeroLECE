"""Small helpers shared by datasets with different class lists."""
from pathlib import Path


EXDARK_CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]


def load_classes(dataset_root):
    path = Path(dataset_root) / "classes.txt"
    if path.is_file():
        names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if names:
            return names
    if Path(dataset_root).name == "exdark":
        return EXDARK_CLASSES.copy()
    raise FileNotFoundError(f"Missing or empty class list: {path}")
