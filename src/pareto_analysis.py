"""
pareto_complementarity_eval.py   # No MR^-2

Purpose
-------
Answer the diagnostic research question:

    "Do the Pareto-enhanced representations themselves contain
     complementary detection information?"

Key experimental rule
---------------------
Use ONE fixed YOLO checkpoint M (trained on the raw/original training set)
and apply that SAME checkpoint to every Pareto-enhanced version of each
test image:

    M(E0(I)), M(E1(I)), ..., M(E4(I))

This script does NOT use Weighted Boxes Fusion.

It reports:
1. Individual mAP50 and mAP50-95 for each Pareto view.
2. Recall@IoU=0.50 for each view at a chosen detection confidence.
3. "Oracle union recall": a GT object counts as recovered if ANY Pareto
   view detects it correctly. This is a diagnostic upper bound, NOT a
   deployable fusion method.
4. Unique recoveries: GT objects detected by exactly one Pareto view.
5. Pairwise Jaccard overlap of correctly detected GT objects.
6. Per-image complementarity statistics saved to CSV.

Assumptions
-----------
- The enhancement process preserves image geometry.
- All Pareto variants of the same source image share the same annotations.
- Ground-truth text format matches the original script:
      class_name left top width height
  in absolute pixel coordinates.
"""

from pathlib import Path
import re
from itertools import combinations
import argparse
import json
import csv
import numpy as np

import cv2
import torch
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from detector_backend import ARCHITECTURES, load_detector


# ============================================================
# 0. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
PARETO_ROOT = PROJECT_ROOT / "experiments" / "exdark" / "pareto"
DATASET_ROOT = PROJECT_ROOT / "datasets" / "exdark"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--without-raw", action="store_true",
                    help="Evaluate only enhanced Pareto views.")
parser.add_argument("--raw-only", action="store_true",
                    help="Evaluate only the untouched raw test view.")
parser.add_argument("--output-dir", type=Path, default=None,
                    help="Directory for this analysis mode's CSV files.")
parser.add_argument("--confidence", type=float, default=0.25,
                    help="Detection confidence for recovery matching; IoU stays at 0.50.")
parser.add_argument("--data-root", type=Path, default=None,
                    help="YOLO root containing raw and enhanced datasets.")
parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT,
                    help="Dataset root containing Groundtruth and classes.txt.")
parser.add_argument("--model-path", type=Path, default=None,
                    help="Fixed YOLO checkpoint used for every view.")
parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo11n")
ARGS = parser.parse_args()
if not 0.0 <= ARGS.confidence <= 1.0:
    parser.error("--confidence must be between 0 and 1.")


DATA_ROOT = ARGS.data_root or PROJECT_ROOT
MODEL_PATH = ARGS.model_path or (
    PARETO_ROOT / "yolo/training/yolo11_raw/weights/best.pt")


def enhanced_indices(root):
    indices = []
    for path in root.glob("yolo_enhanced_*"):
        match = re.fullmatch(r"yolo_enhanced_(\d+)", path.name)
        if match and path.is_dir():
            indices.append(int(match.group(1)))
    return sorted(set(indices))


ENHANCED_ROOT = DATA_ROOT / "enhanced"
ENHANCED_INDICES = enhanced_indices(ENHANCED_ROOT)
if not ENHANCED_INDICES:
    raise FileNotFoundError("No enhanced/yolo_enhanced_<index> folders found.")

# IMPORTANT:
# Point this to the ONE YOLO model trained on the RAW/ORIGINAL ExDark
# training split. The same checkpoint is used for every Pareto test view.
RAW_MODEL_PATH = MODEL_PATH

# Shared ground truth.
GT_LABELS_DIR = ARGS.dataset_root / "Groundtruth"

# Must match your enhancement filenames.
ENHANCEMENT_SUFFIXES = ["_init"] + ["_corr"] * (len(ENHANCED_INDICES) - 1)
manifest = DATA_ROOT / "export_manifest.json"
if manifest.exists():
    manifest_rows = json.loads(manifest.read_text())
    names_by_index = {}
    for row in manifest_rows:
        index = int(row["dataset"].rstrip("/").split("_")[-1])
        name = row.get("view_name")
        if not name:
            checkpoint_parent = Path(row.get("checkpoint", "")).parent.name
            name = checkpoint_parent if checkpoint_parent.startswith("Exposure_") else row.get("solution", f"P{index}")
        names_by_index[index] = name
else:
    names_by_index = {}
ENHANCED_VIEW_NAMES = [names_by_index.get(i, "init" if i == 0 else f"corr{i}")
                       for i in ENHANCED_INDICES]

ENHANCED_TEST_VIEWS = [
    (ENHANCED_VIEW_NAMES[i],
    DATA_ROOT / f"enhanced/yolo_enhanced_{i}/images/test", i)
    for i in ENHANCED_INDICES
]
if ARGS.raw_only and ARGS.without_raw:
    parser.error("--raw-only and --without-raw cannot be used together.")
if ARGS.raw_only:
    PARETO_TEST_VIEWS = [("raw", DATA_ROOT / "raw/images/test", None)]
elif ARGS.without_raw:
    PARETO_TEST_VIEWS = ENHANCED_TEST_VIEWS
else:
    PARETO_TEST_VIEWS = [("raw", DATA_ROOT / "raw/images/test", None),
                         *ENHANCED_TEST_VIEWS]



VIEW_NAMES = [view_name for view_name, _, _ in PARETO_TEST_VIEWS]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# Keep this low for AP calculation so the precision-recall curve is not
# prematurely truncated.
PRED_CONF = 0.001
PRED_IMGSZ = 640

# This threshold is ONLY for the complementarity/oracle-recall analysis.
# It does not affect the mAP calculation above.
COMPLEMENTARITY_CONF = ARGS.confidence
COMPLEMENTARITY_IOU = 0.50

# For the intended experiment, every underlying test image should exist
# in every Pareto view.
REQUIRE_ALL_VIEWS = True

OUTPUT_DIR = ARGS.output_dir or PARETO_ROOT / "complementarity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. FILENAME / PATH HELPERS
# ============================================================

def strip_enhancement_suffix(stem):
    """Convert an enhanced image stem back to the original ExDark stem."""
    for suffix in ENHANCEMENT_SUFFIXES:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def raw_filename_from_enhanced_path(image_path):
    """
    Convert e.g.:
        2015_XXXXX_init.jpg -> 2015_XXXXX.jpg
        2015_XXXXX_corr1.jpg -> 2015_XXXXX.jpg
    """
    image_path = Path(image_path)
    raw_stem = strip_enhancement_suffix(image_path.stem)
    return f"{raw_stem}{image_path.suffix}"


def enhanced_filename_candidates(raw_img_filename, view_index):
    """
    Return possible filenames for Pareto view `view_index`, trying the
    source extension first and then all supported image extensions.
    """
    raw_path = Path(raw_img_filename)
    extensions = [raw_path.suffix] + sorted(IMAGE_EXTS - {raw_path.suffix})

    return [
        f"{raw_path.stem}{ENHANCEMENT_SUFFIXES[view_index]}{ext}"
        for ext in extensions
    ]
def filename_candidates_for_view(raw_img_filename, view_index):
    raw_path = Path(raw_img_filename)

    if view_index is None:
        return [raw_path.name]

    extensions = [raw_path.suffix] + sorted(IMAGE_EXTS - {raw_path.suffix})

    return [
        f"{raw_path.stem}{ENHANCEMENT_SUFFIXES[view_index]}{ext}"
        for ext in extensions
    ]


#def find_enhanced_image(image_root, sub_folder, raw_img_filename, view_index):
    """
    Find the exact enhanced image corresponding to one source test image.
    Supports either:
        root/sub_folder/filename
    or:
        root/filename
    """
"""for img_filename in enhanced_filename_candidates(raw_img_filename, view_index):
    candidates = [
        image_root / sub_folder / img_filename,
        image_root / img_filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate"""
#    return None

def find_image_for_view(image_root, sub_folder, raw_img_filename, view_index):
    for img_filename in filename_candidates_for_view(raw_img_filename, view_index):
        candidates = [
            image_root / sub_folder / img_filename,
            image_root / img_filename,
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

    return None


def get_gt_image_properties(image, box):
    """Measure raw luminance, contrast, detail, and relative object size."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return (float(gray.mean()) / 255.0, float(gray.std()) / 255.0,
            float(np.sqrt(gx ** 2 + gy ** 2).mean()) / 255.0,
            ((x2 - x1) * (y2 - y1)) / float(w * h))
def get_gt_image_properties(image, box, eps=1e-6):
    """
    Measure object properties from the RAW GT crop.

    Returns:
        luminance
        contrast_abs
        contrast_rel
        gradient_abs
        gradient_rel
        area_ratio
    """
    h, w = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return (np.nan,) * 6

    # Normalize grayscale first to [0, 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # -------------------------------------------------
    # 1. Mean luminance
    # -------------------------------------------------
    luminance = float(gray.mean())

    # -------------------------------------------------
    # 2. Absolute contrast
    # -------------------------------------------------
    contrast_abs = float(gray.std())

    # Illumination-normalized contrast
    contrast_rel = contrast_abs / (luminance + eps)

    # -------------------------------------------------
    # 3. Gradient strength
    # -------------------------------------------------
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    grad_mag = np.sqrt(gx**2 + gy**2)

    gradient_abs = float(grad_mag.mean())

    # Illumination-normalized gradient strength
    gradient_rel = gradient_abs / (luminance + eps)

    # -------------------------------------------------
    # 4. Relative object size
    # -------------------------------------------------
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(w * h)

    return (
        luminance,
        contrast_abs,
        contrast_rel,
        gradient_abs,
        gradient_rel,
        area_ratio,
    )

def find_ground_truth_file(sub_folder, raw_img_filename):
    """
    Return the ExDark GT file for one source image.

    Preserves the naming convention used in your original WBF script:
        <raw_stem><image_extension>.txt
    e.g.
        2015_xxxxx.jpg.txt
    """
    raw_path = Path(raw_img_filename)
    extensions = [raw_path.suffix] + sorted(IMAGE_EXTS - {raw_path.suffix})

    for ext in extensions:
        candidate = (
            GT_LABELS_DIR
            / sub_folder
            / f"{raw_path.stem}{ext}.txt"
        )
        if candidate.exists():
            return candidate

    # Also try without the image extension before ".txt" in case your
    # annotation export uses 2015_xxxxx.txt instead of 2015_xxxxx.jpg.txt.
    fallback = GT_LABELS_DIR / sub_folder / f"{raw_path.stem}.txt"
    if fallback.exists():
        return fallback

    return None


# ============================================================
# 2. BOX / MATCHING HELPERS
# ============================================================

def iou_one_to_many(box, boxes):
    """
    IoU between one xyxy box [4] and N xyxy boxes [N,4].
    All coordinates are absolute pixels.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.float32)

    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area_box = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_boxes = (
        (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    )

    union = area_box + area_boxes - inter
    return torch.where(union > 0, inter / union, torch.zeros_like(union))



def greedy_match_gt(
    pred_boxes,
    pred_scores,
    pred_labels,
    gt_boxes,
    gt_labels,
    score_thr=None,
    iou_thr=0.50,
):
    """
        Class-aware, one-to-one greedy matching.
    
        Returns the SET of GT indices correctly detected by this view.
    
        Predictions are processed from highest to lowest confidence.
        A prediction may match at most one GT object, and each GT may be
        matched at most once.
        """
    
    if pred_boxes.numel() == 0:
        return set(), [], []

    if score_thr is not None:
        keep = pred_scores >= score_thr
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]
        pred_labels = pred_labels[keep]

    if pred_boxes.numel() == 0:
        return set(), [], []

    order = torch.argsort(pred_scores, descending=True)
    matched_gt = set()

    scores = []
    tp_flags = []

    for pred_idx in order.tolist():
        scores.append(float(pred_scores[pred_idx]))

        same_class_candidates = [
            gt_idx
            for gt_idx in range(len(gt_boxes))
            if gt_idx not in matched_gt
            and int(gt_labels[gt_idx]) == int(pred_labels[pred_idx])
        ]

        if not same_class_candidates:
            tp_flags.append(0)
            continue

        candidate_tensor = torch.tensor(same_class_candidates, dtype=torch.long)
        candidate_boxes = gt_boxes[candidate_tensor]
        ious = iou_one_to_many(pred_boxes[pred_idx], candidate_boxes)

        best_local = int(torch.argmax(ious))
        best_iou = float(ious[best_local])

        if best_iou >= iou_thr:
            matched_gt.add(same_class_candidates[best_local])
            tp_flags.append(1)
        else:
            tp_flags.append(0)

    return matched_gt, scores, tp_flags

def empty_prediction():
    return {
        "boxes": torch.empty((0, 4), dtype=torch.float32),
        "scores": torch.empty((0,), dtype=torch.float32),
        "labels": torch.empty((0,), dtype=torch.int64),
    }





# ============================================================
# 3. LOAD THE SINGLE FIXED RAW-TRAINED MODEL
# ============================================================

if not RAW_MODEL_PATH.exists():
    raise FileNotFoundError(
        "\nRaw-trained YOLO checkpoint not found:\n"
        f"    {RAW_MODEL_PATH}\n\n"
        "Edit RAW_MODEL_PATH at the top of this script so it points to "
        "the best.pt trained on the original/raw training split."
    )

model = load_detector(ARGS.architecture, RAW_MODEL_PATH)

# Build class-name -> class-id mapping directly from the fixed model.
if isinstance(model.names, dict):
    model_names = {int(k): str(v) for k, v in model.names.items()}
else:
    model_names = {i: str(v) for i, v in enumerate(model.names)}

class_mapping = {name.strip().lower(): idx for idx, name in model_names.items()}

print("Using ONE fixed detector for every Pareto representation:")
print(f"  Model: {RAW_MODEL_PATH}")
print(f"  Classes: {model_names}")
print(f"  Pareto views: {VIEW_NAMES}")
print()


# ============================================================
# 4. METRIC OBJECTS / ACCUMULATORS
# ============================================================

# Separate mAP calculator for each representation.
metrics = {
    view_name: MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
    )
    for view_name in VIEW_NAMES
}

# Complementarity counts are defined over GT objects.
total_gt_objects = 0
view_hits = {view_name: 0 for view_name in VIEW_NAMES}
unique_hits = {view_name: 0 for view_name in VIEW_NAMES}
oracle_union_hits = 0
all_views_agree_hits = 0


pair_stats = {
    (a, b): {"both": 0, "either": 0, "only_a": 0, "only_b": 0}
    for a, b in combinations(VIEW_NAMES, 2)
}

num_seen = 0
num_updated = 0
num_missing_gt_file = 0
num_unreadable_images = 0
num_partial_views = 0
num_all_views = 0

per_image_rows = []
per_object_rows = []


# ============================================================
# 5. ENUMERATE THE TEST SET FROM VIEW 0
# ============================================================
base_test_dir = PARETO_TEST_VIEWS[0][1]
"""test_image_paths = sorted([
    p
    for p in PARETO_TEST_DIRS[0].rglob("*")
    if p.is_file() and p.suffix in IMAGE_EXTS
])"""
test_image_paths = sorted([
    p
    for p in base_test_dir.rglob("*")
    if p.is_file() and p.suffix in IMAGE_EXTS
])

print(
    f"Evaluating complementarity over {len(test_image_paths)} "
    f"test images..."
)


# ============================================================
# 6. MAIN EVALUATION LOOP
# ============================================================

for sample_img_path in tqdm(test_image_paths, desc="Processing test images"):
    raw_img_filename = raw_filename_from_enhanced_path(sample_img_path)
    sub_folder = sample_img_path.parent.name
    num_seen += 1

    gt_path = find_ground_truth_file(sub_folder, raw_img_filename)
    if gt_path is None:
        num_missing_gt_file += 1
        continue

    # Find every Pareto version first.
    variant_paths = {}
    missing_views = []

    """for i, view_name in enumerate(VIEW_NAMES):
        p = find_enhanced_image(
            PARETO_TEST_DIRS[i],
            sub_folder,
            raw_img_filename,
            i,
        )
        if p is None:
            missing_views.append(view_name)
        else:
            variant_paths[view_name] = p"""
    for view_name, image_root, view_index in PARETO_TEST_VIEWS:
        p = find_image_for_view(
            image_root,
            sub_folder,
            raw_img_filename,
            view_index,
        )

        if p is None:
            missing_views.append(view_name)
        else:
            variant_paths[view_name] = p

    if missing_views:
        num_partial_views += 1
        if REQUIRE_ALL_VIEWS:
            continue
    else:
        num_all_views += 1

    # We use the first available variant to obtain geometry for parsing GT.
    reference_view = next(iter(variant_paths))
    ref_img = cv2.imread(str(variant_paths[reference_view]))

    if ref_img is None:
        num_unreadable_images += 1
        continue

    img_h, img_w = ref_img.shape[:2]

    # -------------------------------
    # Parse ground truth
    # -------------------------------
    gt_boxes_list = []
    gt_labels_list = []

    with open(gt_path, "r") as f:
        for line in f.readlines():
            line = line.strip()

            if not line or line.startswith("%"):
                continue

            parts = line.split()
            if len(parts) < 5:
                continue

            class_name = parts[0].strip().lower()

            if class_name not in class_mapping:
                raise ValueError(
                    f"GT class '{parts[0]}' is not present in model.names.\n"
                    f"Model classes: {model_names}\n"
                    f"File: {gt_path}"
                )

            cls_id = class_mapping[class_name]
            left, top, w, h = map(float, parts[1:5])

            xmin = max(0.0, left)
            ymin = max(0.0, top)
            xmax = min(float(img_w), left + w)
            ymax = min(float(img_h), top + h)

            if xmax <= xmin or ymax <= ymin:
                continue

            gt_boxes_list.append([xmin, ymin, xmax, ymax])
            gt_labels_list.append(cls_id)

    gt_boxes = torch.tensor(gt_boxes_list, dtype=torch.float32).reshape(-1, 4)
    gt_labels = torch.tensor(gt_labels_list, dtype=torch.int64)

    targets = [{
        "boxes": gt_boxes,
        "labels": gt_labels,
    }]

    # For this image, record which GT objects each view detects.
    matched_by_view = {}

    # -------------------------------
    # SAME MODEL on EVERY representation
    # -------------------------------
    geometry_ok = True

    for view_name in VIEW_NAMES:
        if view_name not in variant_paths:
            continue

        variant_path = variant_paths[view_name]
        variant_img = cv2.imread(str(variant_path))

        if variant_img is None:
            geometry_ok = False
            break

        vh, vw = variant_img.shape[:2]

        # Enhancement should not change spatial geometry.
        if (vh, vw) != (img_h, img_w):
            raise ValueError(
                f"Geometry mismatch for {raw_img_filename}:\n"
                f"  Reference: {(img_h, img_w)}\n"
                f"  {view_name}: {(vh, vw)}\n"
                "Complementarity comparisons require aligned views."
            )

        result = model.predict(
            str(variant_path),
            conf=PRED_CONF,
            imgsz=PRED_IMGSZ,
            verbose=False,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            pred = empty_prediction()
        else:
            pred = {
                # No normalization is needed because WBF is not used.
                "boxes": result.boxes.xyxy.detach().cpu().float(),
                "scores": result.boxes.conf.detach().cpu().float(),
                "labels": result.boxes.cls.detach().cpu().to(torch.int64),
            }

        # Individual performance of THIS representation under the SAME model.
        metrics[view_name].update([pred], targets)

        # Which GT objects does this representation recover?
        matched, _, _  = greedy_match_gt(
            pred_boxes=pred["boxes"],
            pred_scores=pred["scores"],
            pred_labels=pred["labels"],
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            score_thr=COMPLEMENTARITY_CONF,
            iou_thr=COMPLEMENTARITY_IOU,
        )

        matched_by_view[view_name] = matched


    if not geometry_ok:
        num_unreadable_images += 1
        continue

    # If partial views are allowed, only use views actually evaluated.
    active_views = [v for v in VIEW_NAMES if v in matched_by_view]

    if not active_views:
        continue

    # -------------------------------
    # Complementarity calculations
    # -------------------------------
    n_gt = len(gt_boxes)
    total_gt_objects += n_gt

    for view_name in active_views:
        view_hits[view_name] += len(matched_by_view[view_name])

    union_set = set().union(*(matched_by_view[v] for v in active_views))
    oracle_union_hits += len(union_set)

    if active_views:
        intersection_set = set(range(n_gt))
        for view_name in active_views:
            intersection_set &= matched_by_view[view_name]
        all_views_agree_hits += len(intersection_set)

    # A GT object is "unique" if exactly one Pareto representation gets it.
    unique_this_image = {view_name: 0 for view_name in VIEW_NAMES}

    for gt_idx in range(n_gt):
        detecting_views = [
            v for v in active_views
            if gt_idx in matched_by_view[v]
        ]

        if len(detecting_views) == 1:
            only_view = detecting_views[0]
            unique_hits[only_view] += 1
            unique_this_image[only_view] += 1

        (luminance,contrast_abs,contrast_rel,gradient_abs,
         gradient_rel,area_ratio,) = get_gt_image_properties(ref_img, gt_boxes[gt_idx].tolist())
        object_row = {
            "image_id": raw_img_filename,
            "sub_folder": sub_folder,
            "gt_id": gt_idx,
            "class": model_names[int(gt_labels[gt_idx])],

            "x1": float(gt_boxes[gt_idx][0]),
            "y1": float(gt_boxes[gt_idx][1]),
            "x2": float(gt_boxes[gt_idx][2]),
            "y2": float(gt_boxes[gt_idx][3]),

            # Raw GT-object properties
            "luminance": luminance,
            "contrast_abs": contrast_abs,
            "contrast_rel": contrast_rel,
            "gradient_abs": gradient_abs,
            "gradient_rel": gradient_rel,
            "area_ratio": area_ratio,

            # Detection complementarity
            "num_views": len(detecting_views),
            "exclusive_view": detecting_views[0] if len(detecting_views) == 1 else "",
        }
        for view_name in VIEW_NAMES:
            object_row[view_name] = int(
                gt_idx in matched_by_view.get(view_name, set()))
        per_object_rows.append(object_row)

    # Pairwise overlap of correctly detected GT objects.
    for a, b in combinations(active_views, 2):
        set_a = matched_by_view[a]
        set_b = matched_by_view[b]

        pair_stats[(a, b)]["both"] += len(set_a & set_b)
        pair_stats[(a, b)]["either"] += len(set_a | set_b)
        pair_stats[(a, b)]["only_a"] += len(set_a - set_b)
        pair_stats[(a, b)]["only_b"] += len(set_b - set_a)

    row = {
        "image": raw_img_filename,
        "sub_folder": sub_folder,
        "num_gt": n_gt,
        "oracle_union_hits": len(union_set),
        "all_views_agree_hits": len(intersection_set) if active_views else 0,
    }

    for view_name in VIEW_NAMES:
        row[f"{view_name}_hits"] = (
            len(matched_by_view[view_name])
            if view_name in matched_by_view
            else ""
        )
        row[f"{view_name}_unique_hits"] = unique_this_image[view_name]

    per_image_rows.append(row)
    num_updated += 1


# ============================================================
# 7. FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("PARETO REPRESENTATION COMPLEMENTARITY REPORT")
print("=" * 72)
print(f"Fixed model: {RAW_MODEL_PATH}")
print(f"Prediction conf used for mAP: {PRED_CONF}")
print(
    "Complementarity matching threshold: "
    f"score >= {COMPLEMENTARITY_CONF}, "
    f"IoU >= {COMPLEMENTARITY_IOU}"
)
print()

individual_rows = []

print("INDIVIDUAL PERFORMANCE -- SAME MODEL, DIFFERENT REPRESENTATIONS")
print("-" * 72)


for view_name in VIEW_NAMES:
    result = metrics[view_name].compute()

    map50 = float(result["map_50"])
    map5095 = float(result["map"])

    recall50 = (
        view_hits[view_name] / total_gt_objects
        if total_gt_objects > 0
        else 0.0
    )

    individual_rows.append({
        "view": view_name,
        "mAP50": map50,
        "mAP50_95": map5095,
        f"recall@{COMPLEMENTARITY_IOU:.2f}_conf{COMPLEMENTARITY_CONF:.2f}": recall50,
        "correct_gt_objects": view_hits[view_name],
        "unique_gt_objects": unique_hits[view_name],
    })

    print(
        f"{view_name:>8s} | "
        f"mAP50={map50:.4f} | "
        f"mAP50-95={map5095:.4f} | "
        f"Recall={recall50:.4f} | "
        f"Unique GT recoveries={unique_hits[view_name]}"
    )

oracle_recall = (
    oracle_union_hits / total_gt_objects
    if total_gt_objects > 0
    else 0.0
)

agreement_recall = (
    all_views_agree_hits / total_gt_objects
    if total_gt_objects > 0
    else 0.0
)

best_single_recall = max(
    (
        view_hits[v] / total_gt_objects
        if total_gt_objects > 0
        else 0.0
    )
    for v in VIEW_NAMES
)

print("\nCOMPLEMENTARITY")
print("-" * 72)
print(f"Total GT objects:                 {total_gt_objects}")
print(f"Best single-view recall:          {best_single_recall:.4f}")
print(f"Oracle union recall:              {oracle_recall:.4f}")
print(f"Oracle gain over best single:     {oracle_recall - best_single_recall:+.4f}")
print(f"Detected by ALL Pareto views:     {agreement_recall:.4f}")

print("\nInterpretation:")
print(
    "  A large positive oracle gain means different Pareto representations "
    "recover different GT objects, i.e. there is complementary detection "
    "information available in the representations."
)
print(
    "  A small oracle gain means the views mostly succeed and fail on the "
    "same GT objects, so representation complementarity is limited."
)
print(
    "  Oracle recall uses ground truth to choose 'any successful view'; "
    "it is an analysis upper bound, not a deployable fusion method."
)

print("\nPAIRWISE GT-DETECTION OVERLAP")
print("-" * 72)

pair_rows = []

for a, b in combinations(VIEW_NAMES, 2):
    s = pair_stats[(a, b)]
    jaccard = s["both"] / s["either"] if s["either"] > 0 else 1.0

    pair_rows.append({
        "view_a": a,
        "view_b": b,
        "both_detect": s["both"],
        "either_detect": s["either"],
        "only_a": s["only_a"],
        "only_b": s["only_b"],
        "jaccard": jaccard,
    })

    print(
        f"{a:>8s} vs {b:<8s} | "
        f"Jaccard={jaccard:.4f} | "
        f"both={s['both']} | "
        f"only-{a}={s['only_a']} | "
        f"only-{b}={s['only_b']}"
    )

print("\nDATASET CHECKS")
print("-" * 72)
print(f"Test images scanned:              {num_seen}")
print(f"Images evaluated:                 {num_updated}")
print(f"All Pareto views found:           {num_all_views}")
print(f"Partial/missing Pareto views:     {num_partial_views}")
print(f"Missing GT annotation files:      {num_missing_gt_file}")
print(f"Unreadable images:                {num_unreadable_images}")


# ============================================================
# 8. SAVE CSV OUTPUTS
# ============================================================

individual_csv = OUTPUT_DIR / "individual_view_metrics.csv"
with open(individual_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(individual_rows[0].keys()) if individual_rows else [],
    )
    if individual_rows:
        writer.writeheader()
        writer.writerows(individual_rows)

pairwise_csv = OUTPUT_DIR / "pairwise_detection_overlap.csv"
with open(pairwise_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(pair_rows[0].keys()) if pair_rows else [],
    )
    if pair_rows:
        writer.writeheader()
        writer.writerows(pair_rows)

per_image_csv = OUTPUT_DIR / "per_image_complementarity.csv"
if per_image_rows:
    with open(per_image_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(per_image_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_image_rows)

per_object_csv = OUTPUT_DIR / "per_object_complementarity.csv"
if per_object_rows:
    with open(per_object_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_object_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_object_rows)

print("\nSaved:")
print(f"  {individual_csv}")
print(f"  {pairwise_csv}")
if per_image_rows:
    print(f"  {per_image_csv}")
if per_object_rows:
    print(f"  {per_object_csv}")
print("=" * 72)
