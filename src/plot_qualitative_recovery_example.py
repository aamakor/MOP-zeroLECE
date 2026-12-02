#!/usr/bin/env python3
"""Render a qualitative shared-detector object-recovery example.

Boxes are ground-truth coordinates for objects matched by at least one view in
that representation family at the complementarity evaluation thresholds.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_rows(path: Path, image_name: str, subfolder: str):
    with path.open(newline="") as handle:
        return [
            row for row in csv.DictReader(handle)
            if row["image_id"] == image_name and row["sub_folder"] == subfolder
        ]


def recovered(row, family: str) -> bool:
    prefix = "P" if family == "pareto" else "Exposure_"
    view_cols = [key for key in row if key.startswith(prefix)]
    return row["raw"] == "1" or any(row[key] == "1" for key in view_cols)


def draw_boxes(draw, rows, keep, color, linewidth=4):
    for row in rows:
        if not keep(row):
            continue
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=linewidth)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--pareto-records", type=Path, default=None)
    parser.add_argument("--exposure-records", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subfolder", default="Boat")
    parser.add_argument("--image", default="2015_01326.png")
    parser.add_argument("--title-position", choices=("top", "bottom"), default="top")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    image_path = args.image_path or (
        args.project / "experiments/exdark/pareto/yolo/raw/images/test" / args.subfolder / args.image
    )
    result_root = args.project / "experiments/exdark/shared/cross_method_exclusivity" / f"seed_{args.seed}"
    compact_root = args.project / "results/paper/figures/figure4_source"
    pareto_path = args.pareto_records or (
        compact_root / "pareto_per_object_complementarity.csv"
        if (compact_root / "pareto_per_object_complementarity.csv").is_file()
        else result_root / "pareto/per_object_complementarity.csv"
    )
    exposure_path = args.exposure_records or (
        compact_root / "exposure_per_object_complementarity.csv"
        if (compact_root / "exposure_per_object_complementarity.csv").is_file()
        else result_root / "exposure/per_object_complementarity.csv"
    )
    pareto_rows = load_rows(pareto_path, args.image, args.subfolder)
    exposure_rows = load_rows(exposure_path, args.image, args.subfolder)
    if not pareto_rows or len(pareto_rows) != len(exposure_rows):
        raise RuntimeError("Matching Pareto and Exposure object records were not found")

    exposure_by_id = {row["gt_id"]: row for row in exposure_rows}
    pareto_by_id = {row["gt_id"]: row for row in pareto_rows}
    exp_ids = {i for i, row in exposure_by_id.items() if recovered(row, "exposure")}
    par_ids = {i for i, row in pareto_by_id.items() if recovered(row, "pareto")}
    raw_ids = {i for i, row in pareto_by_id.items() if row["raw"] == "1"}

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    title_h, gap, outer = 62, 24, 16
    canvas = Image.new("RGB", (2 * width + gap, 2 * (height + title_h) + gap + outer), "white")
    panels = [image.copy(), image.copy(), image.copy(), image.copy()]
    draw_boxes(ImageDraw.Draw(panels[0]), pareto_rows, lambda r: True, "#F2C94C")
    draw_boxes(ImageDraw.Draw(panels[1]), pareto_rows, lambda r: r["gt_id"] in raw_ids, "#E67E22")
    draw_boxes(ImageDraw.Draw(panels[2]), pareto_rows, lambda r: r["gt_id"] in par_ids, "#20A64A")
    draw_boxes(ImageDraw.Draw(panels[3]), exposure_rows, lambda r: r["gt_id"] in exp_ids, "#2878B5")
    titles = [
        f"(a) Ground truth: {len(pareto_rows)} annotated objects",
        f"(b) Raw: {len(raw_ids)}/{len(pareto_rows)} recovered",
        f"(c) Pareto (ours): {len(par_ids)}/{len(pareto_rows)} recovered",
        f"(d) Exposure: {len(exp_ids)}/{len(exposure_rows)} recovered", #Weighted-sum/
    ]
    canvas_draw = ImageDraw.Draw(canvas)
    title_font = font(38, bold=True)
    body_font = font(20)
    for index, (panel, title) in enumerate(zip(panels, titles)):
        row, col = divmod(index, 2)
        x = col * (width + gap)
        y = row * (height + title_h + gap)
        image_y = y + title_h if args.title_position == "top" else y
        title_y = y + 17 if args.title_position == "top" else y + height + 17
        canvas.paste(panel, (x, image_y))
        box = canvas_draw.textbbox((0, 0), title, font=title_font)
        canvas_draw.text((x + (width - (box[2] - box[0])) / 2, title_y), title, fill="black", font=title_font)

    output = args.output or args.project / "experiments/paper_figures" / (
        f"qualitative_pareto_vs_exposure_boat_seed{args.seed}_titles_{args.title_position}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, dpi=(300, 300))
    print(output)
    print(f"Exposure recovered: {len(exp_ids)}/{len(exposure_rows)}")
    print(f"Pareto recovered: {len(par_ids)}/{len(pareto_rows)}")
    print(f"Raw recovered: {len(raw_ids)}/{len(pareto_rows)}")


if __name__ == "__main__":
    main()
