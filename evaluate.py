#
# Evaluation script that runs the SPT on all images in
#
#    https://github.com/cdalitz/symmetry-visapp13
#
# and compares the results with the ground truth data in that data set.
#

import math
import sys
import time
from pathlib import Path

import pandas as pd
import os.path
from symmetry.groundtruth import load_ground_truth
from symmetry.metrics import ellipse_to_bbox, iou_xyxy, predicted_bbox
from symmetry.reporting import build_tables, print_tables

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# replace with directory where teh following dataset has been cloned:
# https://github.com/cdalitz/symmetry-visapp13
PROJECT_ROOT = Path("symmetry-visapp13")

# replace with appropriate path where output is written
OUTPUT_DIR = "evaluateresult"

# Ground truth folder structure (data/600x400, data/groundtruth, categories.csv), see data/README.md
# Each config is a tuple (display_name, square_only, alpha) -> parameters for
# find_symmetry_point: square_only enforces square regions (rx == ry), alpha is the
# normalization exponent score/(rx*ry)^alpha.
CONFIGS = [
    ("square a=0.5", True, 0.5),
]

def _sanitize_config_name(col_name: str) -> str:
    return col_name.replace(" ", "_").replace("=", "").replace("α", "a")

def evaluate_all(
        gt_dir= os.path.join(PROJECT_ROOT, "data/groundtruth"),
        image_dir=os.path.join(PROJECT_ROOT, "data/600x400"),
        output_dir= OUTPUT_DIR,
        offset_step = 4,
        threshold: int = 10,
        save_heatmaps: bool = True,
        save_csv: bool = True,
        max_images: int | None = None,
):
    """Evaluates all annotated images and prints a hit-rate table."""
    from symmetry.extraction import PATCH_SIZE
    from symmetry.detection import find_symmetry_point, render_heatmap
    from symmetry.preprocessing import image_preprocess_with_offset

    gt_root = Path(gt_dir)
    img_root = Path(image_dir)
    rows: list = []
    compute_seconds_by_config = {col_name: 0.0 for col_name, _, _ in CONFIGS}
    images_processed = 0

    for category_dir in sorted(gt_root.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        if max_images is not None and images_processed >= max_images:
            break

        for sym_file in sorted(category_dir.glob("*.symmetries")):
            if max_images is not None and images_processed >= max_images:
                break
            image_name = sym_file.stem
            image_path = img_root / category / f"{image_name}.png"
            if not image_path.exists():
                print(f"  [skip] {image_path} not found")
                continue

            centers, img_type, angle_type = load_ground_truth(category_dir, image_name)
            if not centers:
                continue

            gt_xy = [(c[0][0], c[0][1]) for c in centers]  # nur die Zentren, ohne Achsen/Winkel

            # Offset of the preprocessing crop (identical to what point_symmetry uses internally)
            _, cut_x, cut_y = image_preprocess_with_offset(image_path)

            print(f"  {category}/{image_name} [{angle_type}]", end="", flush=True)

            for i, (col_name, square_only, alpha) in enumerate(CONFIGS):
                # Draw ground truth points only during the first pass
                draw_gt = (i == 0)
                config_slug = _sanitize_config_name(col_name)

                if save_heatmaps:
                    out_path = str(PROJECT_ROOT / output_dir / config_slug
                                    / f"HeatmapOverlay{image_name}.png")
                    t0 = time.perf_counter()
                    _, result = render_heatmap(
                        str(image_path),
                        output_path=out_path,
                        offset_step=offset_step,
                        alpha=alpha,
                        square_only=square_only,
                        gt_centers_orig=gt_xy if draw_gt else None,
                    )
                    t1 = time.perf_counter()
                else:
                    t0 = time.perf_counter()
                    result = find_symmetry_point(
                        str(image_path), offset_step=offset_step, alpha=alpha, square_only=square_only,
                    )
                    t1 = time.perf_counter()
                compute_seconds_by_config[col_name] += t1 - t0

                pred_orig_x = result.pixel_x + cut_x  # Reverse crop offset -> original coordinates
                pred_orig_y = result.pixel_y + cut_y
                dists = [math.hypot(pred_orig_x - gx, pred_orig_y - gy) for gx, gy in gt_xy]
                nearest_idx = min(range(len(dists)), key=lambda k: dists[k])  # nearest GT center
                min_dist = dists[nearest_idx]
                hit = min_dist <= threshold  # Hit if distance is within the tolerance threshold

                pred_box = predicted_bbox(result.pixel_x, result.pixel_y, result.rx, result.ry,
                                           PATCH_SIZE, cut_x, cut_y)
                (gt_cx, gt_cy), (gt_rx, gt_ry), gt_angle = centers[nearest_idx]
                gt_box = ellipse_to_bbox(gt_cx, gt_cy, gt_rx, gt_ry, gt_angle)  # rotate GT-Ellipse -> Bbox
                iou = iou_xyxy(pred_box, gt_box)  # "Area precision": overlap predicted vs. GT

                rows.append({
                    "image": image_name,
                    "category": category,
                    "img_type": img_type,
                    "group": angle_type,
                    "config": col_name,
                    "hit": hit,
                    "min_dist": round(min_dist, 1),
                    "iou": round(iou, 3),
                })
                print(f"  {'OK' if hit else 'x '}", end="", flush=True)
            print()
            images_processed += 1

    print(f"\ncompute time per config, over {images_processed} image(s) (I/O excluded except image read):")
    for col_name, _, _ in CONFIGS:
        seconds = compute_seconds_by_config[col_name]
        avg = seconds / max(images_processed, 1)
        print(f"  {col_name:<15} {seconds:.2f}s total, {avg:.3f}s/image")
    total_compute_seconds = sum(compute_seconds_by_config.values())
    print(f"  {'total':<15} {total_compute_seconds:.2f}s")

    df = pd.DataFrame(rows)
    config_names = [c[0] for c in CONFIGS]

    if save_csv:
        results_dir = PROJECT_ROOT / OUTPUT_DIR/ "csv_result"
        results_dir.mkdir(parents=True, exist_ok=True)
        for config_name, group_df in df.groupby("config"):
            group_df.to_csv(results_dir / f"{_sanitize_config_name(config_name)}.csv", index=False)

    pivot_close, pivot_angle, pivot_iou_angle = build_tables(df, config_names)
    print_tables(pivot_close, pivot_angle, pivot_iou_angle)

    return df, pivot_close


if __name__ == "__main__":
    evaluate_all()
