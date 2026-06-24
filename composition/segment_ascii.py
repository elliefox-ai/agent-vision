#!/usr/bin/env python3
"""Segment-to-ASCII map — renders FastSAM regions as labeled zones.

Translates segmentation masks into a spatial ASCII map where each letter
represents a distinct region. This gives LLMs spatial context about
what's where in an image without needing to see pixels.
"""

import argparse
import cv2
import numpy as np
import sys
from pathlib import Path


def build_region_ascii(image_path, width=80, min_area_pct=1.0, 
                       conf=0.4, iou=0.9, model_size="s"):
    """Build ASCII map from FastSAM segments.
    
    Each letter = a FastSAM region, sized proportionally, positioned spatially.
    """
    from ultralytics import FastSAM
    
    img = cv2.imread(image_path)
    if img is None:
        return f"Error: could not load {image_path}"
    
    h, w = img.shape[:2]
    total_pixels = h * w
    
    # Run FastSAM
    model = FastSAM(f'FastSAM-{model_size}.pt')
    results = model(image_path, device=0, conf=conf, iou=iou,
                    retina_masks=True, imgsz=1024)
    
    masks_data = results[0].masks
    if masks_data is None:
        return "No segments found"
    
    masks = masks_data.data.cpu().numpy()
    
    # Build region map on original image
    region_map = np.zeros((h, w), dtype=np.int32)
    areas = masks.sum(axis=(1, 2))
    order = np.argsort(-areas)
    
    regions = []
    for rank, idx in enumerate(order):
        mask = masks[idx]
        if mask.shape != (h, w):
            mask_resized = cv2.resize(mask.astype(np.float32), (w, h),
                                       interpolation=cv2.INTER_NEAREST)
            mask_bool = mask_resized > 0.5
        else:
            mask_bool = mask > 0
        
        area = mask_bool.sum()
        area_pct = area / total_pixels * 100
        
        if area_pct < min_area_pct:
            continue
        
        region_id = rank + 1
        region_map[mask_bool] = region_id
        
        # Region properties
        region_pixels = img[mask_bool]
        mean_bgr = region_pixels.mean(axis=0)
        brightness = mean_bgr.mean()
        
        ys, xs = np.where(mask_bool)
        
        regions.append({
            'id': region_id,
            'area_pct': round(area_pct, 1),
            'brightness': round(brightness),
            'mean_color_bgr': [int(c) for c in mean_bgr],
            'centroid_x': int(xs.mean()),
            'centroid_y': int(ys.mean()),
        })
    
    if not regions:
        return "No significant regions found"
    
    # Assign letters (A-Z, then a-z)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    for i, r in enumerate(regions):
        r['label'] = labels[i] if i < len(labels) else str(i)
    
    # Build label lookup
    id_to_label = {r['id']: r['label'] for r in regions}
    
    # Downsample region_map to ASCII grid
    grid_h = int(width * h / w * 0.5)  # chars are ~2x tall
    grid_h = max(grid_h, 10)
    
    # Resize region_map to grid size
    small_map = cv2.resize(region_map, (width, grid_h), 
                           interpolation=cv2.INTER_NEAREST)
    
    # Build ASCII art
    lines = []
    lines.append("┌" + "─" * width + "┐")
    
    for y in range(grid_h):
        row = "│"
        for x in range(width):
            rid = small_map[y, x]
            if rid == 0:
                row += " "
            else:
                row += id_to_label.get(rid, "?")
        row += "│"
        lines.append(row)
    
    lines.append("└" + "─" * width + "┘")
    
    # Build legend with spatial position
    legend_lines = []
    for r in regions:
        b = r['brightness']
        if b < 40:
            bri = "dark"
        elif b < 100:
            bri = "dim"
        elif b < 170:
            bri = "mid"
        else:
            bri = "bright"
        
        # Spatial position from centroid
        cx_norm = r['centroid_x'] / w
        cy_norm = r['centroid_y'] / h
        px = "left" if cx_norm < 0.33 else ("right" if cx_norm > 0.66 else "center")
        py = "top" if cy_norm < 0.33 else ("bottom" if cy_norm > 0.66 else "mid")
        pos = f"{py}-{px}"
        
        legend_lines.append(
            f"  {r['label']}={bri} {r['area_pct']}% {pos}"
        )
    
    # Format legend in columns
    legend_text = "Legend:\n"
    col_width = 24
    cols = 3
    for i in range(0, len(legend_lines), cols):
        row_items = legend_lines[i:i+cols]
        legend_text += "".join(s.ljust(col_width) for s in row_items) + "\n"
    
    return "\n".join(lines) + "\n" + legend_text


def main():
    parser = argparse.ArgumentParser(description="Segment-to-ASCII map")
    parser.add_argument("input", help="Image file")
    parser.add_argument("--width", "-w", type=int, default=80, help="ASCII width (default: 80)")
    parser.add_argument("--min-area", type=float, default=1.0, help="Minimum region area %% (default: 1.0)")
    args = parser.parse_args()
    
    result = build_region_ascii(args.input, width=args.width, min_area_pct=args.min_area)
    print(result)


if __name__ == "__main__":
    main()
