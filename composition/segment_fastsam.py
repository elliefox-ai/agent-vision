#!/usr/bin/env python3
"""FastSAM segmentation — lightweight YOLO-based segment everything.

Uses Ultralytics FastSAM (22MB) instead of SAM2 (~200MB+).
Runs in ~175ms on RTX 3080.
"""

import argparse
import cv2
import numpy as np
import torch
import sys


def segment_fastsam(image_path, model_size="s", conf=0.4, iou=0.9):
    """Run FastSAM segmentation on an image."""
    from ultralytics import FastSAM
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: could not load {image_path}", file=sys.stderr)
        return None
    
    h, w = img.shape[:2]
    total_pixels = h * w
    
    # Load model
    model = FastSAM(f'FastSAM-{model_size}.pt')
    
    # Run inference — segment everything
    results = model(image_path, device=0, conf=conf, iou=iou, 
                    retina_masks=True, imgsz=1024)
    
    # Extract masks
    masks_data = results[0].masks
    
    if masks_data is None:
        print("No segments found", file=sys.stderr)
        return None
    
    masks = masks_data.data.cpu().numpy()  # (N, H, W)
    
    # Build region map — each pixel assigned to one segment
    region_map = np.zeros((h, w), dtype=np.int32)
    
    # Sort by area (largest first) so larger regions get priority
    areas = masks.sum(axis=(1, 2))
    order = np.argsort(-areas)
    
    regions = []
    for rank, idx in enumerate(order):
        mask = masks[idx]
        # Resize mask to original image size if needed
        if mask.shape != (h, w):
            mask_resized = cv2.resize(mask.astype(np.float32), (w, h), 
                                       interpolation=cv2.INTER_NEAREST)
            mask_bool = mask_resized > 0.5
        else:
            mask_bool = mask > 0
        
        area = mask_bool.sum()
        area_pct = area / total_pixels * 100
        
        if area_pct < 0.3:  # Skip tiny fragments
            continue
        
        region_id = rank + 1
        region_map[mask_bool] = region_id
        
        # Get region properties
        region_pixels = img[mask_bool]
        mean_bgr = region_pixels.mean(axis=0)
        brightness = mean_bgr.mean()
        
        ys, xs = np.where(mask_bool)
        
        regions.append({
            'id': region_id,
            'area': int(area),
            'area_pct': area_pct,
            'brightness': brightness,
            'color_name': describe_color(*mean_bgr),
            'bbox': {
                'x1': int(xs.min()), 'y1': int(ys.min()),
                'x2': int(xs.max()), 'y2': int(ys.max()),
                'cx': int((xs.min() + xs.max()) // 2),
                'cy': int((ys.min() + ys.max()) // 2),
            },
            'shape_ratio': (ys.max() - ys.min()) / max(1, (xs.max() - xs.min())),
        })
    
    return img, region_map, regions


def describe_color(b, g, r):
    """Human-readable color name from BGR."""
    brightness = (b + g + r) / 3
    if brightness < 40: return "black"
    if brightness > 220: return "white"
    
    max_c, min_c = max(b, g, r), min(b, g, r)
    sat = (max_c - min_c) / (max_c + 1)
    
    if sat < 0.1:
        if brightness < 100: return "dark-grey"
        if brightness < 170: return "grey"
        return "light-grey"
    
    if r > g and r > b:
        if g > b + 30: return "orange" if brightness > 120 else "brown"
        return "dark-red" if brightness < 100 else "red"
    if g > r and g > b:
        if b > r + 20: return "teal"
        return "dark-green" if brightness < 100 else "green"
    if b > r and b > g:
        if r > g + 20: return "purple"
        return "blue"
    if r > 150 and g > 150 and b < 100: return "yellow"
    return "mixed"


def describe_position(bx, by):
    v = "top" if by < 33 else "mid" if by < 66 else "bot"
    h = "left" if bx < 33 else "center" if bx < 66 else "right"
    return f"{v}-{h}"


def render_ascii(img, region_map, regions, width=70):
    """Render segmentation as ASCII region map."""
    h, w = img.shape[:2]
    target_h = max(int(width * (h / w) * 0.5), 10)
    
    # Downsample preserving region IDs
    small = cv2.resize(region_map.astype(np.float32), (width, target_h),
                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
    
    # Assign characters — largest regions get earliest letters
    id_to_char = {0: '.'}
    for i, r in enumerate(regions[:52]):
        if i < 26:
            id_to_char[r['id']] = chr(65 + i)
        else:
            id_to_char[r['id']] = chr(97 + i - 26)
    
    lines = []
    lines.append(f"FastSAM: {len(regions)} segments (>0.3% of frame)")
    lines.append("=" * (width + 2))
    
    # Map
    lines.append("+" + "-" * width + "+")
    for row in small:
        line = "|"
        for val in row:
            line += id_to_char.get(int(val), '?')
        line += "|"
        lines.append(line)
    lines.append("+" + "-" * width + "+")
    
    # Legend
    lines.append("")
    lines.append("Legend (by area):")
    for r in regions[:20]:
        char = id_to_char.get(r['id'], '?')
        bx = r['bbox']['cx'] / w * 100
        by = r['bbox']['cy'] / h * 100
        pos = describe_position(bx, by)
        shape = "tall" if r['shape_ratio'] > 1.5 else "wide" if r['shape_ratio'] < 0.67 else "square"
        lines.append(f"  [{char}] {r['area_pct']:5.1f}%  {pos:12s}  {r['color_name']:12s}  {shape:6s}  bri:{r['brightness']:.0f}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FastSAM segmentation")
    parser.add_argument("image", help="Path to image")
    parser.add_argument("-s", "--size", default="s", choices=["s", "x"],
                       help="Model size (s=22MB, x=150MB)")
    parser.add_argument("-w", "--width", type=int, default=70)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.9)
    parser.add_argument("-o", "--output", help="Save visualization")
    args = parser.parse_args()
    
    result = segment_fastsam(args.image, args.size, args.conf, args.iou)
    if result is None:
        sys.exit(1)
    
    img, region_map, regions = result
    print(render_ascii(img, region_map, regions, args.width))
    
    if args.output:
        overlay = img.copy()
        np.random.seed(42)
        for r in regions:
            mask = (region_map == r['id'])
            color = np.random.randint(50, 255, 3).tolist()
            overlay[mask] = (overlay[mask] * 0.4 + np.array(color) * 0.6).astype(np.uint8)
        cv2.imwrite(args.output, overlay)
