#!/usr/bin/env python3
"""Region segmentation using classical CV methods — no neural model needed.

Uses a combination of:
1. Color quantization (reduce to dominant colors)
2. Watershed algorithm for region boundaries
3. Connected components for distinct regions
"""

import argparse
import cv2
import numpy as np
import sys
from collections import Counter


def segment_regions(image_path, n_colors=12, min_area_pct=0.5):
    """Segment image into regions using color quantization + watershed."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: could not load {image_path}", file=sys.stderr)
        return None
    
    h, w = img.shape[:2]
    total_pixels = h * w
    
    # Work in LAB color space for perceptual uniformity
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    # Reshape for k-means
    pixels = lab.reshape(-1, 3).astype(np.float32)
    
    # K-means color quantization
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, n_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    
    # Reshape back to image
    quantized = labels.reshape(h, w)
    
    # Downsample first to reduce memory for smoothing
    scale = max(1, max(h, w) // 400)
    small_h, small_w = h // scale, w // scale
    quantized_small = cv2.resize(quantized.astype(np.float32), (small_w, small_h), 
                                  interpolation=cv2.INTER_NEAREST).astype(np.int32)
    
    # Smooth using scipy mode filter (much faster than pixel loop)
    from scipy.ndimage import median_filter
    quantized_smooth = median_filter(quantized_small, size=5)
    quantized_smooth = median_filter(quantized_smooth, size=5)
    
    # Upscale back
    quantized_smooth = cv2.resize(quantized_smooth.astype(np.float32), (w, h),
                                   interpolation=cv2.INTER_NEAREST).astype(np.int32)
    
    # Find connected components for each color label
    regions = []
    region_map = np.zeros((h, w), dtype=np.int32)
    region_id = 0
    
    for label_id in range(n_colors):
        mask = (quantized_smooth == label_id).astype(np.uint8)
        
        # Morphological cleanup
        kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel2)
        
        # Connected components
        n_components, comp_labels = cv2.connectedComponents(mask)
        
        for comp in range(1, n_components):
            comp_mask = (comp_labels == comp)
            area = comp_mask.sum()
            area_pct = area / total_pixels * 100
            
            if area_pct < min_area_pct:
                continue
            
            region_id += 1
            region_map[comp_mask] = region_id
            
            # Get properties
            ys, xs = np.where(comp_mask)
            region_pixels = img[comp_mask]
            mean_bgr = region_pixels.mean(axis=0)
            brightness = mean_bgr.mean()
            
            # Simple color name
            b, g, r = mean_bgr
            color_name = describe_color(b, g, r)
            
            regions.append({
                'id': region_id,
                'label': label_id,
                'area': int(area),
                'area_pct': area_pct,
                'brightness': brightness,
                'color_name': color_name,
                'bbox': {
                    'x1': int(xs.min()), 'y1': int(ys.min()),
                    'x2': int(xs.max()), 'y2': int(ys.max()),
                    'cx': int((xs.min() + xs.max()) // 2),
                    'cy': int((ys.min() + ys.max()) // 2),
                },
            })
    
    # Sort by area descending
    regions.sort(key=lambda r: r['area'], reverse=True)
    
    return img, region_map, regions


def describe_color(b, g, r):
    """Give a human-readable name to a BGR color."""
    brightness = (b + g + r) / 3
    
    if brightness < 40:
        return "black"
    if brightness > 220:
        return "white"
    
    # Check for grey (low saturation)
    max_c = max(b, g, r)
    min_c = min(b, g, r)
    sat = (max_c - min_c) / (max_c + 1)
    
    if sat < 0.1:
        if brightness < 100:
            return "dark-grey"
        if brightness < 170:
            return "grey"
        return "light-grey"
    
    # Find dominant channel
    if r > g and r > b:
        if g > b + 30:
            return "orange" if brightness > 120 else "brown"
        if brightness < 100:
            return "dark-red"
        return "red"
    if g > r and g > b:
        if b > r + 20:
            return "teal"
        if brightness < 100:
            return "dark-green"
        return "green"
    if b > r and b > g:
        if r > g + 20:
            return "purple"
        if g > r + 20:
            return "blue-grey"
        return "blue"
    
    if r > 150 and g > 150 and b < 100:
        return "yellow"
    
    return "mixed"


def render_ascii_regions(img, region_map, regions, width=70):
    """Render region map as ASCII."""
    h, w = img.shape[:2]
    target_h = max(int(width * (h / w) * 0.5), 10)
    
    # Downsample with nearest neighbor to preserve region IDs
    small = cv2.resize(region_map.astype(np.float32), (width, target_h),
                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
    
    # Assign characters to regions by rank (largest gets 'A', etc)
    id_to_char = {0: '·'}
    for i, r in enumerate(regions[:50]):
        id_to_char[r['id']] = chr(65 + i) if i < 26 else chr(97 + i - 26)
    
    lines = []
    lines.append(f"Regions: {len(regions)} total")
    lines.append("─" * (width + 2))
    
    # Map
    map_lines = []
    map_lines.append("┌" + "─" * width + "┐")
    for row in small:
        line = "│"
        for val in row:
            line += id_to_char.get(int(val), '?')
        line += "│"
        map_lines.append(line)
    map_lines.append("└" + "─" * width + "┘")
    
    # Legend
    legend = []
    legend.append("\nLegend (by area):")
    for i, r in enumerate(regions[:20]):
        char = id_to_char.get(r['id'], '?')
        bx = r['bbox']['cx'] / w * 100
        by = r['bbox']['cy'] / h * 100
        pos = describe_position(bx, by)
        legend.append(f"  [{char}] {r['area_pct']:5.1f}%  {pos:12s}  {r['color_name']:12s}  brightness:{r['brightness']:.0f}")
    
    return "\n".join(lines + map_lines + legend)


def describe_position(bx, by):
    """Describe position as text."""
    v = "top" if by < 33 else "mid" if by < 66 else "bot"
    h = "left" if bx < 33 else "center" if bx < 66 else "right"
    return f"{v}-{h}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classical CV region segmentation")
    parser.add_argument("image", help="Path to image")
    parser.add_argument("-c", "--colors", type=int, default=12, help="Number of color clusters")
    parser.add_argument("-w", "--width", type=int, default=70, help="ASCII map width")
    parser.add_argument("--min-area", type=float, default=0.5, help="Min region area as % of frame")
    parser.add_argument("-o", "--output", help="Save visualization")
    args = parser.parse_args()
    
    result = segment_regions(args.image, args.colors, args.min_area)
    if result is None:
        sys.exit(1)
    
    img, region_map, regions = result
    
    # ASCII output
    print(render_ascii_regions(img, region_map, regions, args.width))
    
    # Save visualization
    if args.output:
        # Color each region differently
        overlay = img.copy()
        np.random.seed(42)
        for r in regions:
            mask = (region_map == r['id'])
            color = np.random.randint(50, 255, 3).tolist()
            overlay[mask] = (overlay[mask] * 0.5 + np.array(color) * 0.5).astype(np.uint8)
        cv2.imwrite(args.output, overlay)
        print(f"\nSaved visualization to {args.output}", file=sys.stderr)
