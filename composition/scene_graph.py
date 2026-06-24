#!/usr/bin/env python3
"""
Scene Graph Builder — joins Florence phrase grounding with Depth Anything V2.

Produces a structured world model of an image: labeled objects with bounding boxes,
depth ordering, layer grouping, and spatial relationships.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def load_depth_model(device="cuda"):
    """Load Depth Anything V2 Small."""
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    # Load pretrained weights from HuggingFace cache or download
    from huggingface_hub import hf_hub_download
    weights_path = hf_hub_download(
        repo_id="depth-anything/Depth-Anything-V2-Small",
        filename="depth_anything_v2_vits.pth",
    )
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model = model.to(device).eval()
    return model


def estimate_depth(image_path: str, model, device="cuda") -> np.ndarray:
    """Generate depth map from an image. Returns HxW float array (0=near, 1=far).
    
    Depth Anything V2 outputs inverse depth (larger = closer).
    We invert so 0 = nearest, 1 = farthest.
    """
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)
    
    with torch.no_grad():
        raw_depth = model.infer_image(img_np)  # HxW float, inverse depth
    
    # Invert: high inverse depth (close) → 0, low inverse depth (far) → 1
    depth = 1.0 - raw_depth
    
    # Normalize to 0-1 within this image
    depth_min, depth_max = depth.min(), depth.max()
    if depth_max - depth_min > 1e-6:
        depth_norm = (depth - depth_min) / (depth_max - depth_min)
    else:
        depth_norm = np.zeros_like(depth)
    
    return depth_norm


def extract_region_depth(depth_map: np.ndarray, bbox: list[int | float], img_w: int, img_h: int) -> dict:
    """Extract depth statistics for a bounding box region.
    
    bbox: [x1, y1, x2, y2] in pixel coordinates.
    Returns depth stats relative to this image's depth range.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    # Clamp to image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return {"median": 0.5, "mean": 0.5, "range": 0.0, "std": 0.0}
    
    region = depth_map[y1:y2, x1:x2]
    
    return {
        "median": round(float(np.median(region)), 4),
        "mean": round(float(np.mean(region)), 4),
        "range": round(float(region.max() - region.min()), 4),
        "std": round(float(np.std(region)), 4),
        "min": round(float(region.min()), 4),
        "max": round(float(region.max()), 4),
    }


def classify_depth_layer(depth_value: float) -> str:
    """Classify a normalized depth value into a layer."""
    if depth_value < 0.25:
        return "foreground"
    elif depth_value < 0.5:
        return "mid-near"
    elif depth_value < 0.75:
        return "mid-far"
    else:
        return "background"


def build_scene_graph(image_path: str, phrase_regions: list[dict], depth_model, device="cuda") -> dict:
    """Build a scene graph by joining phrase grounding with depth estimation.
    
    Args:
        image_path: Path to the image
        phrase_regions: Output from analyze_phrase_grounding (list of dicts with label, bbox, etc.)
        depth_model: Loaded Depth Anything V2 model
    
    Returns:
        Scene graph with depth-annotated regions and spatial relationships.
    """
    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size
    
    # Generate depth map
    depth_map = estimate_depth(image_path, depth_model, device)
    
    # Deduplicate phrase regions (strip articles for matching)
    seen_labels = {}
    unique_regions = []
    for region in phrase_regions:
        # Normalize: lowercase, strip leading articles
        raw_label = region["label"].strip()
        key = raw_label.lower()
        for article in ("the ", "a ", "an "):
            if key.startswith(article):
                key = key[len(article):]
                break
        
        if key not in seen_labels:
            seen_labels[key] = region
            unique_regions.append(region)
        else:
            # Keep the one with larger area
            existing = seen_labels[key]
            if region.get("width_pct", 0) * region.get("height_pct", 0) > \
               existing.get("width_pct", 0) * existing.get("height_pct", 0):
                seen_labels[key] = region
                unique_regions = [r for r in unique_regions if r["label"].strip().lower().lstrip("the ").lstrip("a ").lstrip("an ") != key]
                unique_regions.append(region)
    
    # Annotate each phrase-grounded region with depth
    annotated = []
    for region in unique_regions:
        bbox = region["bbox"]
        depth_stats = extract_region_depth(depth_map, bbox, img_w, img_h)
        layer = classify_depth_layer(depth_stats["median"])
        
        annotated.append({
            **region,
            "depth": depth_stats,
            "layer": layer,
        })
    
    # Sort by depth (nearest first)
    by_depth = sorted(annotated, key=lambda r: r["depth"]["median"])
    
    # Build depth ordering (who's in front of whom)
    depth_order = [r["label"] for r in by_depth]
    
    # Group by layer
    layers = {}
    for r in annotated:
        layer = r["layer"]
        if layer not in layers:
            layers[layer] = []
        layers[layer].append(r["label"])
    
    # Compute spatial relationships between pairs
    relationships = []
    for i, a in enumerate(annotated):
        for j, b in enumerate(annotated):
            if i >= j:
                continue
            
            # Horizontal relationship
            ax, ay = a["centroid"]["x"], a["centroid"]["y"]
            bx, by = b["centroid"]["x"], b["centroid"]["y"]
            
            h_rel = "left of" if ax < bx - 0.1 else ("right of" if ax > bx + 0.1 else "aligned with")
            v_rel = "above" if ay < by - 0.1 else ("below" if ay > by + 0.1 else "level with")
            d_rel = "in front of" if a["depth"]["median"] < b["depth"]["median"] - 0.05 else (
                "behind" if a["depth"]["median"] > b["depth"]["median"] + 0.05 else "same depth as"
            )
            
            # Overlap check
            a_bbox = a["bbox"]
            b_bbox = b["bbox"]
            overlap_x = max(0, min(a_bbox[2], b_bbox[2]) - max(a_bbox[0], b_bbox[0]))
            overlap_y = max(0, min(a_bbox[3], b_bbox[3]) - max(a_bbox[1], b_bbox[1]))
            a_area = (a_bbox[2] - a_bbox[0]) * (a_bbox[3] - a_bbox[1])
            b_area = (b_bbox[2] - b_bbox[0]) * (b_bbox[3] - b_bbox[1])
            overlap_area = overlap_x * overlap_y
            overlap_pct = overlap_area / min(a_area, b_area) if min(a_area, b_area) > 0 else 0
            
            relationships.append({
                "pair": (a["label"], b["label"]),
                "horizontal": h_rel,
                "vertical": v_rel,
                "depth": d_rel,
                "overlap_pct": round(overlap_pct, 3),
            })
    
    # Full-frame depth stats
    full_stats = {
        "median": round(float(np.median(depth_map)), 4),
        "mean": round(float(np.mean(depth_map)), 4),
        "range": round(float(depth_map.max() - depth_map.min()), 4),
    }
    
    # Quadrant depth analysis
    h, w = depth_map.shape
    mid_y, mid_x = h // 2, w // 2
    quadrant_depth = {
        "upper-left": round(float(np.mean(depth_map[:mid_y, :mid_x])), 4),
        "upper-right": round(float(np.mean(depth_map[:mid_y, mid_x:])), 4),
        "lower-left": round(float(np.mean(depth_map[mid_y:, :mid_x])), 4),
        "lower-right": round(float(np.mean(depth_map[mid_y:, mid_x:])), 4),
    }
    
    # Thirds depth analysis
    t_h, t_w = h // 3, w // 3
    thirds_depth = {
        "top": round(float(np.mean(depth_map[:t_h, :])), 4),
        "middle": round(float(np.mean(depth_map[t_h:2*t_h, :])), 4),
        "bottom": round(float(np.mean(depth_map[2*t_h:, :])), 4),
        "left": round(float(np.mean(depth_map[:, :t_w])), 4),
        "center": round(float(np.mean(depth_map[:, t_w:2*t_w])), 4),
        "right": round(float(np.mean(depth_map[:, 2*t_w:])), 4),
    }
    
    return {
        "regions": annotated,
        "depth_order": depth_order,
        "layers": layers,
        "relationships": relationships,
        "full_frame_depth": full_stats,
        "quadrant_depth": quadrant_depth,
        "thirds_depth": thirds_depth,
        "depth_map_shape": list(depth_map.shape),
    }


def format_scene_graph(graph: dict) -> str:
    """Format scene graph as readable text."""
    lines = []
    
    lines.append("=== SCENE GRAPH ===")
    lines.append("")
    
    # Regions sorted by depth
    lines.append("OBJECTS (nearest → farthest):")
    lines.append("-" * 60)
    for r in sorted(graph["regions"], key=lambda x: x["depth"]["median"]):
        d = r["depth"]
        lines.append(
            f"  {r['label']:30s} | {r['layer']:10s} | "
            f"depth:{d['median']:.3f} (±{d['std']:.3f}, range {d['range']:.3f}) | "
            f"{r['width_pct']}%×{r['height_pct']}% at {r['position']}"
        )
    
    # Layer composition
    lines.append("")
    lines.append("DEPTH LAYERS:")
    lines.append("-" * 60)
    for layer in ["foreground", "mid-near", "mid-far", "background"]:
        items = graph["layers"].get(layer, [])
        if items:
            lines.append(f"  {layer:12s}: {', '.join(items)}")
    
    # Spatial relationships
    if graph["relationships"]:
        lines.append("")
        lines.append("SPATIAL RELATIONSHIPS:")
        lines.append("-" * 60)
        for rel in graph["relationships"]:
            a, b = rel["pair"]
            parts = [f"{a} is"]
            if rel["depth"] != "same depth as":
                parts.append(f"{rel['depth']}")
            parts.append(f"{b}")
            if rel["horizontal"] != "aligned with":
                parts.append(f"({rel['horizontal']} each other)")
            elif rel["vertical"] != "level with":
                parts.append(f"({rel['vertical']} each other)")
            if rel["overlap_pct"] > 0.1:
                parts.append(f"[{rel['overlap_pct']*100:.0f}% overlap]")
            lines.append(f"  {' '.join(parts)}")
    
    # Frame depth profile
    lines.append("")
    lines.append("FRAME DEPTH PROFILE:")
    lines.append("-" * 60)
    fd = graph["full_frame_depth"]
    lines.append(f"  Overall: median {fd['median']:.3f}, range {fd['range']:.3f}")
    
    td = graph["thirds_depth"]
    lines.append(f"  Vertical: top={td['top']:.3f} mid={td['middle']:.3f} bot={td['bottom']:.3f}")
    lines.append(f"  Horizontal: left={td['left']:.3f} center={td['center']:.3f} right={td['right']:.3f}")
    
    # Compositional reading from depth
    lines.append("")
    lines.append("DEPTH COMPOSITION:")
    lines.append("-" * 60)
    
    # Check for depth compression vs depth spread
    depth_range = fd["range"]
    if depth_range < 0.3:
        lines.append("  Shallow depth — compressed/flattened space, graphic composition")
    elif depth_range > 0.7:
        lines.append("  Deep depth — strong spatial recession, volumetric composition")
    else:
        lines.append("  Moderate depth — layered but not dramatically recessional")
    
    # Check for depth asymmetry
    td = graph["thirds_depth"]
    if abs(td["left"] - td["right"]) > 0.1:
        deeper_side = "right" if td["right"] > td["left"] else "left"
        lines.append(f"  Depth asymmetry — {deeper_side} side recedes further")
    
    if abs(td["top"] - td["bottom"]) > 0.1:
        deeper_vert = "top" if td["top"] > td["bottom"] else "bottom"
        lines.append(f"  Vertical recession — {deeper_vert} has more depth")
    
    # Check layer density
    fg_count = len(graph["layers"].get("foreground", []))
    bg_count = len(graph["layers"].get("background", []))
    if fg_count > bg_count * 2:
        lines.append("  Front-loaded — foreground crowded, background sparse")
    elif bg_count > fg_count * 2:
        lines.append("  Back-loaded — background detail, foreground minimal")
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Scene Graph Builder")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--output", "-o", help="Output JSON file")
    parser.add_argument("--caption", "-c", help="Florence caption for phrase grounding (if not provided, runs Florence)")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", file=sys.stderr)
    
    # Load depth model
    print("Loading Depth Anything V2 Small...", file=sys.stderr)
    depth_model = load_depth_model(device)
    print("Depth model loaded.", file=sys.stderr)
    
    # Load Florence for phrase grounding
    print("Loading Florence-2...", file=sys.stderr)
    from transformers import AutoModelForCausalLM, AutoProcessor
    florence = AutoModelForCausalLM.from_pretrained(
        "microsoft/Florence-2-large",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
    print("Florence loaded.", file=sys.stderr)
    
    # Get caption if not provided
    if not args.caption:
        from analyze import analyze_description
        caption = analyze_description(args.image, florence, processor)
        print(f"Caption: {caption}", file=sys.stderr)
    else:
        caption = args.caption
    
    # Phrase grounding
    from analyze import analyze_phrase_grounding
    regions = analyze_phrase_grounding(args.image, florence, processor, caption=caption)
    print(f"Grounded {len(regions)} phrases.", file=sys.stderr)
    
    # Unload Florence to free VRAM for depth model
    del florence
    torch.cuda.empty_cache()
    
    # Build scene graph
    print("Building scene graph...", file=sys.stderr)
    graph = build_scene_graph(args.image, regions, depth_model, device)
    
    # Format and print
    text = format_scene_graph(graph)
    print(text)
    
    # Save JSON
    output = {
        "source": args.image,
        "caption": caption,
        "scene_graph": graph,
    }
    
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2))
        print(f"\nWritten to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
