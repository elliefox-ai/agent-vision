#!/usr/bin/env python3
"""
Visual Composition Analyzer
Analyzes images across multiple channels: spatial, color, luminance, saliency.
Outputs structured JSON for correlation with textual/emotional descriptions.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics import FastSAM as FastSAMModel
from sklearn.cluster import KMeans
from PIL import Image


def analyze_objects(image: np.ndarray, model=None) -> list[dict]:
    """Detect objects with bounding boxes and spatial positions."""
    if model is None:
        model = YOLO("yolo11n.pt")
    
    results = model(image, verbose=False)
    h, w = image.shape[:2]
    objects = []
    
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = model.names[cls]
        
        # Spatial analysis
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        area_pct = (bw * bh) / (w * h)
        
        # Quadrant
        qx = "left" if cx < w / 3 else ("right" if cx > 2 * w / 3 else "center")
        qy = "upper" if cy < h / 3 else ("lower" if cy > 2 * h / 3 else "middle")
        quadrant = f"{qy}-{qx}"
        
        # Thirds position
        third_x = "left-third" if cx < w / 3 else ("right-third" if cx > 2 * w / 3 else "center-third")
        third_y = "top-third" if cy < h / 3 else ("bottom-third" if cy > 2 * h / 3 else "middle-third")
        
        objects.append({
            "label": label,
            "confidence": round(conf, 3),
            "bbox": [round(float(v), 1) for v in [x1, y1, x2, y2]],
            "center": [round(float(cx), 1), round(float(cy), 1)],
            "size_pct": round(float(area_pct), 4),
            "quadrant": quadrant,
            "thirds": f"{third_y} × {third_x}",
            "aspect_ratio": round(float(bw / bh), 2) if bh > 0 else 0,
        })
    
    return objects


def analyze_colors(image: np.ndarray, n_colors: int = 8) -> dict:
    """Extract dominant colors with spatial distribution."""
    h, w = image.shape[:2]
    
    # Reshape for clustering
    pixels = image.reshape(-1, 3).astype(np.float32)
    
    # Sample for speed on large images
    if len(pixels) > 100000:
        indices = np.random.choice(len(pixels), 100000, replace=False)
        sample = pixels[indices]
    else:
        sample = pixels
    
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(sample)
    
    # Count pixels per cluster (on full image)
    labels = kmeans.predict(pixels)
    counts = np.bincount(labels)
    
    # Sort by prevalence
    sorted_idx = np.argsort(-counts)
    
    colors = []
    for idx in sorted_idx:
        center = kmeans.cluster_centers_[idx].astype(int)
        r, g, b = center
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        pct = float(counts[idx]) / len(pixels)
        
        colors.append({
            "hex": hex_color,
            "rgb": [int(r), int(g), int(b)],
            "pct": round(pct, 4),
            "luminance": round(0.299 * r + 0.587 * g + 0.114 * b, 1),
        })
    
    # Color temperature (simplified: warm = high R/B ratio, cool = high B/R)
    avg_r = np.mean(pixels[:, 0])
    avg_b = np.mean(pixels[:, 2])
    temp_ratio = avg_r / (avg_b + 1)
    temperature = "warm" if temp_ratio > 1.2 else ("cool" if temp_ratio < 0.8 else "neutral")
    
    # Overall brightness
    avg_brightness = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))) / 255.0
    
    return {
        "dominant": colors,
        "temperature": temperature,
        "temp_ratio": round(float(temp_ratio), 3),
        "avg_brightness": round(avg_brightness, 4),
    }


def analyze_luminance(image: np.ndarray) -> dict:
    """Analyze brightness distribution across frame quadrants."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    
    # Quadrant analysis
    mid_y, mid_x = h // 2, w // 2
    quadrants = {
        "upper-left": float(np.mean(gray[:mid_y, :mid_x])),
        "upper-right": float(np.mean(gray[:mid_y, mid_x:])),
        "lower-left": float(np.mean(gray[mid_y:, :mid_x])),
        "lower-right": float(np.mean(gray[mid_y:, mid_x:])),
    }
    
    # Thirds analysis (more cinematic)
    t_h, t_w = h // 3, w // 3
    thirds = {
        "top": float(np.mean(gray[:t_h, :])),
        "middle": float(np.mean(gray[t_h:2*t_h, :])),
        "bottom": float(np.mean(gray[2*t_h:, :])),
        "left": float(np.mean(gray[:, :t_w])),
        "center": float(np.mean(gray[:, t_w:2*t_w])),
        "right": float(np.mean(gray[:, 2*t_w:])),
    }
    
    # Brightest point
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(gray)
    
    # Darkest point
    darkest = {"x": int(min_loc[0]), "y": int(min_loc[1]), "value": round(float(min_val), 4)}
    brightest = {"x": int(max_loc[0]), "y": int(max_loc[1]), "value": round(float(max_val), 4)}
    
    # Contrast (standard deviation of brightness)
    contrast = float(np.std(gray))
    
    # Light/dark balance
    dark_pct = float(np.sum(gray < 0.25) / gray.size)
    mid_pct = float(np.sum((gray >= 0.25) & (gray < 0.75)) / gray.size)
    light_pct = float(np.sum(gray >= 0.75) / gray.size)
    
    return {
        "quadrants": {k: round(v, 4) for k, v in quadrants.items()},
        "thirds": {k: round(v, 4) for k, v in thirds.items()},
        "brightest": brightest,
        "darkest": darkest,
        "contrast": round(contrast, 4),
        "distribution": {
            "dark_pct": round(dark_pct, 4),
            "mid_pct": round(mid_pct, 4),
            "light_pct": round(light_pct, 4),
        },
    }


def _saliency_spectral_residual(image: np.ndarray) -> np.ndarray:
    """Manual spectral residual saliency (fallback when opencv-contrib not available)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # FFT
    dft = cv2.dft(gray, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    # Magnitude and phase
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    phase = cv2.phase(dft_shift[:, :, 0], dft_shift[:, :, 1])
    
    # Log magnitude
    log_magnitude = np.log1p(magnitude)
    
    # Average log magnitude (smoothed)
    h, w = log_magnitude.shape
    kernel = np.ones((h // 8, w // 8), dtype=np.float32) / ((h // 8) * (w // 8))
    kernel = kernel[:log_magnitude.shape[0], :log_magnitude.shape[1]]
    avg_log = cv2.filter2D(log_magnitude, -1, np.ones((3, 3), dtype=np.float32) / 9)
    
    # Spectral residual
    spectral_residual = log_magnitude - avg_log
    
    # Reconstruct
    new_magnitude = np.expm1(spectral_residual)
    real = new_magnitude * np.cos(phase)
    imag = new_magnitude * np.sin(phase)
    
    # Inverse FFT
    idft_shift = np.dstack([real, imag])
    idft = np.fft.ifftshift(idft_shift)
    result = cv2.idft(idft)
    saliency_map = cv2.magnitude(result[:, :, 0], result[:, :, 1])
    
    # Normalize to 0-1
    saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
    
    # Smooth
    saliency_map = cv2.GaussianBlur(saliency_map, (11, 11), 0)
    
    return saliency_map


def analyze_saliency(image: np.ndarray) -> dict:
    """Generate saliency map using spectral residual method."""
    # Try OpenCV contrib saliency first, fallback to manual implementation
    try:
        saliency_engine = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, saliency_map = saliency_engine.computeSaliency(image)
        if not success:
            raise RuntimeError("OpenCV saliency failed")
    except AttributeError:
        # No contrib — implement spectral residual manually
        saliency_map = _saliency_spectral_residual(image)
    
    h, w = saliency_map.shape
    
    # Find peak saliency regions
    # Threshold and find contours
    thresh = saliency_map > (np.mean(saliency_map) + np.std(saliency_map))
    thresh_uint8 = (thresh * 255).astype(np.uint8)
    contours, _ = cv2.findContours(thresh_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    regions = []
    for contour in contours:
        M = cv2.moments(contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            area = cv2.contourArea(contour)
            # Get mean saliency in this region
            mask = np.zeros_like(saliency_map, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, -1)
            strength = float(np.mean(saliency_map[mask > 0]))
            
            regions.append({
                "x": cx, "y": cy,
                "area_pct": round(area / (h * w), 4),
                "strength": round(strength, 4),
            })
    
    # Sort by strength
    regions.sort(key=lambda r: r["strength"], reverse=True)
    
    # Top 5 peaks
    peaks = regions[:5]
    
    # Overall saliency stats
    return {
        "peak_regions": peaks,
        "max_saliency": round(float(np.max(saliency_map)), 4),
        "mean_saliency": round(float(np.mean(saliency_map)), 4),
        "saliency_spread": round(float(np.std(saliency_map)), 4),
        "frame_coverage": round(sum(r["area_pct"] for r in regions), 4),
    }


def compute_weight_distribution(image: np.ndarray) -> dict:
    """
    Compute visual weight distribution (Bang's principles).
    Gravity, size, contrast, color intensity all contribute to where weight sits.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    
    # Visual weight ≈ brightness + contrast in local regions
    # Higher contrast = more visual weight
    # Using Laplacian variance as a proxy for visual complexity/weight
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    complexity = np.abs(laplacian)
    
    # Combine brightness-weighted complexity
    weight_map = complexity * (1 - gray)  # Dark areas with high contrast = heavy
    
    # Normalize
    weight_map = weight_map / (np.sum(weight_map) + 1e-8)
    
    # Center of visual mass
    yy, xx = np.mgrid[0:h, 0:w]
    total_weight = np.sum(weight_map)
    com_x = float(np.sum(xx * weight_map) / total_weight) if total_weight > 0 else w / 2
    com_y = float(np.sum(yy * weight_map) / total_weight) if total_weight > 0 else h / 2
    
    # Weight by thirds (vertical)
    t_h = h // 3
    top_weight = float(np.sum(weight_map[:t_h, :]))
    mid_weight = float(np.sum(weight_map[t_h:2*t_h, :]))
    bot_weight = float(np.sum(weight_map[2*t_h:, :]))
    total = top_weight + mid_weight + bot_weight
    
    # Weight by halves (horizontal)
    left_weight = float(np.sum(weight_map[:, :w//2]))
    right_weight = float(np.sum(weight_map[:, w//2:]))
    h_total = left_weight + right_weight
    
    return {
        "center_of_mass": {
            "x": round(com_x, 1),
            "y": round(com_y, 1),
            "normalized_x": round(com_x / w, 3),
            "normalized_y": round(com_y / h, 3),
        },
        "vertical_distribution": {
            "top": round(top_weight / total, 4) if total > 0 else 0.333,
            "middle": round(mid_weight / total, 4) if total > 0 else 0.333,
            "bottom": round(bot_weight / total, 4) if total > 0 else 0.333,
        },
        "horizontal_distribution": {
            "left": round(left_weight / h_total, 4) if h_total > 0 else 0.5,
            "right": round(right_weight / h_total, 4) if h_total > 0 else 0.5,
        },
        "heaviness": "top-heavy" if top_weight > bot_weight * 1.2 else ("bottom-heavy" if bot_weight > top_weight * 1.2 else "balanced"),
        "lean": "left" if left_weight > right_weight * 1.15 else ("right" if right_weight > left_weight * 1.15 else "centered"),
    }


def analyze_segments(image: np.ndarray, conf: float = 0.25, iou: float = 0.8) -> dict:
    """Run FastSAM segmentation — lightweight YOLO-based segment everything."""
    model = FastSAMModel('FastSAM-s.pt')
    h, w = image.shape[:2]
    total_pixels = h * w
    
    # Write temp file for FastSAM (it expects a path)
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        cv2.imwrite(f.name, image)
        tmp_path = f.name
    
    try:
        results = model(tmp_path, device=0, conf=conf, iou=iou,
                        retina_masks=True, imgsz=1024, verbose=False)
    finally:
        os.unlink(tmp_path)
    
    masks_data = results[0].masks
    if masks_data is None:
        return {"count": 0, "regions": []}
    
    masks = masks_data.data.cpu().numpy()
    areas = masks.sum(axis=(1, 2))
    order = np.argsort(-areas)
    
    # Build region map
    region_map = np.zeros((h, w), dtype=np.int32)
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
        if area_pct < 0.3:
            continue
        
        region_id = rank + 1
        region_map[mask_bool] = region_id
        
        region_pixels = image[mask_bool]
        mean_bgr = region_pixels.mean(axis=0)
        ys, xs = np.where(mask_bool)
        
        # Shape classification
        height_span = ys.max() - ys.min()
        width_span = xs.max() - xs.min()
        shape_ratio = height_span / max(1, width_span)
        shape = "tall" if shape_ratio > 1.5 else "wide" if shape_ratio < 0.67 else "square"
        
        regions.append({
            "id": region_id,
            "area_pct": round(area_pct, 1),
            "position": {
                "cx": int((xs.min() + xs.max()) // 2),
                "cy": int((ys.min() + ys.max()) // 2),
            },
            "brightness": round(float(mean_bgr.mean()), 0),
            "mean_color_bgr": [int(c) for c in mean_bgr],
            "shape": shape,
            "shape_ratio": round(shape_ratio, 2),
        })
    
    # Generate ASCII region map
    ascii_map = _render_segment_ascii(region_map, regions, w, h)
    
    return {
        "count": len(regions),
        "regions": regions,
        "ascii_map": ascii_map,
    }


def _render_segment_ascii(region_map: np.ndarray, regions: list, img_w: int, img_h: int, width: int = 70) -> str:
    """Render segmentation as ASCII region map."""
    target_h = max(int(width * (img_h / img_w) * 0.5), 10)
    small = cv2.resize(region_map.astype(np.float32), (width, target_h),
                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
    
    id_to_char = {0: '.'}
    for i, r in enumerate(regions[:52]):
        id_to_char[r['id']] = chr(65 + i) if i < 26 else chr(97 + i - 26)
    
    lines = []
    lines.append("+" + "-" * width + "+")
    for row in small:
        line = "|"
        for val in row:
            line += id_to_char.get(int(val), '?')
        line += "|"
        lines.append(line)
    lines.append("+" + "-" * width + "+")
    
    # Legend
    for r in regions[:15]:
        char = id_to_char.get(r['id'], '?')
        bx = r['position']['cx'] / img_w * 100
        by = r['position']['cy'] / img_h * 100
        pos = _describe_pos(bx, by)
        lines.append(f"  [{char}] {r['area_pct']:5.1f}%  {pos:12s}  {r['shape']:6s}  bri:{r['brightness']:.0f}")
    
    return "\n".join(lines)


def _describe_pos(bx, by):
    v = "top" if by < 33 else "mid" if by < 66 else "bot"
    h = "left" if bx < 33 else "center" if bx < 66 else "right"
    return f"{v}-{h}"


def analyze_description(image_path: str, model=None, processor=None, task: str = "more_detailed") -> str:
    """Generate textual description using Florence-2."""
    try:
        from PIL import Image as PILImage
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor as AutoProc
    except ImportError:
        return "(Florence unavailable — install transformers, torch, pillow)"
    
    # Only use MORE_DETAILED — it's where mood language appears
    # Caption and detailed are progressively less useful versions
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if model is None or processor is None:
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/Florence-2-large",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            trust_remote_code=True
        ).to(device)
        processor = AutoProc.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
    
    image = PILImage.open(image_path).convert("RGB")
    task_prompt = "<MORE_DETAILED_CAPTION>"
    
    inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(
        device, torch.float16 if device == "cuda" else torch.float32
    )
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, num_beams=3, do_sample=False)
    
    return processor.decode(outputs[0], skip_special_tokens=True)


def extract_mood_from_text(text: str) -> dict:
    """Extract mood-implying language from Florence's unprimed description.
    
    Florence leaks genuine mood perception through its word choices
    when just describing what it sees — more honest than asking directly.
    """
    if isinstance(text, dict):
        text = text.get("more_detailed_caption", str(text))
    
    mood_categories = {
        "dark": ["somber", "desolate", "dark", "gloomy", "eerie", "ominous", 
                 "sinister", "bleak", "grim", "haunting", "unsettling"],
        "tense": ["tense", "intense", "action-packed", "suspenseful", "dramatic"],
        "serene": ["peaceful", "serene", "tranquil", "calm", "quiet"],
        "warm": ["warm", "cozy", "inviting", "intimate", "romantic"],
        "mysterious": ["mysterious", "enigmatic", "foggy", "hazy", "dreamlike"],
        "vibrant": ["vibrant", "vivid", "colorful", "cheerful", "joyful", "energetic"],
    }
    
    text_lower = text.lower()
    found = {}
    for category, words in mood_categories.items():
        matches = [w for w in words if w in text_lower]
        if matches:
            found[category] = matches
    
    # Also extract any explicit "mood of the image is X" statements
    import re
    mood_match = re.search(r'mood of the \w+ is (.+?)(?:\.|$)', text_lower)
    explicit_mood = mood_match.group(1).strip() if mood_match else None
    
    return {
        "detected_categories": list(found.keys()),
        "matched_words": found,
        "explicit_mood_statement": explicit_mood,
    }


def generate_summary(data: dict) -> str:
    """Generate a plain-text compositional reading from structured data."""
    parts = []
    
    # Dimensions
    dim = data["dimensions"]
    if dim["aspect_ratio"] > 1.6:
        parts.append(f"Wide frame ({dim['width']}×{dim['height']}, {dim['aspect_ratio']}:1)")
    elif dim["aspect_ratio"] < 0.7:
        parts.append(f"Tall frame ({dim['width']}×{dim['height']}, {dim['aspect_ratio']}:1)")
    else:
        parts.append(f"Frame {dim['width']}×{dim['height']}, {dim['aspect_ratio']}:1")
    
    # Objects summary
    objs = data["objects"]
    if objs:
        # Group by label
        label_counts = {}
        largest = None
        for o in objs:
            label_counts[o["label"]] = label_counts.get(o["label"], 0) + 1
            if largest is None or o["size_pct"] > largest["size_pct"]:
                largest = o
        
        obj_summary = ", ".join(f"{count}×{label}" for label, count in sorted(label_counts.items(), key=lambda x: -x[1]))
        parts.append(f"Objects: {obj_summary}")
        
        if largest:
            size_desc = f"{largest['size_pct']*100:.0f}% of frame" if largest['size_pct'] > 0.01 else f"tiny ({largest['size_pct']*100:.1f}% of frame)"
            parts.append(f"Largest element: {largest['label']} at {largest['thirds']}, {size_desc}")
    else:
        parts.append("No dominant subjects detected — texture/environment frame")
    
    # Visual weight
    vw = data["visual_weight"]
    weight_parts = []
    if vw["heaviness"] != "balanced":
        weight_parts.append(vw["heaviness"])
    if vw["lean"] != "centered":
        weight_parts.append(f"leaning {vw['lean']}")
    com = vw["center_of_mass"]
    if weight_parts:
        parts.append(f"Weight: {'; '.join(weight_parts)}. Center of mass at ({com['normalized_x']:.0%} ×, {com['normalized_y']:.0%} ↓)")
    
    # Luminance
    lum = data["luminance"]
    thirds = lum["thirds"]
    top_b = thirds["top"]
    bot_b = thirds["bottom"]
    left_b = thirds["left"]
    right_b = thirds["right"]
    
    light_parts = []
    if top_b > bot_b * 1.5:
        light_parts.append("light pools above")
    elif bot_b > top_b * 1.5:
        light_parts.append("light collects below")
    if left_b > right_b * 1.5:
        light_parts.append("brighter on left")
    elif right_b > left_b * 1.5:
        light_parts.append("brighter on right")
    
    dist = lum["distribution"]
    if dist["dark_pct"] > 0.6:
        light_parts.append(f"predominantly dark ({dist['dark_pct']*100:.0f}% shadow)")
    elif dist["light_pct"] > 0.4:
        light_parts.append(f"bright ({dist['light_pct']*100:.0f}% highlights)")
    
    if light_parts:
        parts.append("Light: " + ", ".join(light_parts))
    parts.append(f"Contrast: {lum['contrast']:.3f}")
    
    # Color
    colors = data["colors"]
    top_color = colors["dominant"][0]
    parts.append(f"Palette: {colors['temperature']}, dominant {top_color['hex']} ({top_color['pct']*100:.0f}%)")
    
    # Saliency
    sal = data["saliency"]
    peaks = sal["peak_regions"]
    if peaks:
        top_peak = peaks[0]
        # Determine where the peak is
        h_img, w_img = data["dimensions"]["height"], data["dimensions"]["width"]
        px = "left" if top_peak["x"] < w_img/3 else ("right" if top_peak["x"] > 2*w_img/3 else "center")
        py = "upper" if top_peak["y"] < h_img/3 else ("lower" if top_peak["y"] > 2*h_img/3 else "middle")
        parts.append(f"Attention peak: {py}-{py} at {top_peak['x']},{top_peak['y']} (strength {top_peak['strength']:.3f})")
        if len(peaks) > 1:
            parts.append(f"{len(peaks)} distinct attention regions")
    
    # Emotional reading (based on compositional patterns)
    reading_parts = []
    
    # Size + position reading
    if objs:
        if largest and largest["size_pct"] < 0.05:
            reading_parts.append("subject dwarfed by environment")
        elif largest and largest["size_pct"] > 0.4:
            reading_parts.append("subject dominates frame")
    
    # Vertical weight reading
    vdist = vw["vertical_distribution"]
    if vdist["top"] > 0.5:
        reading_parts.append("top-heavy → ascending, light, escaping")
    elif vdist["bottom"] > 0.5:
        reading_parts.append("bottom-heavy → grounded, weighted, anchored")
    
    # Light-dark reading
    if dist["dark_pct"] > 0.5 and colors["temperature"] == "cool":
        reading_parts.append("cool darkness → quiet/introverted/melancholy")
    elif dist["dark_pct"] > 0.5 and colors["temperature"] == "warm":
        reading_parts.append("warm darkness → intimate/enclosed/safe")
    elif dist["light_pct"] > 0.3:
        reading_parts.append("bright → exposure/openness/hope")
    
    # Asymmetry reading
    hdist = vw["horizontal_distribution"]
    if abs(hdist["left"] - hdist["right"]) > 0.2:
        reading_parts.append("strong asymmetry → dynamic/off-balance")
    
    if reading_parts:
        parts.append("READS AS: " + "; ".join(reading_parts))
    
    # Florence description
    if "description" in data:
        parts.append(f"\nDESCRIPTION: {data['description']}")
    
    # Florence mood extraction
    if "florence_mood" in data:
        fm = data["florence_mood"]
        if fm.get("explicit_mood_statement"):
            parts.append(f"FLORENCE MOOD: {fm['explicit_mood_statement']}")
        if fm.get("detected_categories"):
            parts.append(f"MOOD SIGNALS: {', '.join(fm['detected_categories'])}")
    
    # Segmentation
    if "segments" in data and data["segments"]["count"] > 0:
        segs = data["segments"]
        parts.append(f"\nSEGMENTS: {segs['count']} regions")
        parts.append(segs['ascii_map'])
    
    # VizWiz Q&A
    if "vizwiz" in data and "qa" in data.get("vizwiz", {}):
        vw = data["vizwiz"]
        parts.append(f"\nVIZWIZ:")
        for q, a in vw["qa"].items():
            if a and a not in ("unanswerable", "english"):
                parts.append(f"  {q} → {a}")
    
    # Florence phrase grounding (semantic spatial map)
    if "phrase_grounding" in data and data["phrase_grounding"]:
        parts.append(f"\nPHRASE GROUNDING (Florence names → positions):")
        # Deduplicate labels (keep largest instance)
        seen_labels = {}
        for r in data["phrase_grounding"]:
            key = r["label"].lower()
            area = r["width_pct"] * r["height_pct"]
            if key not in seen_labels or area > seen_labels[key]["area"]:
                seen_labels[key] = {"region": r, "area": area}
        
        for key, info in sorted(seen_labels.items(), key=lambda x: -x[1]["area"]):
            r = info["region"]
            parts.append(f"  {r['label']}: {r['width_pct']}%×{r['height_pct']}% at {r['position']}")
    
    return "\n".join(parts)


def analyze_vizwiz(image_path: str, spatial_data: dict = None) -> dict:
    """Ask VizWiz-finetuned Florence-2 directed questions about an image.
    
    Auto-generates questions based on what the pipeline already detected.
    Returns short answers that capture tone, intent, and relationships.
    """
    import torch as _torch
    from transformers import AutoModelForCausalLM as _AM, AutoProcessor as _AP, AutoConfig as _AC
    
    model_path = Path(__file__).parent / "models" / "florence2-vizwiz"
    if not model_path.exists():
        return {"error": "VizWiz model not found. Download with: huggingface-cli download Zagarsuren/florence2-finetuned-vizwiz"}
    
    device = "cuda" if _torch.cuda.is_available() else "cpu"
    config = _AC.from_pretrained(str(model_path), trust_remote_code=True)
    model = _AM.from_pretrained(
        str(model_path), config=config, trust_remote_code=True,
        torch_dtype=_torch.float16 if device == "cuda" else _torch.float32,
    ).to(device)
    processor = _AP.from_pretrained(str(model_path), trust_remote_code=True)
    
    # Final question set (v3, tested across 10 frames):
    # - Scene description: terse cross-check against Florence
    # - People detection: binary verification
    # - Together/alone: distinguishes group scenes from isolated figures
    # - Location: very reliable spatial fact
    # NO energy/emotional questions — all default to safe/neutral answers
    questions = [
        "Describe the scene.",
        "Are there people in this image?",
        "Is this indoors or outdoors?",
    ]
    
    # Context-aware questions based on what YOLO/segmentation found
    if spatial_data:
        objs = spatial_data.get("objects", [])
        labels = [o["label"] for o in objs]
        segments = spatial_data.get("segments", {})
        seg_count = segments.get("count", 0) if segments else 0
        
        # If we found people, ask relational question
        if "person" in labels or any("person" in o.get("label", "") for o in objs):
            questions.append("Are these people together or alone?")
        
        # Animal detection
        animal_labels = {"dog", "cat", "horse", "bird", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
        if any(l in labels for l in animal_labels):
            questions.append("What is the animal doing?")
    
    # Deduplicate while preserving order
    seen = set()
    questions = [q for q in questions if q not in seen and not seen.add(q)]
    
    img = Image.open(image_path).convert("RGB")
    answers = {}
    
    for q in questions:
        inputs = processor(text=q, images=img, return_tensors="pt").to(
            device, _torch.float16 if device == "cuda" else _torch.float32
        )
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=64,
            num_beams=3,
            do_sample=False,
        )
        answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        answers[q] = answer
    
    # Extract tone/mood from Florence language, not VizWiz labels
    return {
        "model": "florence2-vizwiz",
        "qa": answers,
    }


def analyze_phrase_grounding(image_path: str, model, processor, caption: str = None) -> list[dict]:
    """Map each phrase in Florence's caption to bounding box coordinates.
    
    This is the semantic spatial channel — Florence names what it sees AND 
    tells you where it is. Replaces FastSAM unlabeled regions for spatial reasoning.
    """
    try:
        from PIL import Image as PILImage
        import torch
    except ImportError:
        return []
    
    if not caption:
        return []
    
    img = PILImage.open(image_path).convert("RGB")
    img_w, img_h = img.size
    device = next(model.parameters()).device
    
    prompt = "<CAPTION_TO_PHRASE_GROUNDING>" + caption
    inputs = processor(text=prompt, images=img, return_tensors="pt").to(
        device, torch.float16 if device.type == "cuda" else torch.float32
    )
    
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False
        )
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(generated_text, task="<CAPTION_TO_PHRASE_GROUNDING>", 
                                                 image_size=(img_w, img_h))
    
    grounding_data = list(parsed.values())[0]
    regions = []
    
    for label, bbox in zip(grounding_data.get('labels', []), grounding_data.get('bboxes', [])):
        x1, y1, x2, y2 = bbox
        w_pct = (x2 - x1) / img_w * 100
        h_pct = (y2 - y1) / img_h * 100
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        pos_x = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
        pos_y = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "mid")
        
        regions.append({
            "label": label,
            "bbox": [round(v) for v in bbox],
            "width_pct": round(w_pct, 1),
            "height_pct": round(h_pct, 1),
            "position": f"{pos_y}-{pos_x}",
            "centroid": {"x": round(cx, 3), "y": round(cy, 3)},
        })
    
    return regions


def analyze_florence_od(image_path: str, model, processor) -> list[dict]:
    """Florence's built-in object detection — cross-check against YOLO."""
    try:
        from PIL import Image as PILImage
        import torch
    except ImportError:
        return []
    
    img = PILImage.open(image_path).convert("RGB")
    img_w, img_h = img.size
    device = next(model.parameters()).device
    
    prompt = "<OD>"
    inputs = processor(text=prompt, images=img, return_tensors="pt").to(
        device, torch.float16 if device.type == "cuda" else torch.float32
    )
    
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False
        )
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(generated_text, task="<OD>", 
                                                 image_size=(img_w, img_h))
    
    od_data = list(parsed.values())[0]
    objects = []
    
    for label, bbox in zip(od_data.get('labels', []), od_data.get('bboxes', [])):
        x1, y1, x2, y2 = bbox
        w_pct = (x2 - x1) / img_w * 100
        h_pct = (y2 - y1) / img_h * 100
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        pos_x = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
        pos_y = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "mid")
        
        objects.append({
            "label": label,
            "bbox": [round(v) for v in bbox],
            "width_pct": round(w_pct, 1),
            "height_pct": round(h_pct, 1),
            "position": f"{pos_y}-{pos_x}",
            "centroid": {"x": round(cx, 3), "y": round(cy, 3)},
        })
    
    return objects


def analyze_edges(image: np.ndarray) -> dict:
    """Measure sharp edges vs smooth gradients. Smooth:sharp ratio is key for style characterization."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Gradient magnitude
    grad_x = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # Smooth = pixels with very low gradient (< 5)
    smooth_pct = round(float((grad_mag < 5).sum()) / grad_mag.size * 100, 1)
    # Sharp = pixels with high gradient (> 50)
    sharp_pct = round(float((grad_mag > 50).sum()) / grad_mag.size * 100, 2)
    # Smooth:Sharp ratio (zengodraw originals ~7.9:1)
    ratio = round(smooth_pct / (sharp_pct + 0.01), 1)
    
    # Canny edge density
    edges = cv2.Canny(gray, 50, 150)
    edge_pct = round(float(edges.sum() / 255) / edges.size * 100, 2)
    
    return {
        "sharp_edges_pct": sharp_pct,
        "smooth_gradient_pct": smooth_pct,
        "smooth_sharp_ratio": ratio,
        "canny_edge_pct": edge_pct,
    }


# ── Style Matching (zengodraw profile) ──────────────────────────────────────

ZENGODRAW_PROFILE = {
    "smooth_sharp_ratio": {"target": 7.9, "min": 6.0},
    "saturation_mean": {"target": 0.37, "min": 0.30, "max": 0.45},
    "value_mean": {"target": 0.46, "min": 0.35, "max": 0.55},
    "highlights_pct": {"target": 0.7, "max": 3.0},
    "sharp_edges_pct": {"target": 3.2, "max": 8.0},
}

def compute_style_match(result: dict) -> dict:
    """Score how well an image matches the zengodraw style profile. 0-100."""
    scores = []
    
    edges = result.get("edges", {})
    colors = result.get("colors", {})
    luminance = result.get("luminance", {})
    
    # Smooth:Sharp ratio (most important — weighted 2x)
    ratio = edges.get("smooth_sharp_ratio", 0)
    tgt = ZENGODRAW_PROFILE["smooth_sharp_ratio"]["target"]
    mn = ZENGODRAW_PROFILE["smooth_sharp_ratio"]["min"]
    if ratio >= tgt: s = 100
    elif ratio >= mn: s = 50 + 50 * (ratio - mn) / (tgt - mn)
    else: s = max(0, 50 * ratio / mn)
    scores.extend([s, s])
    
    # Saturation
    sat = colors.get("avg_brightness", 0)  # fallback; overridden below
    sat_data = result.get("color_hsv", {})
    sat = sat_data.get("saturation_mean", colors.get("avg_brightness", 0))
    st = ZENGODRAW_PROFILE["saturation_mean"]["target"]
    smin = ZENGODRAW_PROFILE["saturation_mean"]["min"]
    smax = ZENGODRAW_PROFILE["saturation_mean"]["max"]
    if smin <= sat <= smax: s = 100 - 20 * abs(sat - st) / (smax - smin)
    elif sat < smin: s = max(0, 50 * sat / smin)
    else: s = max(0, 50 * (1 - (sat - smax) / smax))
    scores.append(s)
    
    # Value
    val = colors.get("avg_brightness", 0)
    vt = ZENGODRAW_PROFILE["value_mean"]["target"]
    vmin = ZENGODRAW_PROFILE["value_mean"]["min"]
    vmax = ZENGODRAW_PROFILE["value_mean"]["max"]
    if vmin <= val <= vmax: s = 100 - 20 * abs(val - vt) / (vmax - vmin)
    elif val < vmin: s = max(0, 50 * val / vmin)
    else: s = max(0, 50 * (1 - (val - vmax) / (1.0 - vmax)))
    scores.append(s)
    
    # Highlights
    hl = luminance.get("distribution", {}).get("light_pct", 0) * 100
    hl_max = ZENGODRAW_PROFILE["highlights_pct"]["max"]
    hl_tgt = ZENGODRAW_PROFILE["highlights_pct"]["target"]
    if hl <= hl_max: s = 100 - 30 * abs(hl - hl_tgt) / hl_max
    else: s = max(0, 50 * (1 - (hl - hl_max) / 20))
    scores.append(s)
    
    # Sharp edges
    se = edges.get("sharp_edges_pct", 99)
    se_max = ZENGODRAW_PROFILE["sharp_edges_pct"]["max"]
    se_tgt = ZENGODRAW_PROFILE["sharp_edges_pct"]["target"]
    if se <= se_max: s = 100 - 30 * abs(se - se_tgt) / se_max
    else: s = max(0, 50 * (1 - (se - se_max) / 20))
    scores.append(s)
    
    overall = round(sum(scores) / len(scores), 1)
    return {
        "score": overall,
        "grade": "A" if overall >= 80 else "B" if overall >= 65 else "C" if overall >= 50 else "D",
        "smooth_sharp": round(scores[0], 1),
        "saturation": round(scores[2], 1),
        "value": round(scores[3], 1),
        "highlights": round(scores[4], 1),
        "edge_quality": round(scores[5], 1),
    }


def compute_quality_flags(result: dict) -> list[str]:
    """Detect common image quality issues."""
    flags = []
    colors = result.get("colors", {})
    luminance = result.get("luminance", {})
    edges = result.get("edges", {})
    dims = result.get("dimensions", {})
    
    w, h = dims.get("width", 0), dims.get("height", 0)
    if w < 512 or h < 512: flags.append("low_resolution")
    if w * h > 4096 * 4096: flags.append("very_large")
    
    val = colors.get("avg_brightness", 0.5)
    if val > 0.75: flags.append("overexposed")
    elif val < 0.25: flags.append("underexposed")
    
    contrast = luminance.get("contrast", 0.5)
    if contrast < 0.1: flags.append("low_contrast")
    
    light_pct = luminance.get("distribution", {}).get("light_pct", 0)
    if light_pct > 0.40: flags.append("highlight_blowout")
    
    dark_pct = luminance.get("distribution", {}).get("dark_pct", 0)
    if dark_pct > 0.50: flags.append("heavy_shadows")
    
    ratio = edges.get("smooth_sharp_ratio", 5)
    if ratio < 2: flags.append("excessively_sharp")
    
    # OCR text (if Florence description ran)
    for vqa in result.get("vizwiz", {}).get("answers", []):
        q = vqa.get("question", "").lower()
        a = vqa.get("answer", "")
        if "text" in q and a and a.lower() not in ("none", "no", "no text"):
            flags.append(f"text_detected: {a[:50]}")
    
    return flags


def analyze_frame(image_path: str, yolo_model=None, florence_model=None, florence_processor=None, include_summary: bool = True, include_description: bool = False, include_segments: bool = True, include_vizwiz: bool = False) -> dict:
    """Full composition analysis of a single frame."""
    image = cv2.imread(image_path)
    if image is None:
        return {"error": f"Could not load image: {image_path}"}
    
    h, w = image.shape[:2]
    
    result = {
        "source": str(image_path),
        "dimensions": {"width": w, "height": h, "aspect_ratio": round(w / h, 3)},
        "objects": analyze_objects(image, yolo_model),
        "colors": analyze_colors(image),
        "luminance": analyze_luminance(image),
        "edges": analyze_edges(image),
        "saliency": analyze_saliency(image),
        "visual_weight": compute_weight_distribution(image),
    }
    
    # Style matching and quality flags
    result["style_match"] = compute_style_match(result)
    result["quality_flags"] = compute_quality_flags(result)
    
    if include_description:
        print(f"  Running Florence...", file=sys.stderr)
        result["description"] = analyze_description(image_path, florence_model, florence_processor)
        # Extract mood signal from Florence's language (unprimed, honest)
        result["florence_mood"] = extract_mood_from_text(result["description"])
        # Phrase grounding — maps each phrase in the description to bounding boxes
        result["phrase_grounding"] = analyze_phrase_grounding(
            image_path, florence_model, florence_processor,
            caption=result["description"] if isinstance(result["description"], str) else None
        )
        # Object detection from Florence (cross-check against YOLO)
        result["florence_od"] = analyze_florence_od(image_path, florence_model, florence_processor)
    
    # FastSAM segmentation
    if include_segments:
        print(f"  Running FastSAM...", file=sys.stderr)
        result["segments"] = analyze_segments(image)
    
    # VizWiz directed Q&A
    if include_vizwiz:
        print(f"  Running VizWiz Q&A...", file=sys.stderr)
        result["vizwiz"] = analyze_vizwiz(image_path, spatial_data=result)
    
    if include_summary:
        result["summary"] = generate_summary(result)
    
    return result


def check_vram(min_mb=2000, auto_clear=False):
    """Check available VRAM. If auto_clear, attempt to free GPU cache first."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("No CUDA GPU detected — running CPU only.", file=sys.stderr)
            return True
        
        if auto_clear:
            # Try to free any cached memory from previous PyTorch operations
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            print("Cleared GPU cache.", file=sys.stderr)
        
        total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        allocated = torch.cuda.memory_allocated(0) / (1024**2)
        reserved = torch.cuda.memory_reserved(0) / (1024**2)
        free = total - reserved
        
        print(f"VRAM: {free:.0f}MB free / {total:.0f}MB total ({allocated:.0f}MB allocated, {reserved:.0f}MB reserved)", file=sys.stderr)
        
        if free < min_mb:
            print(f"⚠ Only {free:.0f}MB free — need at least {min_mb}MB for Florence-2.", file=sys.stderr)
            if not auto_clear:
                print("Tip: rerun with --auto-clear-vram to attempt cache cleanup.", file=sys.stderr)
                print("Or shut down ComfyUI / other GPU processes to free VRAM.", file=sys.stderr)
            return False
        return True
    except Exception as e:
        print(f"VRAM check failed: {e}", file=sys.stderr)
        return True  # proceed anyway


def main():
    parser = argparse.ArgumentParser(description="Visual Composition Analyzer")
    parser.add_argument("input", help="Image file or directory")
    parser.add_argument("--output", "-o", help="Output JSON file")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model (default: yolo11n.pt)")
    parser.add_argument("--no-objects", action="store_true", help="Skip object detection")
    parser.add_argument("--no-segment", action="store_true", help="Skip FastSAM segmentation")
    parser.add_argument("--segment", action="store_true", help="Force FastSAM segmentation (on by default)")
    parser.add_argument("--compact", action="store_true", help="Compact output (no color hex details)")
    parser.add_argument("--describe", "-d", action="store_true", help="Include Florence-2 textual description")
    parser.add_argument("--vizwiz", "-v", action="store_true", help="Include VizWiz directed Q&A (tone, mood, relationships)")
    parser.add_argument("--auto-clear-vram", action="store_true", help="Automatically clear GPU cache before running")
    args = parser.parse_args()
    
    # VRAM check
    check_vram(min_mb=2000, auto_clear=args.auto_clear_vram)
    
    input_path = Path(args.input)
    
    if not input_path.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)
    
    # Load YOLO once
    model = None if args.no_objects else YOLO(args.model)
    
    # Load Florence once if needed
    florence_model = None
    florence_processor = None
    if args.describe:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor as AutoProc
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading Florence-2 on {device}...", file=sys.stderr)
            florence_model = AutoModelForCausalLM.from_pretrained(
                "microsoft/Florence-2-large",
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                trust_remote_code=True
            ).to(device)
            florence_processor = AutoProc.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
            print("Florence-2 loaded.", file=sys.stderr)
        except Exception as e:
            print(f"Warning: Florence unavailable: {e}", file=sys.stderr)
            args.describe = False
    
    if input_path.is_file():
        result = analyze_frame(str(input_path), model, florence_model, florence_processor, include_description=args.describe, include_segments=not args.no_segment, include_vizwiz=args.vizwiz)
        results = [result]
    elif input_path.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        files = sorted(f for f in input_path.rglob("*") if f.suffix.lower() in extensions)
        results = []
        for i, f in enumerate(files):
            rel = f.relative_to(input_path)
            print(f"  [{i+1}/{len(files)}] {rel}", file=sys.stderr)
            result = analyze_frame(str(f), model, florence_model, florence_processor, include_description=args.describe, include_segments=not args.no_segment, include_vizwiz=args.vizwiz)
            result["relative_path"] = str(rel)
            results.append(result)
    else:
        print(f"Error: {args.input} is not a file or directory", file=sys.stderr)
        sys.exit(1)
    
    output_data = results if len(results) > 1 else results[0]
    output = json.dumps(output_data, indent=2)
    
    if args.output:
        Path(args.output).write_text(output)
        print(f"Written to {args.output}", file=sys.stderr)
    
    # Always print summaries to stdout
    if isinstance(output_data, list):
        for r in output_data:
            if "summary" in r:
                print(f"\n{'='*60}")
                print(f"{r['source']}")
                print(f"{'='*60}")
                print(r["summary"])
    else:
        if "summary" in output_data:
            print(output_data["summary"])
    
    if not args.output:
        # Also print full JSON to stderr so it's available but not the primary output
        import sys as _sys
        _sys.stderr.write("\n" + output + "\n")


if __name__ == "__main__":
    main()
