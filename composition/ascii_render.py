#!/usr/bin/env python3
"""Render images as ASCII spatial maps for LLM consumption."""

import argparse
import cv2
import numpy as np
import sys


# Characters from darkest to brightest
LUMINANCE_CHARS = " ░▒▓█"
COMPLEXITY_CHARS = " ·:+=*#@"
DEPTH_CHARS = " .:-=+*#%@"


def render_ascii(image_path: str, mode: str = "luminance", width: int = 60, height: int = None, invert: bool = False) -> str:
    """Render an image as an ASCII spatial map."""
    img = cv2.imread(image_path)
    if img is None:
        return f"Error: could not load {image_path}"
    
    h, w = img.shape[:2]
    
    # Calculate dimensions preserving aspect ratio
    if height is None:
        height = int(width * (h / w) * 0.5)  # 0.5 because chars are ~2x tall
    
    if mode == "luminance":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        chars = LUMINANCE_CHARS
    elif mode == "complexity":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Local variance as complexity measure
        mean = cv2.blur(gray, (5, 5))
        gray = np.sqrt(cv2.blur((gray - mean) ** 2, (5, 5)))
        gray = (gray / gray.max() * 255).astype(np.uint8)
        chars = COMPLEXITY_CHARS
    elif mode == "edges":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Adaptive Canny — use median-based thresholds
        median = np.median(gray)
        low = max(0, int(0.7 * median))
        high = min(255, int(1.3 * median))
        gray = cv2.Canny(gray, low, high)
        chars = " ░█"
    elif mode == "color_temp":
        # Warm (red) vs cool (blue) mapping
        b, g, r = cv2.split(img)
        # Warm-cool ratio: positive = warm, negative = cool
        diff = r.astype(np.float32) - b.astype(np.float32)
        # Normalize to 0-255
        diff = ((diff - diff.min()) / (diff.max() - diff.min() + 1e-8) * 255).astype(np.uint8)
        gray = diff
        chars = "❄°·≈~∞≈·°🔥"  # cool to warm
    elif mode == "saturation":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = hsv[:, :, 1]  # Saturation channel
        chars = " ·:+=*#@"
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        chars = LUMINANCE_CHARS
    
    # Resize to target dimensions
    interp = cv2.INTER_NEAREST if mode == "edges" else cv2.INTER_AREA
    resized = cv2.resize(gray, (width, height), interpolation=interp)
    
    # Map to characters
    n_chars = len(chars)
    if invert:
        indices = (n_chars - 1) - (resized.astype(float) / 255 * (n_chars - 1)).astype(int)
    else:
        indices = (resized.astype(float) / 255 * (n_chars - 1)).astype(int)
    
    indices = np.clip(indices, 0, n_chars - 1)
    
    # Build ASCII art
    lines = []
    # Top border
    lines.append("┌" + "─" * width + "┐")
    
    for row in indices:
        line = "│" + "".join(chars[i] for i in row) + "│"
        lines.append(line)
    
    # Bottom border
    lines.append("└" + "─" * width + "┘")
    
    return "\n".join(lines)


def render_multi(image_path: str, width: int = 60) -> str:
    """Render multiple channels side by side."""
    parts = []
    
    parts.append("═══ LUMINANCE (brightness) ═══")
    parts.append(render_ascii(image_path, "luminance", width))
    parts.append("")
    
    parts.append("═══ COMPLEXITY (visual density) ═══")
    parts.append(render_ascii(image_path, "complexity", width))
    parts.append("")
    
    parts.append("═══ EDGES (structure) ═══")
    parts.append(render_ascii(image_path, "edges", width))
    
    return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render image as ASCII spatial map")
    parser.add_argument("image", help="Path to image")
    parser.add_argument("-m", "--mode", default="luminance",
                       choices=["luminance", "complexity", "edges", "color_temp", "saturation", "multi"],
                       help="Render mode")
    parser.add_argument("-w", "--width", type=int, default=60, help="Output width in characters")
    parser.add_argument("--invert", action="store_true", help="Invert mapping")
    args = parser.parse_args()
    
    if args.mode == "multi":
        print(render_multi(args.image, args.width))
    else:
        print(render_ascii(args.image, args.mode, args.width, invert=args.invert))
