#!/usr/bin/env python3
"""
Color-Hold Outline Pipeline
============================
Extracts color-hold outlines from illustration/cartoon images.

Combines Lineart (realistic) + PidiNet edge detectors via geometric mean
("agree" masking), then applies adaptive color-hold compositing:
- Saturated pixels → more luminance drop (hue carries them)
- Desaturated pixels → more saturation boost (avoid grey outlines)

Usage:
  python3 color_hold.py <input> [output]
  python3 color_hold.py --batch <input_dir> [--output-dir <dir>]

Options:
  --scale <float>      Upscale factor before detection (default: 2.0)
  --agree-boost <float>  Multiplier for agree mask (default: 2.5)
  --l-drop <float>     Max luminance drop for saturated pixels (default: 40)
  --s-boost <float>    Max saturation boost for grey pixels (default: 80)
  --save-masks         Save intermediate masks
  --no-hr              Skip 2x upscale (faster, lower quality)

Requires: controlnet_aux, torch, opencv, numpy (Florence venv)
"""

import argparse
import sys
import os
import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from controlnet_aux import LineartDetector, PidiNetDetector

# --- Edge Detection ---

def get_lineart_mask(img_np: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Run Lineart (realistic) detector, return float mask [H, W] 0-1."""
    h, w = img_np.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))
    
    if scale > 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    
    detector = LineartDetector.from_pretrained('lllyasviel/Annotators')
    result = detector(pil)
    result_np = cv2.resize(np.array(result), (w, h))
    mask = cv2.cvtColor(result_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
    return mask


def get_pidinet_mask(img_np: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Run PidiNet detector, return float mask [H, W] 0-1."""
    h, w = img_np.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))
    
    if scale > 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    
    detector = PidiNetDetector.from_pretrained('lllyasviel/Annotators')
    result = detector(pil)
    result_np = cv2.resize(np.array(result), (w, h))
    mask = cv2.cvtColor(result_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
    return mask


def agree_mask(mask_a: np.ndarray, mask_b: np.ndarray, boost: float = 2.5) -> np.ndarray:
    """Geometric mean of two masks — only where both agree."""
    combined = np.sqrt(mask_a * mask_b)
    return np.clip(combined * boost, 0, 1)


# --- Color-Hold Compositing ---

def apply_color_hold(img_np: np.ndarray, mask: np.ndarray,
                     l_drop_max: float = 40, s_boost_max: float = 80) -> np.ndarray:
    """
    Apply adaptive color-hold outlines.
    
    - Saturated pixels: more L drop (hue carries the outline)
    - Desaturated pixels: more S boost (avoid grey outlines)
    """
    hsv = cv2.cvtColor(img_np, cv2.COLOR_BGR2HSV).astype(np.float32)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    S_norm = S / 255.0  # 0 = grey, 1 = fully saturated
    
    l_drop = l_drop_max * S_norm           # grey gets 0 drop, saturated gets full
    s_boost = s_boost_max * (1 - S_norm)   # grey gets full boost, saturated gets 0
    
    hsv_mod = hsv.copy()
    hsv_mod[:, :, 2] = np.clip(V - l_drop * mask, 0, 255)
    hsv_mod[:, :, 1] = np.clip(S + s_boost * mask, 0, 255)
    
    return cv2.cvtColor(hsv_mod.astype(np.uint8), cv2.COLOR_HSV2BGR)


# --- Main Pipeline ---

def process_image(input_path: str, output_path: str = None,
                  scale: float = 2.0, agree_boost: float = 2.5,
                  l_drop: float = 40, s_boost: float = 80,
                  save_masks: bool = False, masks_dir: str = None) -> str:
    """Process a single image. Returns output path."""
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Couldn't read {input_path}")
    
    h, w = img.shape[:2]
    stem = os.path.splitext(os.path.basename(input_path))[0]
    
    if output_path is None:
        output_path = os.path.join(os.path.dirname(input_path), f"{stem}_colorhold.png")
    
    # Detect edges
    print(f"  Detecting edges ({w}x{h}, scale={scale}x)...", file=sys.stderr)
    lr_mask = get_lineart_mask(img, scale=scale)
    pd_mask = get_pidinet_mask(img, scale=scale)
    mask = agree_mask(lr_mask, pd_mask, boost=agree_boost)
    
    # Apply color-hold
    print(f"  Applying color-hold (L-{l_drop}, S+{s_boost})...", file=sys.stderr)
    result = apply_color_hold(img, mask, l_drop_max=l_drop, s_boost_max=s_boost)
    
    # Save
    cv2.imwrite(output_path, result)
    
    # Save masks if requested
    if save_masks and masks_dir:
        os.makedirs(masks_dir, exist_ok=True)
        cv2.imwrite(os.path.join(masks_dir, f"{stem}_lineart.png"), (lr_mask * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(masks_dir, f"{stem}_pidinet.png"), (pd_mask * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(masks_dir, f"{stem}_agree.png"), (mask * 255).astype(np.uint8))
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Color-Hold Outline Pipeline")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("output", nargs="?", help="Output path/dir")
    parser.add_argument("--batch", action="store_true", help="Process directory of images")
    parser.add_argument("--scale", type=float, default=2.0, help="Upscale factor (default: 2.0)")
    parser.add_argument("--agree-boost", type=float, default=2.5, help="Agree mask multiplier (default: 2.5)")
    parser.add_argument("--l-drop", type=float, default=40, help="Max luminance drop (default: 40)")
    parser.add_argument("--s-boost", type=float, default=80, help="Max saturation boost (default: 80)")
    parser.add_argument("--save-masks", action="store_true", help="Save intermediate masks")
    parser.add_argument("--no-hr", action="store_true", help="Skip upscale (faster)")
    parser.add_argument("--output-dir", help="Output directory for batch mode")
    parser.add_argument("--masks-dir", help="Directory for mask output")
    args = parser.parse_args()
    
    scale = 1.0 if args.no_hr else args.scale
    
    if args.batch:
        input_dir = args.input
        output_dir = args.output_dir or os.path.join(input_dir, "colorhold_output")
        masks_dir = args.masks_dir or os.path.join(output_dir, "masks")
        os.makedirs(output_dir, exist_ok=True)
        
        extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
        files = sorted(f for f in os.listdir(input_dir)
                       if os.path.splitext(f)[1].lower() in extensions)
        
        if not files:
            print(f"No images found in {input_dir}")
            sys.exit(1)
        
        print(f"Processing {len(files)} images → {output_dir}")
        for i, f in enumerate(files, 1):
            input_path = os.path.join(input_dir, f)
            stem = os.path.splitext(f)[0]
            output_path = os.path.join(output_dir, f"{stem}_colorhold.png")
            
            try:
                result = process_image(
                    input_path, output_path,
                    scale=scale, agree_boost=args.agree_boost,
                    l_drop=args.l_drop, s_boost=args.s_boost,
                    save_masks=args.save_masks, masks_dir=masks_dir
                )
                print(f"  [{i}/{len(files)}] {f} → {os.path.basename(result)}")
            except Exception as e:
                print(f"  [{i}/{len(files)}] {f} → ERROR: {e}")
        
        print(f"Done. {len(files)} images processed.")
    
    else:
        output = args.output or None
        result = process_image(
            args.input, output,
            scale=scale, agree_boost=args.agree_boost,
            l_drop=args.l_drop, s_boost=args.s_boost,
            save_masks=args.save_masks, masks_dir=args.masks_dir
        )
        print(f"Result saved to {result}")


if __name__ == "__main__":
    main()
