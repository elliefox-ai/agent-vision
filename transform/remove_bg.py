#!/usr/bin/env python3
"""Batch background removal using BiRefNet at native resolution on GPU."""

import argparse
import os
import sys
import time
import glob
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import transformers


# ── Foreground refinement (GPU-accelerated, from BiRefNet demo) ──────────────

def mean_blur(x, kernel_size):
    if kernel_size % 2 == 0:
        pad_l = kernel_size // 2 - 1
        pad_r = kernel_size // 2
        pad_t = kernel_size // 2 - 1
        pad_b = kernel_size // 2
    else:
        pad_l = pad_r = pad_t = pad_b = kernel_size // 2
    x_padded = torch.nn.functional.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='replicate')
    return torch.nn.functional.avg_pool2d(
        x_padded, kernel_size=(kernel_size, kernel_size), stride=1, count_include_pad=False
    )


def fb_blur_fusion_gpu(image, FG, B, alpha, r=90):
    to_f32 = lambda x: x.to(torch.float32) if x.dtype != torch.float32 else x
    image, FG, B, alpha = to_f32(image), to_f32(FG), to_f32(B), to_f32(alpha)
    blurred_alpha = mean_blur(alpha, kernel_size=r)
    blurred_FGA = mean_blur(FG * alpha, kernel_size=r)
    blurred_FG = blurred_FGA / (blurred_alpha + 1e-5)
    blurred_B1A = mean_blur(B * (1 - alpha), kernel_size=r)
    blurred_B = blurred_B1A / ((1 - blurred_alpha) + 1e-5)
    FG_out = blurred_FG + alpha * (image - alpha * blurred_FG - (1 - alpha) * blurred_B)
    return torch.clamp(FG_out, 0, 1), blurred_B


def refine_foreground(image_pil, mask_pil, r=90):
    """Refine foreground edges using blur-fusion estimation (GPU)."""
    if mask_pil.size != image_pil.size:
        mask_pil = mask_pil.resize(image_pil.size)

    image = transforms.functional.to_tensor(image_pil).float().cuda().unsqueeze(0)
    mask = transforms.functional.to_tensor(mask_pil).float().cuda().unsqueeze(0)

    FG, blur_B = fb_blur_fusion_gpu(image, image, image, mask, r=r)
    FG = fb_blur_fusion_gpu(image, FG, blur_B, mask, r=6)[0]

    FG = FG.squeeze().mul(255).to(torch.uint8)
    FG = FG.permute(1, 2, 0).contiguous().cpu().numpy()
    return Image.fromarray(np.ascontiguousarray(FG))


# ── Main pipeline ───────────────────────────────────────────────────────────

MODEL_ALIASES = {
    "dynamic": "ZhengPeng7/BiRefNet_dynamic",
    "hr": "ZhengPeng7/BiRefNet_HR",
    "general": "ZhengPeng7/BiRefNet",
    "portrait": "ZhengPeng7/BiRefNet-portrait",
    "matting": "ZhengPeng7/BiRefNet-matting",
}


def load_model(model_name, device, hf_token=None):
    if model_name in MODEL_ALIASES:
        model_name = MODEL_ALIASES[model_name]
    print(f"Loading {model_name}...")
    model = transformers.AutoModelForImageSegmentation.from_pretrained(
        model_name, trust_remote_code=True,
        token=hf_token or os.environ.get("HF_TOKEN"),
    )
    model.to(device).half().eval()
    vram = torch.cuda.memory_allocated() / 1024**3
    print(f"Loaded. VRAM: {vram:.2f} GB")
    return model


def process_image(model, image_path, output_path, max_size, do_refine, device):
    image = Image.open(image_path).convert("RGB")
    orig_size = image.size  # (W, H)

    # Determine processing size
    if max_size and max_size > 0:
        w, h = image.size
        longest = max(w, h)
        if longest > max_size:
            scale = max_size / longest
            proc_image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        else:
            proc_image = image
    else:
        proc_image = image

    # Pad to 32-divisible (required by Swin transformer window blocks)
    w, h = proc_image.size
    pad_w = ((w + 31) // 32) * 32
    pad_h = ((h + 31) // 32) * 32
    if pad_w != w or pad_h != h:
        padded = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
        padded.paste(proc_image, (0, 0))
        proc_image_padded = padded
    else:
        proc_image_padded = proc_image

    # Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    input_tensor = transform(proc_image_padded).unsqueeze(0).to(device).half()

    with torch.no_grad():
        outputs = model(input_tensor)
        output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        output = output.sigmoid()

    # Crop mask back to unpadded size
    mask = output[0, 0, :h, :w].cpu().float().mul(255).numpy().astype(np.uint8)
    mask_pil = Image.fromarray(mask, mode="L")

    # Resize mask back to original if we downscaled
    if (w, h) != orig_size:
        mask_pil = mask_pil.resize(orig_size, Image.LANCZOS)

    torch.cuda.empty_cache()

    # Refine foreground if requested
    if do_refine:
        try:
            refined_fg = refine_foreground(image, mask_pil)
            result = refined_fg.convert("RGBA")
        except torch.cuda.OutOfMemoryError:
            print("    (refinement OOM, falling back to unrefined)")
            result = image.convert("RGBA")
        torch.cuda.empty_cache()
    else:
        result = image.convert("RGBA")

    # Apply mask as alpha channel
    result.putalpha(mask_pil.convert("L"))
    result.save(output_path, "PNG")

    return os.path.getsize(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Batch background removal with BiRefNet at native resolution"
    )
    parser.add_argument("input", help="Input directory")
    parser.add_argument("output", nargs="?", default=None,
                        help="Output directory (default: <input>/no_bg/)")
    parser.add_argument("--model", default="dynamic",
                        help=f"Model alias or HuggingFace ID. Aliases: {', '.join(MODEL_ALIASES)} (default: dynamic)")
    parser.add_argument("--max-size", type=int, default=0,
                        help="Cap longest edge at N pixels (default: 0 = original)")
    parser.add_argument("--refine", action="store_true",
                        help="Enable foreground edge refinement")
    parser.add_argument("--suffix", default="", help="Output filename suffix")
    args = parser.parse_args()

    # Resolve output dir
    output_dir = args.output or os.path.join(args.input, "no_bg")
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    model = load_model(args.model, device, hf_token)

    # Gather images
    exts = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.tiff", "*.tif")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(args.input, ext)))
        files.extend(glob.glob(os.path.join(args.input, ext.upper())))
    files = sorted(set(files))

    if not files:
        print(f"No images found in {args.input}")
        sys.exit(1)

    print(f"\nProcessing {len(files)} images → {output_dir}")
    print(f"Max size: {args.max_size or 'original'}, Refine: {args.refine}\n")

    total_time = 0
    success = 0
    for i, fpath in enumerate(files, 1):
        fname = Path(fpath).stem + args.suffix + ".png"
        out_path = os.path.join(output_dir, fname)

        try:
            t0 = time.time()
            out_size = process_image(model, fpath, out_path, args.max_size, args.refine, device)
            elapsed = time.time() - t0
            total_time += elapsed
            success += 1
            print(f"  [{i}/{len(files)}] {Path(fpath).name} → {out_size/1024:.0f} KB ({elapsed:.1f}s)")
        except Exception as e:
            print(f"  [{i}/{len(files)}] {Path(fpath).name} ✗ — {e}")

    print(f"\nDone. {success}/{len(files)} images in {total_time:.1f}s "
          f"(avg {total_time/max(success,1):.1f}s/image)")


if __name__ == "__main__":
    main()
