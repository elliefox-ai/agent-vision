#!/usr/bin/env python3
"""
Local vision using Microsoft Florence-2.

Usage:
    python florence_vision.py <image> [-t task] [-p prompt] [--no-cuda]

Tasks: caption, detailed, more_detailed (default), ocr, ocr_with_region
"""

import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="Analyze an image using Florence-2")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("-t", "--task", default="more_detailed",
                        choices=["caption", "detailed", "more_detailed", "ocr", "ocr_with_region"],
                        help="Type of analysis (default: more_detailed)")
    parser.add_argument("-p", "--prompt", default=None,
                        help="Additional context prompt (logged, not sent to model)")
    parser.add_argument("--no-cuda", action="store_true",
                        help="Force CPU even if CUDA is available")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    if args.prompt:
        print(f"[context] {args.prompt}", file=sys.stderr)

    from transformers import AutoProcessor, AutoModelForCausalLM
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    print(f"[device] {device}", file=sys.stderr)

    model_name = "microsoft/Florence-2-large"
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    image = Image.open(args.image).convert("RGB")
    task_map = {
        "caption": "<CAPTION>",
        "detailed": "<DETAILED_CAPTION>",
        "more_detailed": "<MORE_DETAILED_CAPTION>",
        "ocr": "<OCR>",
        "ocr_with_region": "<OCR_WITH_REGION>",
    }

    task_prompt = task_map.get(args.task, "<MORE_DETAILED_CAPTION>")
    inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(device)

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=1024,
        num_beams=3,
        do_sample=False,
    )

    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    result = processor.post_process_generation(generated_text, task=task_prompt, image_size=(image.width, image.height))

    if args.task in ("ocr", "ocr_with_region") and isinstance(result.get(task_prompt), dict):
        # Print OCR results nicely
        labels = result[task_prompt].get('labels', [])
        if labels:
            for label in labels:
                print(label)
        else:
            print(result[task_prompt])
    else:
        text = result.get(task_prompt, generated_text)
        print(text)


if __name__ == "__main__":
    main()
