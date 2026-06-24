#!/usr/bin/env python3
"""
Analyze an image using cloud vision (Gemini).

Usage:
    python analyze_image.py <image> [-t task] [-p prompt]

Tasks: caption (default), detailed, ocr

Requires GEMINI_API_KEY environment variable.
"""

import argparse
import base64
import os
import sys
import requests
from pathlib import Path


def encode_image(image_path: Path) -> tuple[str, str]:
    """Read image file, return (base64_data, mime_type)."""
    ext = image_path.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/jpeg")
    with open(image_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode("utf-8"), mime_type


PROMPTS = {
    "caption": "Provide a brief one-sentence caption for this image.",
    "detailed": (
        "Please describe this image in detail. Focus on:\n"
        "1. What do you see? (colors, shapes, patterns, composition)\n"
        "2. What does it feel like? (mood, emotional resonance)\n"
        "3. What artistic style or techniques are used?\n\n"
        "Be specific and descriptive."
    ),
    "ocr": "Extract all text visible in this image. Return only the text, preserving line breaks.",
}


def analyze(image_path: Path, api_key: str, task: str, custom_prompt: str | None = None) -> str | None:
    """Analyze image and return description text."""
    image_b64, mime_type = encode_image(image_path)
    print(f"[encoded] {len(image_b64)} chars ({mime_type})", file=sys.stderr)

    prompt_text = custom_prompt or PROMPTS.get(task, PROMPTS["detailed"])
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt_text},
                {"inlineData": {"mimeType": mime_type, "data": image_b64}},
            ]
        }]
    }

    print("[request] Sending to Gemini Vision...", file=sys.stderr)
    try:
        response = requests.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json"},
            params={"key": api_key},
            timeout=30,
        )
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}", file=sys.stderr)
        return None

    if response.status_code != 200:
        print(f"API error {response.status_code}: {response.text[:200]}", file=sys.stderr)
        return None

    data = response.json()
    if "candidates" in data and data["candidates"]:
        parts = data["candidates"][0].get("content", {}).get("parts", [])
        for part in parts:
            if "text" in part:
                return part["text"]

    print("No text response found", file=sys.stderr)
    return None


def main():
    parser = argparse.ArgumentParser(description="Analyze an image using Gemini Vision")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("-t", "--task", default="detailed",
                        choices=["caption", "detailed", "ocr"],
                        help="Type of analysis (default: detailed)")
    parser.add_argument("-p", "--prompt", default=None,
                        help="Custom analysis prompt (overrides task)")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    result = analyze(image_path, api_key, args.task, args.prompt)
    if result:
        print(result)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
