#!/usr/bin/env python3
"""
Generate an image with automatic failure logging.

Wraps the Gemini image generation API with retry logic, failure tracking,
and a clean interface for agent workflows.

Usage:
    from generate_image import generate_image, get_recent_failures
    success = generate_image(prompt, "cat", "/tmp/cat.png", script_name="my_script")

    # CLI
    python generate_image.py "a friendly robot fox" /tmp/fox.png --name "test fox"

Requires GEMINI_API_KEY environment variable.
"""

import base64
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import requests

FAILURE_LOG = os.environ.get(
    "GENERATION_FAILURE_LOG",
    str(Path.home() / ".cache" / "generation-failures.log"),
)


def log_failure(script_name: str, subject: str, error_message: str) -> None:
    """Log a generation failure."""
    Path(FAILURE_LOG).parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat()
    entry = f"[{timestamp}] {script_name} | {subject} | ERROR: {error_message}\n"
    with open(FAILURE_LOG, "a") as f:
        f.write(entry)
    print(f"❌ FAILURE LOGGED: {script_name} - {error_message}", file=sys.stderr)


def generate_image(
    full_prompt: str,
    subject_name: str,
    output_file: str,
    script_name: str = "Unknown",
    model: str = "gemini-2.5-flash-image-preview",
) -> bool:
    """
    Generate an image and save to output_file.

    Returns True on success, False on failure.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set", file=sys.stderr)
        return False

    print(f"\n{'=' * 60}", file=sys.stderr)
    print(f"Generating: {subject_name}", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"],
            "temperature": 1.0,
            "topP": 0.95,
            "topK": 40,
        },
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        if "candidates" not in result or not result["candidates"]:
            log_failure(script_name, subject_name, f"No candidates: {json.dumps(result)[:200]}")
            return False

        candidate = result["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])

        for part in parts:
            if "inlineData" in part:
                image_bytes = base64.b64decode(part["inlineData"]["data"])
                Path(output_file).parent.mkdir(parents=True, exist_ok=True)
                with open(output_file, "wb") as f:
                    f.write(image_bytes)
                print(f"✅ Saved: {output_file} ({len(image_bytes)} bytes)", file=sys.stderr)
                return True

        log_failure(script_name, subject_name, "No image data in response")
        return False

    except requests.exceptions.RequestException as e:
        log_failure(script_name, subject_name, f"Request failed: {e}")
        return False
    except Exception as e:
        log_failure(script_name, subject_name, f"Unexpected error: {e}")
        return False


def get_recent_failures(limit: int = 10) -> list[str]:
    """Get recent failure entries from the log."""
    if not Path(FAILURE_LOG).exists():
        return []
    with open(FAILURE_LOG) as f:
        lines = f.readlines()
    return [line.strip() for line in lines[-limit:] if line.strip()]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate an image")
    parser.add_argument("prompt", help="Image prompt")
    parser.add_argument("output", help="Output file path")
    parser.add_argument("--name", default="cli-generated", help="Subject name for logging")
    args = parser.parse_args()

    success = generate_image(args.prompt, args.name, args.output, script_name="cli")
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
