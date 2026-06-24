#!/usr/bin/env python3
"""
Generate an image then analyze it — a self-verification loop.

The agent generates an image from a prompt, then uses vision to check
whether the result captured the intent. This is the core methodology
described in docs/method.md.

Usage:
    python see_verify.py "a friendly robot fox in a cozy workspace" /tmp/output.png

Requires GEMINI_API_KEY environment variable.
"""

import sys
from pathlib import Path

from generate_image import generate_image
from analyze_image import analyze


def see_verify(prompt: str, output_file: str, verify_prompt: str | None = None) -> bool:
    """
    Generate an image and verify it with vision analysis.

    Returns True if generation succeeded, prints analysis regardless.
    """
    print(f"\n🔄 SEE-VERIFY LOOP")
    print(f"   Prompt: {prompt}")
    print(f"   Output: {output_file}\n")

    # Step 1: Generate
    success = generate_image(
        full_prompt=prompt,
        subject_name="see-verify",
        output_file=output_file,
        script_name="see_verify.py",
    )

    if not success:
        print("\n❌ Generation failed — nothing to verify.")
        return False

    print(f"\n✅ Image generated. Now verifying...\n")

    # Step 2: Analyze
    analysis_prompt = verify_prompt or (
        "Describe this image in detail. Does it match the intent of the prompt? "
        "Note any issues with composition, quality, or subject matter."
    )

    result = analyze(Path(output_file), require_key(), "detailed", analysis_prompt)
    if result:
        print("=" * 60)
        print("ANALYSIS:")
        print("=" * 60)
        print(result)
        print("=" * 60)
    else:
        print("\n⚠️ Vision analysis failed — image was generated but not verified.")

    return True


def require_key() -> str:
    import os
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("Error: GEMINI_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return key


def main():
    if len(sys.argv) < 3:
        print("Usage: python see_verify.py <prompt> <output_file> [verify_question]")
        sys.exit(1)

    prompt = sys.argv[1]
    output = sys.argv[2]
    question = sys.argv[3] if len(sys.argv) > 3 else None

    success = see_verify(prompt, output, question)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
