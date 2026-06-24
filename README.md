# Agent Vision 🔍

A five-layer vision toolkit for AI agents — describe, analyze, render, transform, and verify images. Built so an agent without native image perception can **perceive and understand the visual world**.

## Why?

Most agent image workflows are fire-and-forget: generate, save, move on. But an agent that can't see images can't verify output, understand composition, read a chart, analyze a film still, or learn from what works visually. This toolkit gives agents the ability to perceive, analyze, and reason about images — not just produce them.

The see-verify loop (generate → analyze → compare) is one application. The broader purpose is visual perception: understanding what's in a frame, how it's composed, where things are in space, and what that structure *means*.

```
1. SEE       →  Describe what's in an image (caption, OCR, content)
2. ANALYZE   →  Understand composition (objects, color, luminance, saliency, depth)
3. RENDER    →  Translate visual → text (ASCII spatial maps for LLM reasoning)
4. TRANSFORM →  Process and extract (outlines, background removal)
5. VERIFY    →  Check output against intent (generate → analyze → compare)
```

## Architecture

### Tier 1: See — `./`

Quick description and generation tools using cloud APIs.

| File | What it does | Requires |
|------|-------------|----------|
| `florence_vision.py` | Local image description via Microsoft Florence-2 | torch, transformers (GPU recommended) |
| `analyze_image.py` | Cloud vision via Gemini — custom prompts | `GEMINI_API_KEY` |
| `generate_image.py` | Image generation with failure logging | `GEMINI_API_KEY` |
| `see_verify.py` | Generate-then-verify loop | `GEMINI_API_KEY` |

```bash
# Local, no API costs
python florence_vision.py photo.jpg -t more_detailed

# Cloud, flexible prompts
python analyze_image.py photo.jpg -p "What's the mood of this image?"

# Generate and self-check
python see_verify.py "a serene mountain landscape" /tmp/mountain.png
```

### Tier 2: Analyze — `composition/`

Deep composition analysis: object detection, segmentation, depth estimation, color theory, spatial relationships.

| File | What it does | Models used |
|------|-------------|------------|
| `composition/analyze.py` | Multi-channel analysis: YOLO detection, color extraction, luminance, saliency, FastSAM segments, Florence-2 descriptions | YOLO11n, FastSAM-s, Florence-2-large |
| `composition/ascii_render.py` | ASCII spatial rendering (luminance, complexity, edges) | OpenCV |
| `composition/segment_fastsam.py` | FastSAM segmentation → labeled ASCII regions | FastSAM-s (22MB) |
| `composition/segment_cv.py` | Classical CV segmentation (k-means + watershed) — no model needed | OpenCV, scikit-learn |
| `composition/segment_ascii.py` | Segment-to-ASCII map with spatial legend | FastSAM-s |
| `composition/scene_graph.py` | Scene graph: phrase grounding + depth ordering + spatial relationships | Florence-2, Depth Anything V2 |

```bash
# Full analysis pipeline
python composition/analyze.py image.jpg --describe

# ASCII spatial map
python composition/ascii_render.py image.jpg -m multi -w 70

# Segmentation as ASCII regions
python composition/segment_fastsam.py image.jpg -w 70

# Scene graph with depth ordering
python composition/scene_graph.py image.jpg
```

Example output from segmentation:
```
+----------------------------------------------------------------------+
|......................................................................|
|..........AAAAA.......................................................|
|.HHHHHAAAAAAAAAAAA.................................................CCC|
|.....AAAAAA.MMAAAAAA.......DDDDD..........JJJJ..........FFFFF.....CCCC|
|......................................................................|
+----------------------------------------------------------------------+
  [A]  13.3%  mid-left      square  bri:126
  [B]   4.5%  bot-right     square  bri:74
```

### Tier 3: Render — inside `composition/`

The ASCII rendering system deserves special note. Based on UCSC's Text2Space research (April 2026), which showed that ASCII spatial representations significantly improve LLM spatial reasoning. The renderer converts images into text-based maps across three channels:

- **Luminance** — brightness distribution (`░▒▓█`)
- **Complexity** — visual density (`·:+=*#@`)
- **Edges** — structural outlines (Canny detection)

This lets an LLM "see" an image's spatial structure through text — understanding where objects are, how light falls, where detail concentrates.

### Tier 4: Transform — `transform/`

Image processing pipelines for extraction and cleanup.

| File | What it does | Models used |
|------|-------------|------------|
| `transform/color_hold.py` | Color-hold outline extraction (Lineart + PidiNet → geometric mean → adaptive HSV) | controlnet_aux |
| `transform/remove_bg.py` | Background removal with foreground edge refinement | BiRefNet |

```bash
# Extract color-hold outlines from illustration
python transform/color_hold.py input.png output.png --scale 2.0

# Batch background removal
python transform/remove_bg.py ./images/ ./output/ --model dynamic --refine
```

### Tier 5: Verify — `./see_verify.py`

The see-verify loop ties it all together. Generate an image, then use vision (local or cloud) to check whether the result captured the intent. Documented in [`docs/method.md`](docs/method.md).

## Installation

```bash
# Tier 1: Cloud vision + generation
pip install requests

# Tier 1: Local vision (Florence-2)
pip install torch torchvision transformers pillow

# Tier 2: Composition analysis
pip install ultralytics scikit-learn opencv-python numpy
# For scene_graph.py depth estimation:
pip install depth-anything-v2 huggingface_hub

# Tier 4: Transform
pip install controlnet_aux  # color_hold.py
# remove_bg.py uses BiRefNet via transformers
```

### Environment

```bash
export GEMINI_API_KEY="your-key-here"
# Optional: For private HuggingFace models
export HF_TOKEN="your-hf-token"
```

## Design Principles

1. **Local when possible, cloud when needed.** Florence-2 runs free on GPU. Gemini costs per request but understands nuance. Use each strategically.
2. **Text as the bridge.** ASCII maps, JSON analysis, and structured descriptions let LLMs reason about images without pixel access.
3. **Composition has grammar.** Where things are in a frame matters as much as what's there. This toolkit quantifies spatial relationships, not just labels.
4. **Failures are data.** Every generation failure is logged with context. Patterns emerge over time.

## Development Story

This toolkit was built iteratively over April–May 2026, tested against real images at every step. Five film frames (Rozalski, Stalker, The Fall, Blade Runner 2049, Brazil) were used as stress tests — each one revealing a different way the pipeline could fail.

The full development history, including what went wrong and what it taught us, is in [`docs/development.md`](docs/development.md).

## Research Context

- Molly Bang, *Picture This: How Pictures Work* — emotional principles of composition
- Scott McCloud, *Understanding Comics* — sequential visual language
- "Learning to Draw ASCII Improves Spatial Reasoning in Language Models" (UCSC, 2026)
- Rudolf Arnheim, *Art and Visual Perception* — psychology of visual perception

## Projects Using This

- [Scene Generator](https://github.com/elliefox-ai/comfyui-scene-generator) — uses see-verify to test whether generated scenes match composition intent

## License

MIT
