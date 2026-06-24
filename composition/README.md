# Visual Composition Analyzer

A pipeline for analyzing images across multiple channels — spatial, color, luminance, saliency, segmentation, and textual description — to build a working translation layer between visual composition and emotional/narrative meaning.

## Why

AI image generation operates at the linguistic level — describing what you want. But visual storytelling has a grammar that's fundamentally spatial: where things are, how big they are relative to each other, what colors dominate, where the eye is pulled. This project builds tools to quantify and map that grammar.

## Architecture

### Analysis Pipeline (`analyze.py`)
Takes an image → outputs structured composition data:

1. **Object Detection** (YOLO via ultralytics) — bounding boxes, spatial positions, relative sizes
2. **Color Extraction** (K-means clustering) — dominant colors, percentage of frame, spatial distribution
3. **Luminance Mapping** (OpenCV/numpy) — brightness by quadrant, contrast ratios, light distribution
4. **Saliency Map** (spectral residual) — attention heatmap, visual hierarchy
5. **Semantic Segmentation** (FastSAM via ultralytics) — region-level shapes, spatial relationships, negative space
6. **Textual Description** (Florence-2) — content-level description for correlation

### ASCII Spatial Rendering (`ascii_render.py`)
Renders images as text-based spatial maps across multiple channels:
- **Luminance** — brightness distribution (░▒▓█)
- **Complexity** — visual density/detail concentration (·:+=*#@)
- **Edges** — structural outlines (Canny edge detection)

Based on research showing ASCII spatial representations significantly improve LLM spatial reasoning (UCSC "Text2Space" paper, April 2026).

### Human Context Layer
For individual (non-batch) analysis, the pipeline can query a human collaborator for:
- Emotional tone and narrative context the spatial data can't detect
- Body language, gesture, and gaze direction
- Cultural/artistic context (e.g., recognizing an artist's style or intent)
- Corrections to Florence's descriptions

The human layer provides *why* and *how it feels* — the pipeline provides *where* and *what*.

### Correlation Engine (`correlate.py`) *(planned)*
Maps between spatial data and textual/emotional descriptions. Over time, builds a dataset that translates "vulnerability" → compositional parameters and vice-versa.

## Setup

```bash
pip install torch torchvision transformers ultralytics scikit-learn opencv-python numpy pillow
# For depth estimation (scene_graph.py only):
pip install depth-anything-v2 huggingface_hub

# Verify
python -c "from ultralytics import YOLO, FastSAM; print('YOLO + FastSAM OK')"
```

**Tip:** If you get OOM during `pip install torch`, download the wheel directly instead of letting pip pull the full CUDA bundle.

## Usage

```bash
# Full analysis (YOLO + color + luminance + saliency + FastSAM)
python analyze.py image.jpg

# With Florence-2 textual description
python analyze.py image.jpg --describe

# Skip segmentation
python analyze.py image.jpg --no-segment

# ASCII spatial rendering
python ascii_render.py image.jpg -m multi -w 70

# Just segmentation
python segment_fastsam.py image.jpg -w 70

# Classical CV segmentation (no model, for comparison)
python segment_cv.py image.jpg -w 70
```

## Output Format

### Summary (stdout)
```
Frame 1280×822, 1.557:1
Objects: 1×horse, 1×person
Largest element: person at bottom-third × center-third, 8% of frame
Weight: bottom-heavy. Center of mass at (49% ×, 69% ↓)
Light: bright (60% highlights)
Palette: neutral, dominant #d0d3d9 (37%)

SEGMENTS: 14 regions
+----------------------------------------------------------------------+
|......................................................................|
|......................................................................|
|..........AAAAA.......................................................|
|.HHHHHAAAAAAAAAAAA.................................................CCC|
|.....AAAAAA.MMAAAAAA.......DDDDD..........JJJJ..........FFFFF.....CCCC|
|......................................................................|
+----------------------------------------------------------------------+
  [A]  13.3%  mid-left      square  bri:126
  [B]   4.5%  bot-right     square  bri:74
  ...

DESCRIPTION: A snowy landscape with figures and a creature...
```

### Full JSON (stderr or `--output file.json`)
Includes all structured data: bounding boxes, color clusters, luminance quadrants, saliency peaks, segment regions with properties, and Florence description.

## Known Gaps

- **YOLO vocabulary too blunt** — detects "person" and "horse" but misses creatures, specific objects
- **Body language / pose** — no pose estimation yet (OpenPose or MediaPipe could help)
- **Gaze direction** — no detection of where figures are looking/pointing
- **Tone/mood** — READS AS heuristics are simplistic; can't detect irony, deadpan, humor
- **Saliency weak** — spectral residual finds edges, not true attention
- **Character spacing** — ASCII block characters (▓▒░) render at different widths in most fonts, distorting the grid on the human end

## Research Context

- Research notes on visual storytelling and spatial composition
- Molly Bang, *Picture This: How Pictures Work* — emotional principles of composition
- Scott McCloud, *Understanding Comics* — closure, sequential visual language
- Roland Barthes, "Rhetoric of the Image" — denotation/connotation framework
- Rudolf Arnheim, *Art and Visual Perception* — psychology of visual perception
- "Learning to Draw ASCII Improves Spatial Reasoning in Language Models" (UCSC, 2026) — ASCII spatial representation research

## Model Inventory

| Model | Size | Purpose | VRAM |
|-------|------|---------|------|
| YOLO11n | 6MB | Object detection | ~50MB |
| FastSAM-s | 22MB | Semantic segmentation | ~100MB |
| Florence-2-large | 2.9GB | Image description | ~1.5GB |
| Total (sequential) | — | — | ~1.7GB peak |

All models run on RTX 3080 (12GB VRAM). Loaded sequentially to stay within limits.

## Goals

1. ✅ Build working spatial analysis pipeline
2. ✅ ASCII spatial rendering for LLM consumption
3. ✅ FastSAM segmentation integrated
4. ⬜ Add pose estimation for body language/gesture detection
5. ⬜ Build correlation engine between composition and emotion
6. ⬜ Analyze film frames and build translation table
7. ⬜ Apply findings to image generation prompts
8. ⬜ Fix ASCII character spacing (uniform-width character set)
