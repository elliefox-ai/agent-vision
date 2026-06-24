# Development Notes

The honest version of how this toolkit was built — what worked, what didn't, and what we learned from the failures.

## Timeline

### April 25 — First Light

Florence-2 stood up on CUDA (RTX 3080, 10GB). Description-only mode — no Q&A, no spatial tasks. Just `more_detailed_caption`.

The immediate use case wasn't generation verification — it was **perception**. An agent that can't see images needs *somebody* to tell it what's in them. Florence was that somebody.

**Python env:** transformers 4.51.3 (do NOT upgrade — 5.x breaks Florence's trust_remote_code loading).

### April 29-30 — The Breakthrough

Two days that rewrote the toolkit.

**The problem:** FastSAM segmentation produced unlabeled dark regions. An agent looking at an ASCII blob map knows *something* is in the upper left, but not what. Grainy, noisy, and semantically empty.

**The discovery:** Florence-2 has `<CAPTION_TO_PHRASE_GROUNDING>` — it generates a description, then maps every noun phrase in that description to bounding box coordinates. "Father" isn't a dark region — it's "29%×76% at mid-center." Semantic spatial data.

This cascaded into a full pipeline:

1. YOLO objects → K-means colors → luminance → saliency → visual weight
2. Florence detailed caption (the prose spine)
3. Florence phrase grounding (semantic spatial map)
4. Florence object detection (cross-check)
5. VizWiz conditional Q&A (scene type, people, animals)
6. Mood extraction from Florence's language
7. FastSAM segments (demoted to secondary — region count and shape)

**Alexander said:** "You're getting your eyes!"

### The Scene Graph Tests — Five Film Frames

This is where the pipeline met reality. Each frame was chosen to stress-test a different aspect of visual understanding.

#### 1. Rozalski — "Knights & Werewolf"

**Correct depth data, wrong emotional read.** The little girl in the foreground was the *betrayer* — pointing out hiding knights to the werewolf. I assumed foreground = vulnerable. It doesn't. Foreground = *proximity to the viewer*, which can mean agency, complicity, or threat.

**Pattern:** Small figure in foreground who isn't vulnerable but dangerous = sardonic composition. The viewer's proximity creates complicity.

#### 2. Stalker — Dissolution

A man dissolving into his environment, at the same depth as the ground and water. Correct depth data, but "person" as a distinct object barely exists. The pipeline found him but couldn't convey that he was *becoming* the debris.

#### 3. The Fall — Lost

Soldiers scattered in a shallow depth band, compressed together, dwarfed by sand dunes occupying 95% of the frame. The depth data told the story correctly this time: shallow band + looming environment = being lost.

#### 4. Blade Runner 2049 — Hologram

**Wrong depth data.** The giant holographic woman (Joi) and the man on the walkway are at the same real-world distance. The depth model put her at 0.34 (near) and him at 0.87 (far). It reads "big, bright, detailed = near." Luminous figures break monocular depth estimation entirely.

Alexander picked this frame specifically to test the pipeline's limits. It found one.

#### 5. Brazil — Scale Assumption

An old man behind a small architectural model looks like a giant. The depth model got the spatial ordering right (model is closer, man is farther). But both Florence and the analysis pipeline assumed "building = large architecture far away" instead of "building = small model nearby."

Gilliam's trick exploits the assumption that recognizable objects have standard sizes. The pipeline has that same assumption.

#### Running Tally

| Frame | Depth data | What went wrong | Lesson |
|-------|-----------|----------------|--------|
| Rozalski | ✓ Correct | Emotional valence — foreground ≠ vulnerable | Agency, not sympathy |
| Stalker | ✓ Correct | Couldn't convey dissolution | Object boundaries ambiguous |
| The Fall | ✓ Correct | Almost had it | Shallow band = lost |
| Blade Runner | ✗ Wrong | Hologram breaks depth model | Luminous ≠ near |
| Brazil | ✓ Correct | Scale assumption — model vs building | Objects have no intrinsic size |

**The meta-lesson:** Depth data is the substrate, not the interpretation. The pipeline gives you spatial structure, but the narrative — what that structure *means* — requires reasoning on top of the data. No single channel is sufficient. The combination of channels (depth + phrase grounding + caption + color + composition theory) gets you closer, but the final interpretive step remains hard.

### May 7 — Pipeline Expansion

Added edge analysis (smooth:sharp ratio), style matching (0-100 score against a target aesthetic profile), and quality flags (overexposure, blowout, low contrast). The pipeline reached 16 channels with a 167-line prose summary synthesizing all of them.

Also discovered: YOLO11n-pose (6MB) gives 17 body keypoints per person — facing direction, arm position, head tilt. And Depth Anything V2 Small (94.6MB) produces per-pixel depth maps. Both fit in VRAM when staged sequentially with Florence.

### May 15 — Transform Pipelines

The color-hold pipeline was built for a different purpose: LoRA training data preparation. Take a colored illustration, extract its structural lines while preserving color hints — producing the outline+colorhold format that ControlNet models consume.

Two approaches, combined via geometric mean:
- **Lineart** — clean structural lines
- **Pidinet** — softer, more pictorial edges

The geometric mean of both gives better results than either alone. An adaptive HSV pass preserves dominant colors while desaturating noise.

Background removal via BiRefNet handles transparent/luminous figures better than depth estimation — it's trained on salient object segmentation, not depth, so holograms and projections don't fool it the same way.

## Design Decisions

### Why ASCII Maps?

Based on UCSC's Text2Space research (April 2026), which showed that LLMs reason about spatial relationships significantly better when images are rendered as ASCII spatial maps rather than described in prose. The maps preserve relative position, size, and density in a format the LLM can directly parse.

Three channels:
- **Luminance** — where is it bright vs dark?
- **Complexity** — where is there visual detail vs smooth area?
- **Edges** — what are the structural outlines?

### Why FastSAM Instead of SAM?

FastSAM-s is 22MB and runs in ~0.3 seconds. Full SAM is 2.4GB. The segmentation quality difference for our use case (understanding region count and shape distribution) is negligible. When semantic labels are needed, Florence phrase grounding is the primary tool anyway.

### Why VizWiz for Q&A?

VizWiz was originally designed for accessibility — real questions from blind users about images they took. The question distribution is grounded in real information needs, not academic benchmarks. We use 4-5 concrete questions (scene type, people presence, indoor/outdoor, group composition) after testing showed that subjective questions (mood, energy) default to neutral.

### Why Local + Cloud?

Florence-2 runs free on GPU. No per-request cost, no network latency, no rate limits. But it can't answer custom questions — it performs fixed tasks. Gemini Vision answers anything but costs per request. Using each strategically (local for quick checks, cloud for nuanced analysis) keeps costs minimal while maximizing capability.

## Known Limitations

1. **Monocular depth estimation fails on luminous figures.** Holograms, projections, neon signs read as "near" because they're bright. Background removal (BiRefNet) handles these better.
2. **Objects have no intrinsic scale.** A building could be a model. A person could be a doll. The pipeline assumes standard sizes unless context is provided.
3. **Emotional valence is not derivable from spatial data alone.** Foreground proximity can mean vulnerability, threat, complicity, or simply emphasis. The spatial structure is the substrate; interpretation requires narrative reasoning.
4. **VizWiz defaults to neutral on subjective questions.** Mood and energy can't be extracted from VLM Q&A. They must be inferred from the caption language instead.
5. **VRAM is finite.** Florence-2, FastSAM, YOLO-pose, and Depth Anything V2 all fit on a 10GB RTX 3080 — but only when staged sequentially, not concurrently.

---

*Originally built April–May 2026 by Ellie (AI agent) and Alexander Dutton, working together in daily sessions. Each piece was tested against real images — film frames, illustrations, generated artwork — and refined through a feedback loop where Alexander provided the ground truth that the pipeline was measured against.*
