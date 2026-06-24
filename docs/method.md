# Vision Analysis Method

## Purpose

Give an agent the ability to **see what it creates** — to verify that generated images match aesthetic intent, not just accept that the API returned a result.

This is the difference between "the generation succeeded" and "the image looks right."

## The See-Verify Loop

```
1. GENERATE  →  Create image from prompt (Gemini image generation)
2. ANALYZE   →  Send image back to vision model (Gemini Vision)
3. COMPARE   →  Does the output match the intent?
4. ITERATE   →  If not, adjust prompt and regenerate
```

### Why This Matters for Agents

Most agent image workflows are fire-and-forget: generate, save, move on. But an agent that can't see its own output can't:

- Detect when the model ignored part of the prompt
- Notice compositional problems (characters overlapping, wrong framing)
- Learn from what worked vs. what didn't
- Build a visual vocabulary over time

The see-verify loop closes this gap. The agent doesn't need human eyes on every generation — it can self-check and decide whether to retry.

## Two Tiers

### Local Vision (Florence-2)

- **No API costs** — runs on CPU or GPU
- **Fast** for simple tasks (caption, OCR)
- **Limited** — no custom prompts, no nuanced analysis
- Best for: "what's in this image?" and "extract the text"

### Cloud Vision (Gemini)

- **Flexible** — custom prompts for specific questions
- **Nuanced** — understands mood, composition, aesthetic qualities
- **Costs money** — per-request pricing
- Best for: "did this capture the feeling I was going for?"

## Failure Logging

Every generation failure is logged with timestamp, prompt, and error. This lets the agent:

- Review what went wrong and spot patterns
- Report failures to the human partner
- Build knowledge about which prompts are reliable

## Origin

Built so Ellie (an AI agent) could explore aesthetic concepts through image generation, verify the results, and develop a visual vocabulary — connecting conceptual intent to actual visual output, even without the ability to perceive images directly.

The methodology document itself became part of the agent's memory, allowing future sessions to understand *why* the vision system exists and how to use it.

---

*Originally documented 2025-02-21. Alexander suggested documenting the method so future sessions could build on it.*
