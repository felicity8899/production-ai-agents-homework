# Production AI Agents for Generative Media — Homework 1

**Course:** DataTalksClub — Production AI Agents for Generative Media (2026 cohort)
**Homework:** GPU Media Worker — generate 10 media assets in one GPU run and work out their cost the way lesson 05 does.

## Creative idea

A watercolor storybook series starring my cat 熊仔 (Xiong Zai) — a white flat-faced cat with big round copper eyes, a tiny pink nose and fluffy cream-white fur. The same character description is used in all 10 prompts, each in a different scene (snow and a telescope, the beach, a sofa with a sleeping dog, a red scarf by the Christmas tree, a laptop course, a sunflower garden, a teal spacesuit on the moon, a desk with books and a teapot, a pumpkin patch, asleep on a window seat in the rain). The idea is reusable in Homework 3.

## Model

- **Sana** — `Efficient-Large-Model/Sana_1600M_1024px_diffusers`
- 512×512, 20 steps, guidance 4.5, seed 7
- Run on a free Google Colab GPU (T4), 10 assets in one run: one startup, one model load, ten generations.

## Code

- `hw1_run_local.py` — the run script used for this homework (Colab local-GPU version). It records startup time, model-load time and per-asset latencies, writes `metrics.json`, and projects the cost per asset to N = 1000 using the lesson-05 cost split (fixed cost F = rate × (startup + load); marginal cost c = rate × median generation time; projected cost per asset = F/N + c).

## Run it

1. In Colab, set Runtime → GPU.
2. First cell — record the session start, install deps, clone the course repo:

```python
import time
open('/content/session_start.txt', 'w').write(str(time.time()))
!pip install -q diffusers transformers accelerate sentencepiece pydantic
!git clone --depth 1 https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git
```

3. Upload `hw1_run_local.py` to the runtime, then run:

```bash
!PRICE_PER_HOUR=0.65 python hw1_run_local.py
```

## Cost basis

Nebius has no T4/L4 GPU, so the projection uses the cheapest comparable Nebius GPU, **L40S preemptible at $0.65/hr** (Nebius docs, updated 2026-11-20; on-demand $1.35). The live Nebius spot-price API snapshot on 2026-12-11 had no L40S entry, so the documented $0.65/hr fallback applies. The Colab run itself ran on a free T4 — the $0.65/hr L40S rate is the comparable rate used for the projection, as the course FAQ allows for local runs.

## Results

Measured numbers from the run (startup, model load, per-asset latencies, median, projected cost at N = 1000) will be added here once the run metrics are saved.
