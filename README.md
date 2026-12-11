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

Run completed 2026-12-10 on a free Google Colab GPU (Tesla T4) — one run: one startup, one model load, ten generations. Run folder `hw1_runs/20261211T033657Z/` (`metrics.json` there).

- Startup: 785.0 s (session start → load start; includes a few minutes between the setup cell and the run, so on the high side) · Model load: 50.8 s (weights cached from the first attempt; first load with download was 158.3 s) · Peak VRAM: 13.29 GB
- Per-asset latencies (s): 46.02, 12.48, 12.56, 12.68, 12.77, 13.02, 13.17, 13.34, 13.49, 13.64 — the first asset includes cuDNN warm-up; the other nine sit between 12.5 and 13.6 s
- Median: **13.10 s** per asset
- Cost at the comparable Nebius L40S preemptible rate ($0.65/hr): marginal **$0.00236**/asset, fixed run cost $0.1509, projected **$0.0025**/asset at N = 1000 (N = 1: $0.1533, N = 10: $0.0175, N = 100: $0.0039)
- Actual spend: **$0** (free Colab); the dollar figures are projections at the Nebius rate, as the course FAQ allows for local runs

Notes: the first attempt crashed in the VAE decode (bf16 conv, cuDNN has no engine for it on T4) — fixed by keeping the VAE in float32 and enabling cuDNN benchmark (see commit history). The measured startup includes a few minutes between the setup cell and the run, so the fixed cost is on the high side; it barely moves the N = 1000 projection.
