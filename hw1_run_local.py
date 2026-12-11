"""Homework 1: GPU Media Worker — 10-asset run on a local GPU (Google Colab).

Run from a Colab notebook (GPU runtime). The notebook's setup cell must
first write /content/session_start.txt (time.time() at session start) so
startup can be measured, and clone the course repo:

    import time
    open('/content/session_start.txt', 'w').write(str(time.time()))
    !pip install -q diffusers transformers accelerate sentencepiece pydantic
    !git clone --depth 1 https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git

Then run this file (uploaded to /content):

    !PRICE_PER_HOUR=0.65 python hw1_run_local.py

What it does (one run, one startup, one model load, ten generations):
  1. Loads Sana once onto the Colab GPU with ImageGenerator.local() and
     times it (load_s — includes the first-time weights download).
  2. Generates 10 assets — the same character in 10 scenes, seed 7 —
     and records each generation latency.
  3. Writes metrics.json in the course format to /content/hw1_runs/<ts>/.
  4. Projects the cost per asset at N = 1, 10, 100, 1000 with
     common.calculate_cost() using PRICE_PER_HOUR.

Startup: time from session start (first cell) to the start of the model
load — i.e. runtime allocation + pip install + repo clone + imports.
That is the Colab analogue of the lesson-05 "Create -> container runs"
startup, and the script states it as such.

Price: PRICE_PER_HOUR is the rate for a comparable GPU in Nebius AI
Cloud (the course accepts local runs priced this way). Default 0.65 is
the preemptible L40S rate from Nebius docs (updated 2026-11-20);
check it is current before quoting the numbers.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

CODE_DIR = Path(
    "/content/production-ai-agents-for-media-generation"
    "/01-consistent-media-generation-on-serverless-gpus/code"
)
for p in (str(Path(__file__).resolve().parent), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import asset_record, calculate_cost, metrics, write_json  # noqa: E402
from image import ImageGenerator  # noqa: E402
from models import SANA  # noqa: E402

# --- Homework 1 creative idea -------------------------------------------------
# A storybook series starring Xiong Zai (熊仔), my white flat-faced cat:
# same character, ten scenes, one seed — the consistency experiment from
# lesson 02 step 7, reused as the Homework 1 asset set.
CHARACTER = (
    "a white flat-faced cat with big round copper eyes, a tiny pink nose "
    "and fluffy cream-white fur"
)
STYLE = "watercolor storybook illustration, soft painterly texture, no text"

SCENES = [
    "sitting in the snow under a starry night sky, gazing through a brass telescope",
    "sitting on a sunny beach by the sea, a small bucket and spade beside him",
    "sitting on a cozy living-room sofa beside a sleeping dog",
    "wearing a tiny red knitted scarf, decorating a Christmas tree with warm fairy lights",
    "sitting in front of a laptop, learning an online course",
    "sitting in a garden among tall sunflowers",
    "wearing a teal spacesuit, sitting on a moon rock with Earth in the dark sky",
    "sitting at a wooden desk with a stack of books and a teapot",
    "sitting in a pumpkin patch at autumn sunset",
    "curled up asleep on a window seat while rain runs down the glass",
]

SEED = 7


def main() -> None:
    import torch

    price_per_hour = float(os.getenv("PRICE_PER_HOUR", "0.65"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
    print(f"GPU: {gpu_name}")
    print(f"Price per hour (comparable Nebius GPU): ${price_per_hour} — check it is current")

    session_start = None
    stamp = Path("/content/session_start.txt")
    if stamp.is_file():
        session_start = float(stamp.read_text().strip())
    # NB: session_start.txt is written with time.time() in the notebook
    # setup cell, so load_start must use time.time() too — time.monotonic()
    # here used to give a hugely negative startup and crash calculate_cost.
    load_start = time.time()
    startup_s = (load_start - session_start) if session_start else 0.0
    print(f"Startup (session start -> load start): {startup_s:.1f} s")

    generator = ImageGenerator.local()
    # T4 fix (2026-12-10): on a Colab T4 the first generation crashed in the
    # VAE decode with "RuntimeError: GET was unable to find an engine to
    # execute this computation" — cuDNN has no engine for that bf16 conv on
    # sm75. The VAE itself warns its modules should stay in float32, so
    # keep the VAE in fp32 (the decode casts latents to the VAE dtype) and
    # let cuDNN autotune the remaining convs.
    torch.backends.cudnn.benchmark = True
    generator._pipe.vae.to(torch.float32)
    print("VAE cast to float32 (T4 workaround)")
    load_s = generator.load_s
    print(f"Model load: {load_s:.1f} s (includes first-time weights download)")

    folder = Path("/content/hw1_runs") / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Run folder: {folder}")

    latencies: list[float] = []
    assets = []
    for i, scene in enumerate(SCENES):
        prompt = f"{CHARACTER}. {scene}. {STYLE}"
        path = generator.generate_image(
            prompt, out=folder / f"asset-{i:02d}.png", seed=SEED
        )
        latencies.append(round(generator.last_s, 4))
        assets.append(asset_record(path))
        print(f"  asset {i:02d}: {generator.last_s:.2f} s -> {path.name}")

    median_s = statistics.median(latencies)
    print(f"Median generation time per asset: {median_s:.2f} s")
    print(f"All latencies (s): {latencies}")

    cost = calculate_cost(
        startup_s, load_s, latencies, price_per_hour,
        counts=(1, 10, 100, 1000),
    )
    print(json.dumps(cost, indent=2))

    m = metrics(
        {
            "model": generator.model,
            "prompt": f"{CHARACTER}. <10 scenes>. {STYLE}",
            "seed": SEED,
            "params": SANA.params,
            "scenes": SCENES,
        },
        mode="local",
    )
    m["env"]["gpu"] = gpu_name
    m["env"]["peak_vram_gb"] = generator.peak_vram_gb
    m["startup_s"] = round(startup_s, 4)
    m["ready_wait_s"] = None
    m["load_s"] = round(load_s, 4)
    m["latency_s"] = latencies
    m["assets"] = assets
    m["cost"] = {
        "price_per_hour_usd": price_per_hour,
        "price_basis": "comparable Nebius GPU rate (local Colab run is free)",
        "median_s": median_s,
        **cost,
    }
    m["status"] = "completed"
    write_json(folder / "metrics.json", m)
    print(f"Wrote {folder / 'metrics.json'}")
    print()
    print(f"ANSWER Q6 (median s per asset): {median_s:.2f}")
    print(f"ANSWER Q7 (projected USD per asset at N=1000): "
          f"{cost['projected_compute_usd_per_asset']['1000']:.4f}")


if __name__ == "__main__":
    main()
