"""Resident multi-segment MiniMax-H3 runner for a 16GB Tesla T4 (Colab).

One process, one runner instance: generate a still sanity check and then
several segments back-to-back, instead of paying Python + text-encoder +
VAE load time for every segment (measured: most of a 264.8s still test).
Segments that share a prompt also give the runner a chance to reuse
text-encoder work.

Run inside the upstream checkout (animede/Diffusers_minimax-h3 @ 247ebdd)
with its venv, after copying the 37GB prequant cache to local disk:
    models/prequant/transformer_int8/
    models/prequant/vae_decoder_fp16/

    export H3_ATTN_Q_CHUNK=256 H3_GROUP_STREAM_RING=3   # verified on T4
    venv/bin/python h3_resident.py

If a segment OOMs (e.g. you raised Q_CHUNK to 384/512 to test), it
retries once at the verified Q=256/RING=3 in the same process.
"""
import logging
import os
import shutil
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Env must be set before importing the runner; exported values win.
for _k, _v in dict(
    H3_LOWVRAM="group",
    H3_GROUP_STREAM="own",
    H3_GROUP_STREAM_HOST="file",  # bypass 40GB host-RAM guard w/ local prequant
    H3_ATTN_Q_CHUNK="256",
    H3_GROUP_STREAM_RING="3",
    H3_VAE_DECODER_RESIDENT="1",
    H3_LEAN_BLOCK="0",
    H3_TURBO_LORA="1",
    H3_TE_PROJ="NicoLab28/ClipProj-MiniMax-H3",
    H3_VIDEO_VAE_FP16="1",
).items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402
from core.runner import MiniMaxH3Runner  # noqa: E402

OUT_DIR = Path(os.environ.get("H3_OUT_DIR", "/content/drive/MyDrive"))
WIDTH, HEIGHT, SECONDS, SEED = 1344, 768, 5, 42
# steps=3 turbo = 2 denoise passes (~2246s each on T4, measured).
# steps=2 should halve that; validate quality before relying on it.
STEPS = int(os.environ.get("H3_STEPS", "3"))

# (tag, still, prompt, output filename) -- edit freely.
SEGMENTS = [
    ("STILL", True,
     "a paper boat floating on a calm blue sea at sunrise, cinematic",
     "colab-h3-still.mp4"),
    ("SEG1", False,
     "a paper boat floating on a calm blue sea at sunrise, cinematic",
     "colab-h3-seg1.mp4"),
    ("SEG2", False,
     "the paper boat sails through gentle waves toward a lighthouse",
     "colab-h3-seg2.mp4"),
    ("SEG3", False,
     "the paper boat reaches the lighthouse as the sun sets, warm light",
     "colab-h3-seg3.mp4"),
]

runner = MiniMaxH3Runner(Path("/content/h3/outputs"))


def gen(tag, still, prompt, out_name):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    r = runner.generate(prompt=prompt, height=HEIGHT, width=WIDTH,
                        seconds=SECONDS, num_inference_steps=max(STEPS, 2),
                        seed=SEED, turbo=True, mute=True, still=still)
    print(tag, "GEN_SECONDS", round(time.time() - t0, 1),
          "PEAK_VRAM_GB",
          round(torch.cuda.max_memory_allocated() / 1024**3, 2),
          "RESULT", r, flush=True)
    dst = OUT_DIR / out_name
    shutil.copyfile(Path(r["mp4_path"]), dst)  # save to Drive immediately
    print(tag, "OUTPUT", dst, dst.stat().st_size, flush=True)


for tag, still, prompt, out_name in SEGMENTS:
    try:
        gen(tag, still, prompt, out_name)
    except torch.OutOfMemoryError as e:
        print(tag, "OOM, retrying at Q=256/RING=3:", e, flush=True)
        torch.cuda.empty_cache()
        os.environ["H3_ATTN_Q_CHUNK"] = "256"
        os.environ["H3_GROUP_STREAM_RING"] = "3"
        gen(tag + "_FALLBACK", still, prompt, out_name)
