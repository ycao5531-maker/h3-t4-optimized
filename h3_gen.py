"""Single-shot MiniMax-H3 CLI for a 16GB Tesla T4 (Colab).

Run inside the upstream checkout (animede/Diffusers_minimax-h3 @ 247ebdd)
with its venv, prequant cache on local disk under models/prequant/.
Env defaults below are the measured-working T4 config; anything exported
in the shell before Python starts overrides them.

Examples:
  venv/bin/python h3_gen.py --still --steps 2 --out /content/drive/MyDrive/still.mp4 --prompt "..."
  venv/bin/python h3_gen.py --width 1344 --height 768 --seconds 5 --steps 3 --seed 42 --out /content/drive/MyDrive/seg1.mp4 --prompt "..."
"""
import argparse
import logging
import os
import resource
import shutil
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

for _k, _v in dict(
    H3_LOWVRAM="group",
    H3_GROUP_STREAM="own",
    H3_GROUP_STREAM_HOST="file",
    H3_ATTN_Q_CHUNK="256",
    H3_GROUP_STREAM_RING="3",
    H3_VAE_DECODER_RESIDENT="1",
    H3_LEAN_BLOCK="0",
    H3_TURBO_LORA="1",
    H3_TE_PROJ="NicoLab28/ClipProj-MiniMax-H3",
    H3_VIDEO_VAE_FP16="1",
).items():
    os.environ.setdefault(_k, _v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--steps", type=int, default=3,
                    help="turbo steps; scheduler requires >= 2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--still", action="store_true",
                    help="single-frame sanity check (does not validate video VRAM)")
    a = ap.parse_args()

    import torch
    from core.runner import MiniMaxH3Runner

    kw = dict(prompt=a.prompt, height=a.height, width=a.width,
              seconds=a.seconds, num_inference_steps=a.steps, seed=a.seed,
              turbo=True, mute=True, still=a.still)
    print("CONFIG", kw, flush=True)
    runner = MiniMaxH3Runner(Path("/content/h3/outputs"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    r = runner.generate(**kw)
    print("RESULT", r, flush=True)
    print("GEN_SECONDS", round(time.time() - t0, 1), flush=True)
    print("PEAK_VRAM_GB",
          round(torch.cuda.max_memory_allocated() / 1024**3, 2), flush=True)
    print("PEAK_RAM_GB",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
          flush=True)
    dst = Path(a.out)
    shutil.copyfile(Path(r["mp4_path"]), dst)
    print("OUTPUT", dst, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
