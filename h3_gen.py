"""Single-shot MiniMax-H3 CLI for a 16GB Tesla T4 (Colab / Kaggle).

Defaults (v3, verified 2026-12-19 on Kaggle dual T4 x2, 31GB RAM):
  mute=False (native synchronized audio), steps=4 (Turbo), 1344x768, 5s,
  one clear action per segment, fixed medium shot, exactly one SpongeBob
  and one Patrick (pink starfish, green shorts).
  H3_GROUP_STREAM_HOST=file, H3_GROUP_STREAM_RING=6.
  Pinned host residency is refused below 40GB available RAM (measured:
  30.8GB available on Kaggle), so file streaming + OS page cache is used;
  read-wait was 0.00s per transformer pass at RING=6.
  Measured GEN_SECONDS: seg1 7655, seg2 8452 (dual-GPU parallel),
  seg3 7793 (started on the freed GPU); avg_step 2479/2747/2524s,
  peak VRAM 12.79GB, audio_rms 0.050/0.039/0.056 (AAC 32kHz in mp4).

Run from the upstream checkout root (or set PYTHONPATH to it) so that
`core.runner` imports. Set H3_OUTPUT_DIR when /content is not writable
(e.g. Kaggle: H3_OUTPUT_DIR=/tmp/h3work/seg1/outputs).
"""
import argparse
import logging
import os
import resource
import shutil
import time
from pathlib import Path

PROMPT_TEMPLATE = (
    "3D animated cartoon, fixed camera, static medium shot, underwater "
    "sandy beach in Bikini Bottom, exactly two characters in frame: "
    "exactly one SpongeBob SquarePants, a yellow square sponge with big "
    "blue eyes, white shirt, red tie and brown square pants, and exactly "
    "one Patrick Star, a pink starfish with a pointed head and green "
    "shorts with purple flowers. No other characters, no duplicates, no "
    "extra limbs. Keep both characters fully visible, clearly separated, "
    "sharp clean shapes, simple background with one striped beach umbrella."
)

SEGMENT_PROMPTS = {
    "seg1": PROMPT_TEMPLATE + " They stand side by side facing the camera "
            "and wave one hand slowly at the camera. Audio: cheerful "
            "cartoon music and happy giggles, synchronized sound.",
    "seg2": PROMPT_TEMPLATE + " They stand side by side facing the camera "
            "and bow once slowly together. Audio: cheerful cartoon music, "
            "a soft drum roll and a playful pop, synchronized sound.",
    "seg3": PROMPT_TEMPLATE + " They turn to face each other and do one "
            "clear slow fist bump. Audio: cheerful cartoon music, a pop "
            "sound on the fist bump and happy laughter, synchronized sound.",
}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

for _k, _v in dict(
    H3_LOWVRAM="group",
    H3_GROUP_STREAM="own",
    H3_GROUP_STREAM_HOST="file",
    H3_ATTN_Q_CHUNK="256",
    H3_GROUP_STREAM_RING="6",
    H3_VAE_DECODER_RESIDENT="1",
    H3_LEAN_BLOCK="0",
    H3_TURBO_LORA="1",
    H3_TE_PROJ="NicoLab28/ClipProj-MiniMax-H3",
    H3_VIDEO_VAE_FP16="1",
).items():
    os.environ.setdefault(_k, _v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None,
                    help="prompt text; or use --segment seg1|seg2|seg3")
    ap.add_argument("--segment", choices=sorted(SEGMENT_PROMPTS), default=None,
                    help="use a built-in segment prompt template")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--steps", type=int, default=4,
                    help="turbo steps; scheduler requires >= 2 (default 4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mute", action="store_true",
                    help="disable native audio (default: audio on, mute=False)")
    ap.add_argument("--still", action="store_true",
                    help="single-frame sanity check (does not validate video VRAM)")
    a = ap.parse_args()
    prompt = a.prompt or (SEGMENT_PROMPTS[a.segment] if a.segment else None)
    if not prompt:
        ap.error("--prompt or --segment is required")

    import torch
    from core.runner import MiniMaxH3Runner

    kw = dict(prompt=prompt, height=a.height, width=a.width,
              seconds=a.seconds, num_inference_steps=a.steps, seed=a.seed,
              turbo=True, mute=a.mute, still=a.still)
    print("CONFIG", kw, flush=True)
    runner = MiniMaxH3Runner(Path(os.environ.get("H3_OUTPUT_DIR", "/content/h3/outputs")))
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
