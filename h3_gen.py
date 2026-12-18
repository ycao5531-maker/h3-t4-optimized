"""Single-shot MiniMax-H3 CLI for a 16GB Tesla T4 (Colab / Kaggle).

Run inside the upstream checkout (animede/Diffusers_minimax-h3 @ 247ebdd)
with its venv, prequant cache on local disk under models/prequant/.
Env defaults below are the measured-working T4 config; anything exported
in the shell before Python starts overrides them.

Defaults (v2): native audio ON (mute=False), turbo steps=4.
steps=2 was measured too blurry / character identity drift on Kaggle T4x2;
steps=4 costs 3 denoise passes. Use --mute only for silent previews.

Prompt template (one clear action per segment, pin character identity):
  PROMPT_TEMPLATE + " <single action>. Audio: <music/sfx>, synchronized sound."

Examples:
  venv/bin/python h3_gen.py --still --steps 2 --out /content/drive/MyDrive/still.mp4 --prompt "..."
  venv/bin/python h3_gen.py --width 1344 --height 768 --seconds 5 --steps 4 --seed 42 --out /content/drive/MyDrive/seg1.mp4 --prompt "..."
"""
import argparse
import logging
import os
import resource
import shutil
import time
from pathlib import Path

PROMPT_TEMPLATE = (
    "3D animated cartoon, fixed camera, static medium shot, underwater sandy "
    "beach in Bikini Bottom, exactly two characters in frame: exactly one "
    "SpongeBob SquarePants, a yellow square sponge with big blue eyes, white "
    "shirt, red tie and brown square pants, and exactly one Patrick Star, a "
    "pink starfish with a pointed head and green shorts with purple flowers. "
    "No other characters, no duplicates, no extra limbs. Keep both characters "
    "fully visible, clearly separated, sharp clean shapes, simple background "
    "with one striped beach umbrella."
)

SEGMENT_PROMPTS = {
    "seg1": PROMPT_TEMPLATE + " They face each other in playful karate stances and bow once, ready for a friendly match. Audio: cheerful cartoon music, a drum roll and a playful hya shout, synchronized sound.",
    "seg2": PROMPT_TEMPLATE + " They tumble together in one slow playful roll and bump into the beach umbrella, which flips over. Audio: cheerful cartoon music, rolling boing sounds, a soft thump and giggles, synchronized sound.",
    "seg3": PROMPT_TEMPLATE + " They do one clear fist bump, then laugh together with big smiles. Audio: cheerful cartoon music, a pop sound on the fist bump and happy laughter, synchronized sound.",
}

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
