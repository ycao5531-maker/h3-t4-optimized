# h3-t4-optimized

MiniMax-H3 on a free Colab Tesla T4 (16GB): low-VRAM configs, a resident multi-segment script, and measured benchmarks.

No model weights, no secrets, no personal data in this repo — only scripts and notes. Upstream runner: animede/Diffusers_minimax-h3 @ 247ebdd.

## Verified working config (1344x768, 5s, turbo, seed 42)

Export these **before** starting Python (the runner reads them at import/init):

```bash
export H3_LOWVRAM=group
export H3_GROUP_STREAM=own
export H3_GROUP_STREAM_HOST=file   # required: bypasses the 40GB host-RAM guard when the prequant int8 cache is on local disk
export H3_ATTN_Q_CHUNK=256
export H3_GROUP_STREAM_RING=3
export H3_VAE_DECODER_RESIDENT=1
export H3_LEAN_BLOCK=0
export H3_TURBO_LORA=1
export H3_TE_PROJ=NicoLab28/ClipProj-MiniMax-H3
export H3_VIDEO_VAE_FP16=1
```

Prequant cache layout on local disk (37GB, copy from Drive first — Drive FUSE is too slow to stream from):

```
/content/h3/models/prequant/transformer_int8/
/content/h3/models/prequant/vae_decoder_fp16/
```

## Measured results (Tesla T4 15360MiB, driver 580.82.07, torch 2.9.0+cu128)

| Test | Config | Result |
|---|---|---|
| still 1344x768, steps=1 | Q=1024 RING=6 | rejected: scheduler requires num_inference_steps >= 2 |
| still 1344x768, steps=2 | Q=1024 RING=6 VAE resident | OK, GEN 264.8s incl. load, peak VRAM 7.71GB, peak RAM 6.5GB |
| video 1344x768 5s steps=3 | Q=1024 RING=6 | OOM in 58s: tried to allocate 8.07GiB, 5.03GiB free |
| video 1344x768 5s steps=3 | Q=512 RING=6 | OOM in 54s: tried to allocate 4.03GiB, 2.07GiB free |
| video 1344x768 5s steps=3 | Q=512 RING=1 VAE not resident | OOM in 53s: tried to allocate 4.04GiB, 2.07GiB free |
| video 1344x768 5s steps=3 | **Q=256 RING=3 VAE resident** | **OK, GEN 4749.1s, peak VRAM 12.76GB, peak RAM 7.31GB, output 1,807,886 bytes** |

Denoise detail for the OK run: 2 passes (steps=3 turbo), pass 1 transformer file-streaming 2246.39s of which only 1.97s waiting for reads (987ms/unit) — disk/page-cache is not the bottleneck; GPU compute is (100% util, 14859MiB used). Pre-reading weights into page cache therefore saves ~0.1% and is not worth evicting other caches on a 12.67GB-RAM Colab VM.

Setup timings: Drive->local copy of the 37GB prequant cache 9m34s; dependency install 10m14s (parallel with the copy).

## Speed ideas, honestly assessed

- `steps 3 -> 2`: the only big lever. steps=3 runs 2 denoise passes (~2246s each); steps=2 should run 1 pass, roughly halving segment time (~79min -> ~42min), at some quality cost. Not yet validated end-to-end (Colab GPU quota ran out mid-run).
- `Q_CHUNK 256 -> 384/512`: attention chunk allocation scales linearly (256->2.02GiB, 512->4.03GiB, 1024->8.07GiB). Peak VRAM at Q=256 is already 12.76GB allocated / 14859MiB used, so Q=384 (+~1.01GiB) is predicted to OOM; Q=512 measured OOM. A still-image test does **not** validate this — still peak was only 7.71GB because the token count is far smaller than a 5s clip.
- `RING 3 -> 4..6` and larger FF chunk: more resident buffers, more VRAM, and read-wait is already 1.97s/pass, so no expected gain on T4.
- Resident process (`h3_resident.py`): one runner instance generates still + segments back-to-back, avoiding a fresh Python/TE/VAE load per segment (the still test spent most of its 264.8s loading). Same-prompt segments also give the runner a chance to reuse text-encoder work. Includes automatic OOM fallback to Q=256/RING=3.

## Files

- `h3_gen.py` — single-shot CLI (still or one segment), env defaults baked in.
- `h3_resident.py` — resident multi-segment runner with OOM fallback; edit the segment list at the bottom.
- `BENCHMARKS.md` — raw numbers and failure log.

## Colab gotchas

- Free Colab disconnects on idle/long sessions and enforces a GPU usage quota; a 3x5s 1344x768 job at ~79min/segment can exceed one session. Save every segment to Drive immediately, and prefer steps=2.
- `H3_GROUP_STREAM_HOST=file` + prequant cache on local disk is what makes group streaming fit in 12.67GB host RAM at all.

## v3 defaults (2026-12-19, Kaggle dual T4 verified)

- `mute=False` native synchronized audio (AAC 32kHz track; do not mute),
  `steps=4` turbo, 1344x768, 5s per segment, seed 42.
- `H3_GROUP_STREAM_HOST=file`, `H3_GROUP_STREAM_RING=6` (supersedes RING=3 above;
  still read-wait 105.5s -> 61.5s, video pass read-wait 0.00s with warm page cache).
  Pinned host residency needs >=40GB available RAM; Kaggle 31GB is refused by the guard.
- Prompt template (in `h3_gen.py` PROMPT_TEMPLATE / SEGMENT_PROMPTS): fixed camera,
  static medium shot, exactly one SpongeBob and one Patrick (pink starfish, green
  shorts), no duplicates/extra limbs, ONE clear action per segment
  (seg1 wave, seg2 bow once, seg3 one fist bump), explicit `Audio: ... synchronized sound.`
- Measured: GEN 7655s / 8452s (dual-GPU parallel) / 7793s (pipelined),
  avg_step 2479/2747/2524s, peak VRAM 12.79GB. See BENCHMARKS.md.
