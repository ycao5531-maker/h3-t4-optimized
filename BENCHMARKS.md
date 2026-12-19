# Benchmarks — MiniMax-H3 on free Colab Tesla T4

Hardware: Tesla T4, 15360MiB, driver 580.82.07, CUDA 13.0, torch 2.9.0+cu128.
Host: 12.67GB RAM, 112.64GB disk. Upstream: animede/Diffusers_minimax-h3 @ 247ebdd.
All runs 1344x768, seed 42, turbo, mute, unless noted. Env exported before Python start.

## Setup

| Step | Time |
|---|---|
| Copy 37GB prequant cache Drive -> local disk | 9m34s |
| Dependency install (parallel with copy) | 10m14s, exit 0 |

## Runs

| # | Kind | steps | Q_CHUNK | RING | VAE resident | Result |
|---|---|---|---|---|---|---|
| 1 | still | 1 | 1024 | 6 | yes | FAIL fast: scheduler requires num_inference_steps >= 2 |
| 2 | still | 2 | 1024 | 6 | yes | OK: GEN 264.8s incl. load, peak VRAM 7.71GB, peak RAM 6.5GB, out 391,302 B |
| 3 | video 5s | 3 | 1024 | 6 | yes | OOM 58s: alloc 8.07GiB, free 5.03GiB, process 9.52GiB |
| 4 | video 5s | 3 | 512 | 6 | yes | OOM 54s: alloc 4.03GiB, free 2.07GiB, process 12.49GiB |
| 5 | video 5s | 3 | 512 | 1 | no | OOM 53s: alloc 4.04GiB, free 2.07GiB |
| 6 | video 5s | 3 | 256 | 3 | yes | OK: GEN 4749.1s, peak VRAM 12.76GB, peak RAM 7.31GB, out 1,807,886 B |

Common env for all: H3_LOWVRAM=group H3_GROUP_STREAM=own H3_GROUP_STREAM_HOST=file
H3_LEAN_BLOCK=0 H3_TURBO_LORA=1 H3_TE_PROJ=NicoLab28/ClipProj-MiniMax-H3 H3_VIDEO_VAE_FP16=1.
Without H3_GROUP_STREAM_HOST=file the runner refuses to start on 12.67GB host RAM
(guard requires 40GB unless the prequant int8 cache is streamed from local files).

## Where the time goes (run 6)

- Denoise: 2 passes for steps=3 turbo. Pass 1 transformer file-streaming 2246.39s,
  of which 1.97s waiting for reads (987ms/unit). Refiner pass ~6.77s.
- GPU during denoise: 100% util, 14859MiB used. Compute-bound, not IO-bound.
- Conclusion: page-cache pre-reading of weights can save at most ~2s per pass
  (~0.1%); not worth it on a 12.67GB-RAM VM. Larger RING / FF chunk likewise
  only add resident VRAM.
- Attention chunk allocation is linear in Q_CHUNK: 256->2.02GiB, 512->4.03GiB,
  1024->8.07GiB. With peak already 12.76GB allocated at Q=256, Q=384 (+1.01GiB)
  is predicted to OOM on a 15360MiB card; Q=512 is measured OOM.
- A still test does not validate video memory: still peak 7.71GB vs video 12.76GB.

## Predicted, not yet validated

- steps 3 -> 2: 2 denoise passes -> 1, segment ~79min -> ~42min. The Colab GPU
  usage quota ran out mid-way through segment 2 of a 3-segment job, so this and
  the resident multi-segment script still need an end-to-end validation run.
- Resident process saves per-segment Python/TE/VAE reload (most of the 264.8s
  still time was load), i.e. roughly 3-4 minutes per extra segment.

## Kaggle dual T4, v3 defaults (2026-12-19, measured)

Hardware: 2x Tesla T4 15GB, 31GB RAM (30.8GB available), 4 CPU. Upstream @ 247ebdd.
Config: mute=False (native audio), steps=4 turbo (3 denoise passes), 1344x768, 5s,
seed 42, Q_CHUNK=256, HOST=file, RING=6, VAE resident. One clear action per segment,
fixed medium shot, exactly one SpongeBob + one Patrick (pink starfish, green shorts).
Prepare (download + prequant): 17m16s. Pinned host residency: refused by guard
(requires >=40GB available RAM). Still test steps=2: RING=3 denoise 221.4s
(read-wait 105.5s) vs RING=6 denoise 220.4s (read-wait 61.5s).

| Segment | Placement | GEN_SECONDS | avg_step | decode | peak VRAM | audio_rms | out bytes |
|---|---|---|---|---|---|---|---|
| seg1 wave | GPU0, parallel | 7655 | 2479s | 167s | 12.79GB | 0.050 | 1,247,066 |
| seg2 bow | GPU1, parallel | 8452 | 2747s | 170s | 12.79GB | 0.039 | 1,240,427 |
| seg3 fist bump | GPU0 after seg1 | 7793 | 2524s | 168s | 12.79GB | 0.056 | 1,315,369 |

- Transformer pass read-wait: 0.00s at RING=6 with warm OS page cache (26GiB buff/cache);
  compute-bound on T4. Dual-GPU parallel contention costs ~5-10% per pass vs single.
- Output: h264 1344x768 24fps 5.17s + AAC 32kHz native audio track in every segment.
- Frame QA (1s/2.5s/4.5s): exactly one SpongeBob and one Patrick in all frames,
  actions readable, no duplicates; seg2 has a mid-segment push-in, back to medium by 4.5s.
- Wall clock: seg1+seg2 parallel batch ~2h24m, seg3 pipelined on the freed GPU ~2h10m.
