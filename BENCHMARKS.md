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
