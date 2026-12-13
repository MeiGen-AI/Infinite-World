# Infinite-World inference on Jittor

A Jittor reimplementation of the inference pipeline of
[MeiGen-AI/Infinite-World](https://github.com/MeiGen-AI/Infinite-World)
(ICML 2026). It lives in the `jittor/` subdirectory of the repo, next to the
original PyTorch implementation (`infworld/`, `scripts/`). No PyTorch is used
at runtime except to read the original checkpoints
(`torch.load(..., weights_only=True)` once per file).

Pipeline: condition image -> Wan2.1 causal video VAE latent -> umT5-XXL text
encoder -> action-conditioned Wan DiT (flow matching, CFG 5.0, shift 7,
reversed velocity, 30 steps) -> 13 chunks x 81 frames -> VAE decode -> mp4.

## Layout

```
jittor/                       # this directory (Jittor port, self-contained)
  infer.py                 # entrypoint (mirrors scripts/infworld_inference.py)
  run_infer.sh             # wrapper with the required env vars
  infworld_jt/
    ops.py                 # Conv3d/Conv1d, chunked attention (fp16 tensor cores), RoPE
    vae.py                  # Wan2.1 causal VAE + wrapper, frame-cached decode
    umt5.py                 # umT5-XXL encoder + HuggingfaceTokenizer
    dit.py                  # WanModel: 30 blocks, action embed, temporal latent encoder
    scheduler.py            # RFlowScheduler
    utils.py                # checkpoint loading, bucket resize/crop, video save
```

## Requirements

- CUDA GPU with enough VRAM for the 3 models. Weights are kept in fp32:
  umT5 ~23 GB, DiT ~5.2 GB, VAE ~0.5 GB, plus activations (tens of GB at
  448x896). An 80 GB GPU is comfortable.
- cuDNN **8** (the Jittor build uses the legacy v7/v8 APIs). On a system with
  cuDNN 9 only, install the cuDNN 8 tar for your CUDA version and make its
  headers/libs visible to the toolkit, e.g.:

  ```bash
  tar -xJf cudnn-linux-x86_64-8.9.7.29_cuda12-archive.tar.xz -C /opt/cudnn8 --strip-components=1
  cp /opt/cudnn8/include/*.h /usr/local/cuda/include/
  cp -a /opt/cudnn8/lib/libcudnn*.so* /usr/local/cuda/lib64/
  ldconfig
  ```

- `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` when importing
  Jittor with this Python build.

## Checkpoints

Downloaded from `MeiGen-AI/Infinite-World` (or the Wan2.1 releases) into
`/dev/shm/infinite_world/checkpoints` by default:

```
infinite_world_model.ckpt
models/Wan2.1_VAE.pth
models/models_t5_umt5-xxl-enc-bf16.pth
models/google/umt5-xxl/{tokenizer.json,spiece.model,tokenizer_config.json,...}
```

`INFWORLD_CKPT_ROOT` overrides the directory used by `run_infer.sh`.

## Run

```bash
# quick smoke test: 1 chunk, 4 denoising steps
bash run_infer.sh --num-chunks 1 --steps 4 --output outputs/smoke

# full demo: 13 chunks x 81 frames, 30 steps (long; hours on one GPU)
bash run_infer.sh
```

Useful flags: `--image`, `--actions`, `--prompt`, `--num-chunks`, `--steps`,
`--cfg`, `--shift`, `--seed`, `--height/--width` (bypass aspect bucket),
`--output` (path stem; `.mp4` is appended), `--fps`, `--high-quality`.

## Parity check

`parity_check.py` runs the VAE and the DiT forward with identical weights and
inputs in PyTorch and Jittor and reports the numerical difference. The
reference DiT imports flash-attn; the script injects a small
`flash_attn_varlen_func` stub backed by torch SDPA, so exact equality is not
expected (the reference itself runs bf16 attention):

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
    python parity_check.py            # add --skip-vae / --skip-dit to narrow
```

Last measured on an A800 with fp32 weights:

| check        | max abs diff | cosine   |
|--------------|--------------|----------|
| vae.encode   | 5.3e-4       | 1.000000 |
| vae.decode   | 1.3e-3       | 1.000000 |
| dit.forward  | 1.3e-1       | 0.999928 |
| dit.forward_long (81-frame cond, sliding-window re-encode) | 2.4e-1 | 0.999902 |

The DiT delta is accumulated fp32-vs-bf16 drift (~5e-4 relative per block,
growing ~1.1x per layer over 30 blocks), not a structural mismatch; the
long-condition case shows the same growth over the sliding-window re-encode.
The text encoder is checked the same way by hand (cos ~0.9992 vs the bf16
checkpoint, identical token ids/masks).

A 1-chunk / 4-step smoke run (`outputs/smoke.mp4`, 81 frames) took ~2.5 min
on an A800 and produces a coherent continuation of the condition image; a
2-chunk run (161 frames) takes ~4 min and exercises the growing-buffer VAE
re-encode and the long-condition path.

The full 13-chunk / 30-step demo (`outputs/infworld_jt.mp4`, 1041 frames at
448x896) completed in 7 h 20 min on one A800: chunk 1 took 811 s, growing to
~963/1280/1574 s for chunks 2-4 (shape-driven JIT compilation and the growing
buffer encode), then a steady ~2400 s per chunk.

## Performance notes

- Attention is exact (no flash-attn dependency). Query blocks are chunked to
  bound score memory (`INFWORLD_ATTN_BUDGET`, default 2^28 elements ~ 1 GiB).
- The QK^T and PV products run in fp16 on tensor cores (the reference runs
  bf16 flash-attention), while softmax and all other ops stay fp32. Set
  `INFWORLD_ATTN_FP16=0` to force fp32 attention (much slower).
- The DiT sequence for 448x896 is ~36k tokens for the first chunk and ~66k
  tokens once the sliding-window latent encoder kicks in (condition latent
  > 80 frames), so one denoising step costs hundreds of GFLOPs; a 30-step
  chunk takes tens of minutes on an A800. The original demo targets
  multi-GPU runs.
- VAE encode is recomputed over the growing frame buffer every chunk, exactly
  like the reference script; decode is frame-cached and causal.