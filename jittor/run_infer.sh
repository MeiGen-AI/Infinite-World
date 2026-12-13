#!/usr/bin/env bash
# Infinite-World inference on Jittor.
# Usage: bash run_infer.sh [infer.py args...]
#   e.g. bash run_infer.sh --num-chunks 1 --steps 4
set -euo pipefail
cd "$(dirname "$0")"

# Jittor's JIT compiler needs the newer libstdc++ on this box.
export LD_PRELOAD="${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libstdc++.so.6}"
# Peak elements per attention score chunk (fp32). 2^28 ~ 1 GiB.
export INFWORLD_ATTN_BUDGET="${INFWORLD_ATTN_BUDGET:-268435456}"

CKPT_ROOT="${INFWORLD_CKPT_ROOT:-/dev/shm/infinite_world/checkpoints}"

exec python infer.py \
  --checkpoint "$CKPT_ROOT/infinite_world_model.ckpt" \
  --vae-pth "$CKPT_ROOT/models/Wan2.1_VAE.pth" \
  --t5-pth "$CKPT_ROOT/models/models_t5_umt5-xxl-enc-bf16.pth" \
  --tokenizer-path "$CKPT_ROOT/models/google/umt5-xxl" \
  "$@"