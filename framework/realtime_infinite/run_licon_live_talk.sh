#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${LICON_PYTHON:-${BUNDLE_ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Python environment not found: %s\nRun: bash setup.sh\n' "${PYTHON_BIN}" >&2
  exit 1
fi

export PYTHONPATH="${SCRIPT_DIR}/..:${SCRIPT_DIR}/../packages/ltx-core/src:${SCRIPT_DIR}/../packages/ltx-causal/src:${SCRIPT_DIR}/../packages/ltx-pipelines/src:${SCRIPT_DIR}/../packages/ltx-kernels/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

exec "${PYTHON_BIN}" -m realtime_infinite.distributed_server \
  --base-checkpoint "${BUNDLE_ROOT}/runtime/licon_runtime_components_bf16.safetensors" \
  --generator-ckpt "${BUNDLE_ROOT}/generator/model.safetensors.index.json" \
  --gemma-path "${BUNDLE_ROOT}/gemma" \
  --dialogue-model-path "${BUNDLE_ROOT}/qwen" \
  --dialogue-max-chars 10 \
  --dialogue-max-new-tokens 16 \
  --dialogue-history-turns 4 \
  --num-gpus 8 \
  --worker-layout split4 \
  --height 704 \
  --width 704 \
  --num-frames 121 \
  --idle-num-frames 49 \
  --fps 24 \
  --num-frame-per-block 3 \
  --num-frame-per-block-first 4 \
  --denoising-step-list 1000,909,736,387,0 \
  --parallel-mode sp \
  --attention-backend sdpa \
  --attention-fallback error \
  --generator-quantization none \
  --anchor-kv-cache-size 2 \
  --startup-buffer-seconds 1.0 \
  --prompt-cache-size 16 \
  --image-cache-size 8 \
  --gemma-compact-multiple 64 \
  --session-cache-size 2 \
  --max-buffered-blocks 2 \
  --continuation-mode anchor_history \
  --idle-prompt "A calm, quiet close-up portrait of a girl listening attentively, with gently closed lips, a relaxed face, subtle blinking, and natural breathing." \
  --idle-prompt "A peaceful, quiet close-up portrait of a girl listening attentively, with gently closed lips, a relaxed face, subtle blinking, and natural breathing." \
  --host "${LICON_HOST:-0.0.0.0}" \
  --port "${LICON_PORT:-7861}" \
  --use-ema \
  --skip-terminal-context-refresh \
  --skip-history-prefix-decode \
  --concurrent-av-decode \
  --merge-idle-visible-blocks \
  --merge-user-visible-pairs \
  "$@"
