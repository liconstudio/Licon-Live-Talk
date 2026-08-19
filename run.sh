#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for required in \
  "${BUNDLE_ROOT}/runtime/licon_runtime_components_bf16.safetensors" \
  "${BUNDLE_ROOT}/generator/model.safetensors.index.json" \
  "${BUNDLE_ROOT}/gemma/model.safetensors.index.json" \
  "${BUNDLE_ROOT}/qwen/model.safetensors.index.json"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Missing required asset: %s\n' "${required}" >&2
    exit 1
  fi
done

exec bash "${BUNDLE_ROOT}/framework/realtime_infinite/run_licon_live_talk.sh" "$@"
