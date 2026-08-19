#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV_BIN="${UV_BIN:-uv}"

if ! command -v "${UV_BIN}" >/dev/null 2>&1; then
  printf 'uv is required. Install it from https://docs.astral.sh/uv/ and rerun this script.\n' >&2
  exit 1
fi

export UV_PROJECT_ENVIRONMENT="${BUNDLE_ROOT}/.venv"
if [[ ! -x "${BUNDLE_ROOT}/.venv/bin/python" ]]; then
  "${UV_BIN}" venv --python 3.11 "${BUNDLE_ROOT}/.venv"
fi
"${UV_BIN}" pip install \
  --python "${BUNDLE_ROOT}/.venv/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  --index-strategy unsafe-best-match \
  -r "${BUNDLE_ROOT}/requirements.txt"

printf 'Environment ready. Start Licon Live Talk with: bash %s/run.sh\n' "${BUNDLE_ROOT}"
