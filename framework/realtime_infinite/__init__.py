"""Latent-handoff pseudo-infinite realtime framework for causal LTX."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (
    PROJECT_ROOT,
    PROJECT_ROOT / "packages/ltx-causal/src",
    PROJECT_ROOT / "packages/ltx-core/src",
    PROJECT_ROOT / "packages/ltx-pipelines/src",
):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

del _path, _text
