"""Load architecture metadata from LTX safetensors checkpoints."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from safetensors import safe_open


@lru_cache(maxsize=8)
def load_checkpoint_metadata(checkpoint_path: str) -> dict[str, str]:
    with safe_open(checkpoint_path, framework="pt") as handle:
        return handle.metadata() or {}


def load_checkpoint_config(checkpoint_path: str) -> dict[str, Any]:
    metadata = load_checkpoint_metadata(checkpoint_path)
    config_text = metadata.get("config", "{}")
    return json.loads(config_text)


def load_transformer_config(checkpoint_path: str) -> dict[str, Any]:
    return load_checkpoint_config(checkpoint_path).get("transformer", {})


def get_model_version(checkpoint_path: str) -> str:
    return load_checkpoint_metadata(checkpoint_path).get("model_version", "")


def is_ltx23_checkpoint(checkpoint_path: str) -> bool:
    return get_model_version(checkpoint_path).startswith("2.3")
