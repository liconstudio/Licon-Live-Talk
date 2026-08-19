from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Protocol

import numpy as np


@dataclass(frozen=True)
class FrameBatch:
    """One decoded causal block, stored only in memory."""

    request_id: str
    block_idx: int
    frames: np.ndarray  # uint8 [T,H,W,3]
    audio_samples: np.ndarray | None = None  # float32 [samples,channels]
    audio_sample_rate: int = 0
    generation_s: float = 0.0
    decode_s: float = 0.0
    audio_decode_s: float = 0.0
    segment_index: int = 0
    segment_block_idx: int = 0
    latent_handoff: bool = False


class StreamingBackend(Protocol):
    fps: float
    total_blocks: int
    continuation_blocks: int
    user_command_frames: int
    idle_command_frames: int
    idle_prompts: tuple[str, ...]
    dialogue_enabled: bool
    dialogue_model_name: str
    dialogue_max_chars: int

    def generate_dialogue(
        self,
        message: str,
        *,
        session_id: str,
    ) -> dict[str, Any]:
        """Generate a short reply and the wrapped LTX video prompt."""

    def preencode_reference(self, image_bytes: bytes) -> dict[str, object]:
        """Populate any native reference-image latent cache without generating frames."""

    def generate(
        self,
        prompt: str,
        request_id: str,
        image_bytes: bytes,
        image_strength: float = 1.0,
    ) -> Iterator[FrameBatch]:
        """Yield decoded frame batches without writing media files."""

    def generate_segment(
        self,
        prompt: str,
        request_id: str,
        image_bytes: bytes = b"",
        image_strength: float = 1.0,
        *,
        session_id: str,
        continue_session: bool,
        segment_index: int,
        block_offset: int,
        target_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        """Yield one initial or latent-handoff continuation segment."""
