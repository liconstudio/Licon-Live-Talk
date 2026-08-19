"""TetherCache configuration for LTX causal AV inference.

A fixed cache budget K (latent frames) is split into three contiguous
regions inside the KV tensor:

    [ S  sink ][ M  memory ][ R  recent ]
    |<------- K = S + M + R ----------->|

* sink (S) — first S frames; frozen anchors that never evict.
* memory (M) — GRAB-managed long-range slots.
* recent (R) — FIFO recent frames (must be >= largest chunk size).

Audio budgets are derived from the video budget via the 25/3 latent
alignment ratio used by LTX AV blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


# Steady-state audio latent frames per video latent frame (25 audio / 3 video).
_AUDIO_PER_VIDEO = 25
_VIDEO_PER_BLOCK = 3


@dataclass
class TetherCacheConfig:
    # --- Video cache geometry (latent frames) ------------------------------
    budget_size: int = 21
    sink_size: int = 3
    recent_size: int = 4
    memory_size: Optional[int] = None

    # --- Audio cache geometry (optional overrides; else derived) -----------
    audio_budget_size: Optional[int] = None
    audio_sink_size: Optional[int] = None
    audio_recent_size: Optional[int] = None
    audio_memory_size: Optional[int] = None

    # --- GRAB --------------------------------------------------------------
    alpha: float = 0.35
    score_temperature: float = 1.0

    # --- TAME --------------------------------------------------------------
    tau: float = 0.35

    # --- Misc --------------------------------------------------------------
    verbose: bool = False

    def resolved_memory_size(self) -> int:
        if self.memory_size is not None:
            return int(self.memory_size)
        return int(self.budget_size - self.sink_size - self.recent_size)

    def video_geometry(self) -> Tuple[int, int, int, int]:
        """Return (K, S, M, R) for video caches."""
        m = self.resolved_memory_size()
        return self.budget_size, self.sink_size, m, self.recent_size

    def audio_geometry(self) -> Tuple[int, int, int, int]:
        """Return (K, S, M, R) for audio caches.

        Derived from video geometry so a video window of K frames covers
        roughly the same wall-clock span in audio latent frames. ``recent``
        is at least 26 so Block-0's 26-frame audio chunk always fits.
        """
        if (
            self.audio_budget_size is not None
            and self.audio_sink_size is not None
            and self.audio_recent_size is not None
        ):
            k = int(self.audio_budget_size)
            s = int(self.audio_sink_size)
            r = int(self.audio_recent_size)
            m = (
                int(self.audio_memory_size)
                if self.audio_memory_size is not None
                else k - s - r
            )
            return k, s, m, r

        k_v, s_v, m_v, r_v = self.video_geometry()
        # Scale by 25/3 and ceil; force recent >= first-block audio (26).
        def _scale(n: int) -> int:
            return max(1, (n * _AUDIO_PER_VIDEO + _VIDEO_PER_BLOCK - 1) // _VIDEO_PER_BLOCK)

        s = _scale(s_v)
        r = max(26, _scale(r_v))
        m = _scale(m_v)
        k = s + m + r
        if self.audio_budget_size is not None:
            k = int(self.audio_budget_size)
            m = k - s - r
        return k, s, m, r

    def __post_init__(self) -> None:
        if self.sink_size < 0:
            raise ValueError(f"sink_size must be >= 0, got {self.sink_size}")
        if self.recent_size < 1:
            raise ValueError(
                f"recent_size must be >= 1, got {self.recent_size}"
            )
        if self.budget_size <= 0:
            raise ValueError(f"budget_size must be > 0, got {self.budget_size}")
        m = self.resolved_memory_size()
        if m < 0:
            raise ValueError(
                f"memory_size = budget - sink - recent = {m} < 0"
            )
        if self.budget_size != self.sink_size + m + self.recent_size:
            raise ValueError(
                f"budget_size ({self.budget_size}) != "
                f"sink ({self.sink_size}) + memory ({m}) + "
                f"recent ({self.recent_size})"
            )
        if not (0.0 <= self.tau <= 1.0):
            raise ValueError(f"tau must be in [0, 1], got {self.tau}")
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")
        if self.score_temperature <= 0.0:
            raise ValueError(
                f"score_temperature must be > 0, got {self.score_temperature}"
            )
        # Validate derived audio geometry.
        k_a, s_a, m_a, r_a = self.audio_geometry()
        if m_a < 0 or k_a != s_a + m_a + r_a:
            raise ValueError(
                f"Invalid audio geometry K={k_a} S={s_a} M={m_a} R={r_a}"
            )
