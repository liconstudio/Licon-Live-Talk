"""Per-cache-slot bookkeeping for TetherCache."""
from __future__ import annotations

from typing import Optional

import torch


class TetherCacheState:
    __slots__ = (
        "name",
        "sink_size",
        "memory_size",
        "recent_size",
        "frame_seqlen",
        "cache_filled",
        "mem_occupancy",
        "mem_global_frame_index",
        "pending_evicted_k",
        "pending_evicted_v",
        "pending_evicted_global_lo",
        "pending_evicted_chunk_frames",
        "n_admissions",
        "n_rejections",
        "n_edits",
    )

    def __init__(
        self,
        name: str,
        sink_size: int,
        memory_size: int,
        recent_size: int,
        frame_seqlen: int,
    ):
        self.name = name
        self.sink_size = sink_size
        self.memory_size = memory_size
        self.recent_size = recent_size
        self.frame_seqlen = frame_seqlen

        self.cache_filled = False
        self.mem_occupancy = 0
        self.mem_global_frame_index: Optional[torch.Tensor] = None

        self.pending_evicted_k: Optional[torch.Tensor] = None
        self.pending_evicted_v: Optional[torch.Tensor] = None
        self.pending_evicted_global_lo: int = -1
        self.pending_evicted_chunk_frames: int = 0

        self.n_admissions = 0
        self.n_rejections = 0
        self.n_edits = 0

    def _ensure_index_buffer(self, device, dtype=torch.long) -> None:
        if self.memory_size <= 0:
            return
        if (
            self.mem_global_frame_index is None
            or self.mem_global_frame_index.device != device
        ):
            self.mem_global_frame_index = torch.full(
                (self.memory_size,), -1, dtype=dtype, device=device
            )

    def reset(self) -> None:
        self.cache_filled = False
        self.mem_occupancy = 0
        if self.mem_global_frame_index is not None:
            self.mem_global_frame_index.fill_(-1)
        self.pending_evicted_k = None
        self.pending_evicted_v = None
        self.pending_evicted_global_lo = -1
        self.pending_evicted_chunk_frames = 0
        self.n_admissions = 0
        self.n_rejections = 0
        self.n_edits = 0

    def __repr__(self) -> str:
        return (
            f"TetherCacheState({self.name}, "
            f"S={self.sink_size}, M={self.memory_size}, R={self.recent_size}, "
            f"filled={self.cache_filled}, "
            f"mem={self.mem_occupancy}/{self.memory_size})"
        )


class TetherRuntime:
    """Shared flag flipped by the inference pipeline around context refresh."""

    __slots__ = ("is_context_pass",)

    def __init__(self) -> None:
        self.is_context_pass = False
