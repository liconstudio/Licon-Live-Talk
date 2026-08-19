from __future__ import annotations

import struct
import threading
from dataclasses import dataclass

import numpy as np


_MEDIA_MAGIC = b"LTXM"
_MEDIA_VERSION = 1
# magic, version, channels, sample_rate, block_idx, absolute_frame_idx,
# absolute_audio_sample_start, audio_frames, jpeg_bytes, request_id
_MEDIA_HEADER = struct.Struct("<4sHHIIIQII12s")


def _aligned_size(size: int, alignment: int = 4) -> int:
    return (int(size) + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class MediaPacket:
    """One timestamped JPEG frame paired with its matching PCM interval."""

    request_id: str
    block_idx: int
    frame_idx: int
    sample_start: int
    sample_rate: int
    jpeg: bytes
    samples: np.ndarray  # float32 [samples, channels]


def pack_media_packet(
    *,
    request_id: str,
    block_idx: int,
    frame_idx: int,
    sample_start: int,
    sample_rate: int,
    jpeg: bytes,
    samples: np.ndarray | None,
) -> bytes:
    """Pack one independently recoverable A/V synchronization unit."""
    jpeg = bytes(jpeg)
    if not jpeg:
        raise ValueError("media packet requires a JPEG frame")
    if int(block_idx) < 0 or int(frame_idx) < 0 or int(sample_start) < 0:
        raise ValueError("media timeline indices must be non-negative")

    if samples is None:
        pcm = np.empty((0, 0), dtype=np.float32)
        sample_rate = 0
    else:
        pcm = np.asarray(samples, dtype=np.float32)
        if pcm.ndim == 1:
            pcm = pcm[:, None]
        if pcm.ndim != 2:
            raise ValueError(f"media audio samples must be [N,C], got {pcm.shape}")
        if pcm.shape[1] <= 0 or pcm.shape[1] > 8:
            raise ValueError(f"unsupported media audio channel count: {pcm.shape[1]}")
        if int(sample_rate) <= 0:
            raise ValueError(f"invalid media audio sample rate: {sample_rate}")
        pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32)

    request_bytes = str(request_id).encode("ascii", errors="ignore")[:12].ljust(12, b"\0")
    header = _MEDIA_HEADER.pack(
        _MEDIA_MAGIC,
        _MEDIA_VERSION,
        int(pcm.shape[1]),
        int(sample_rate),
        int(block_idx),
        int(frame_idx),
        int(sample_start),
        int(pcm.shape[0]),
        len(jpeg),
        request_bytes,
    )
    jpeg_padding = b"\0" * (_aligned_size(len(jpeg)) - len(jpeg))
    return header + jpeg + jpeg_padding + pcm.tobytes(order="C")


def unpack_media_packet(payload: bytes) -> MediaPacket:
    """Decode a packet for tests and diagnostics."""
    if len(payload) < _MEDIA_HEADER.size:
        raise ValueError("truncated media packet")
    (
        magic,
        version,
        channels,
        sample_rate,
        block_idx,
        frame_idx,
        sample_start,
        audio_frames,
        jpeg_size,
        raw_request,
    ) = _MEDIA_HEADER.unpack_from(payload)
    if magic != _MEDIA_MAGIC or version != _MEDIA_VERSION:
        raise ValueError("unsupported media packet")
    if channels > 8:
        raise ValueError(f"unsupported media channel count: {channels}")
    if channels == 0 and (sample_rate != 0 or audio_frames != 0):
        raise ValueError("silent media packet has inconsistent audio metadata")
    if channels > 0 and sample_rate <= 0:
        raise ValueError("media packet has invalid audio sample rate")
    padded_jpeg_size = _aligned_size(int(jpeg_size))
    expected = _MEDIA_HEADER.size + padded_jpeg_size + int(audio_frames) * int(channels) * 4
    if len(payload) != expected:
        raise ValueError(f"media packet length mismatch: expected {expected}, got {len(payload)}")

    jpeg_start = _MEDIA_HEADER.size
    jpeg_end = jpeg_start + int(jpeg_size)
    audio_start = jpeg_start + padded_jpeg_size
    if jpeg_end == jpeg_start:
        raise ValueError("media packet contains no JPEG data")
    if channels:
        pcm = np.frombuffer(payload, dtype="<f4", offset=audio_start)
        pcm = pcm.reshape(int(audio_frames), int(channels)).copy()
    else:
        pcm = np.empty((0, 0), dtype=np.float32)
    return MediaPacket(
        request_id=raw_request.rstrip(b"\0").decode("ascii"),
        block_idx=int(block_idx),
        frame_idx=int(frame_idx),
        sample_start=int(sample_start),
        sample_rate=int(sample_rate),
        jpeg=bytes(payload[jpeg_start:jpeg_end]),
        samples=pcm,
    )


class MediaHub:
    """Latest-only A/V fan-out: lagging clients skip stale audio and video together."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._sequence = 0
        self._packet: bytes | None = None

    def latest_sequence(self) -> int:
        with self._condition:
            return self._sequence

    def publish(self, **kwargs) -> int:
        packet = pack_media_packet(**kwargs)
        with self._condition:
            self._sequence += 1
            self._packet = packet
            self._condition.notify_all()
            return self._sequence

    def wait_next(self, after_sequence: int, timeout: float = 10.0) -> tuple[int, bytes | None]:
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._sequence > after_sequence,
                timeout=timeout,
            )
            if not ready:
                return after_sequence, None
            # Deliberately return only the newest complete A/V pair. Replaying
            # stale PCM after video has jumped to live is the desync failure we
            # must avoid.
            return self._sequence, self._packet
