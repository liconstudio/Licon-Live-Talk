from __future__ import annotations

import base64
import hashlib
import struct
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


_AUDIO_MAGIC = b"LTXA"
_AUDIO_VERSION = 1
_AUDIO_HEADER = struct.Struct("<4sHHIII12s")
_WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


@dataclass(frozen=True)
class AudioPacket:
    request_id: str
    block_idx: int
    sample_rate: int
    samples: np.ndarray  # float32 [samples, channels]


def pack_audio_packet(
    *,
    request_id: str,
    block_idx: int,
    sample_rate: int,
    samples: np.ndarray,
) -> bytes:
    """Pack one interleaved float32 PCM block for the browser."""
    pcm = np.asarray(samples, dtype=np.float32)
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    if pcm.ndim != 2:
        raise ValueError(f"audio samples must be [N,C], got {pcm.shape}")
    if pcm.shape[1] <= 0 or pcm.shape[1] > 8:
        raise ValueError(f"unsupported audio channel count: {pcm.shape[1]}")
    if int(sample_rate) <= 0:
        raise ValueError(f"invalid audio sample rate: {sample_rate}")

    pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32)
    request_bytes = str(request_id).encode("ascii", errors="ignore")[:12].ljust(12, b"\0")
    header = _AUDIO_HEADER.pack(
        _AUDIO_MAGIC,
        _AUDIO_VERSION,
        int(pcm.shape[1]),
        int(sample_rate),
        int(block_idx),
        int(pcm.shape[0]),
        request_bytes,
    )
    return header + pcm.tobytes(order="C")


def unpack_audio_packet(payload: bytes) -> AudioPacket:
    """Decode the in-memory protocol; used by tests and diagnostics."""
    if len(payload) < _AUDIO_HEADER.size:
        raise ValueError("truncated audio packet")
    magic, version, channels, sample_rate, block_idx, frames, raw_request = _AUDIO_HEADER.unpack_from(payload)
    if magic != _AUDIO_MAGIC or version != _AUDIO_VERSION:
        raise ValueError("unsupported audio packet")
    expected = _AUDIO_HEADER.size + int(frames) * int(channels) * 4
    if len(payload) != expected:
        raise ValueError(f"audio packet length mismatch: expected {expected}, got {len(payload)}")
    pcm = np.frombuffer(payload, dtype="<f4", offset=_AUDIO_HEADER.size)
    pcm = pcm.reshape(int(frames), int(channels)).copy()
    return AudioPacket(
        request_id=raw_request.rstrip(b"\0").decode("ascii"),
        block_idx=int(block_idx),
        sample_rate=int(sample_rate),
        samples=pcm,
    )


class AudioHub:
    """Bounded in-memory fan-out for generated PCM blocks."""

    def __init__(self, max_packets: int = 64) -> None:
        self._condition = threading.Condition()
        self._sequence = 0
        self._packets: deque[tuple[int, bytes]] = deque(maxlen=max(1, int(max_packets)))

    def latest_sequence(self) -> int:
        with self._condition:
            return self._sequence

    def publish(
        self,
        *,
        request_id: str,
        block_idx: int,
        sample_rate: int,
        samples: np.ndarray,
    ) -> int:
        packet = pack_audio_packet(
            request_id=request_id,
            block_idx=block_idx,
            sample_rate=sample_rate,
            samples=samples,
        )
        with self._condition:
            self._sequence += 1
            self._packets.append((self._sequence, packet))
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
            for sequence, packet in self._packets:
                if sequence > after_sequence:
                    return sequence, packet
            # The caller fell behind the bounded history. Resume at the oldest
            # retained packet instead of replaying stale audio indefinitely.
            sequence, packet = self._packets[0]
            return sequence, packet


def websocket_accept_value(client_key: str) -> str:
    digest = hashlib.sha1((str(client_key) + _WEBSOCKET_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def websocket_frame(payload: bytes, *, opcode: int = 0x2) -> bytes:
    """Encode one unmasked server-to-browser WebSocket frame."""
    body = bytes(payload)
    first = 0x80 | (int(opcode) & 0x0F)
    length = len(body)
    if length < 126:
        header = bytes((first, length))
    elif length <= 0xFFFF:
        header = bytes((first, 126)) + struct.pack("!H", length)
    else:
        header = bytes((first, 127)) + struct.pack("!Q", length)
    return header + body
