from __future__ import annotations

import hashlib
import queue
import threading
import time
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dialogue import MockDialogueModel
from .protocol import FrameBatch


class MockStreamingBackend:
    """CPU-only producer/decoder pipeline used to validate the framework."""

    fps = 16.0
    audio_sample_rate = 24_000
    user_command_frames = 81
    idle_command_frames = 33
    total_blocks = 4
    continuation_blocks = 4
    idle_continuation_blocks = 2
    idle_prompts = (
        "The person listens attentively with subtle blinking and natural breathing.",
        "The person waits calmly with small natural movements.",
    )

    def __init__(
        self,
        width: int = 576,
        height: int = 320,
        block_delay: float = 0.08,
        dialogue_max_chars: int = 10,
    ):
        self.width = int(width)
        self.height = int(height)
        self.block_delay = float(block_delay)
        self._preencoded_references: set[str] = set()
        self._session_frames: dict[str, int] = {}
        self.prompt_history: list[tuple[str, int, str, bool]] = []
        self.target_history: list[tuple[int, str, int]] = []
        self.dialogue_model = MockDialogueModel(max_chars=dialogue_max_chars)
        self.dialogue_enabled = True
        self.dialogue_model_name = self.dialogue_model.model_name
        self.dialogue_model_device = self.dialogue_model.device_label
        self.dialogue_max_chars = self.dialogue_model.max_chars
        self.dialogue_thinking = False

    def generate_dialogue(
        self,
        message: str,
        *,
        session_id: str,
    ) -> dict[str, Any]:
        return self.dialogue_model.generate(message, session_id=session_id)

    def preencode_reference(self, image_bytes: bytes) -> dict[str, object]:
        if not image_bytes:
            raise ValueError("reference image is required")
        key = hashlib.sha256(image_bytes).hexdigest()
        cache_hit = key in self._preencoded_references
        if not cache_hit:
            time.sleep(min(self.block_delay, 0.01))
            self._preencoded_references.add(key)
        return {
            "preencoded": True,
            "image_key": key,
            "image_cache_hit": cache_hit,
        }

    def _render_block(self, prompt: str, block_idx: int, start_frame: int, count: int) -> np.ndarray:
        frames = np.empty((count, self.height, self.width, 3), dtype=np.uint8)
        font = ImageFont.load_default()
        for local_idx in range(count):
            frame_idx = start_frame + local_idx
            x = np.linspace(0, 1, self.width, dtype=np.float32)[None, :]
            y = np.linspace(0, 1, self.height, dtype=np.float32)[:, None]
            phase = frame_idx / self.fps
            rgb = np.stack(
                [
                    np.broadcast_to((x * 160 + phase * 35) % 255, (self.height, self.width)),
                    np.broadcast_to((y * 180 + block_idx * 28) % 255, (self.height, self.width)),
                    ((x + y) * 100 + phase * 55) % 255,
                ],
                axis=-1,
            ).astype(np.uint8)
            image = Image.fromarray(rgb, mode="RGB")
            draw = ImageDraw.Draw(image)
            draw.rectangle((12, 12, self.width - 12, 72), fill=(0, 0, 0))
            draw.text((22, 22), f"CPU MOCK  block={block_idx}  frame={frame_idx + 1}", fill="white", font=font)
            draw.text((22, 45), prompt[:80], fill=(120, 220, 255), font=font)
            frames[local_idx] = np.asarray(image)
        return frames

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
        self.prompt_history.append(
            (str(session_id), int(segment_index), str(prompt), bool(continue_session))
        )
        target_frames = int(target_frames or self.user_command_frames)
        if target_frames <= 1 or (target_frames - 1) % 8:
            raise ValueError("target_frames must satisfy 1 + 8*k and include new content")
        self.target_history.append((int(segment_index), str(prompt), target_frames))

        if continue_session:
            if session_id not in self._session_frames:
                raise ValueError(f"unknown pseudo-infinite session {session_id!r}")
            start_frame = self._session_frames[session_id]
            remaining = target_frames - 1
            counts = []
            while remaining > 0:
                count = min(24, remaining)
                counts.append(count)
                remaining -= count
            counts = tuple(counts)
            source_block_offset = 2
        else:
            if not image_bytes:
                raise ValueError("reference image is required")
            start_frame = 0
            remaining = target_frames - 25
            if remaining < 0:
                raise ValueError("the initial command must contain the 25-frame first block")
            initial_counts = [25]
            while remaining > 0:
                count = min(24, remaining)
                initial_counts.append(count)
                remaining -= count
            counts = tuple(initial_counts)
            source_block_offset = 0
            self._session_frames[session_id] = 0
        # The producer and decoder are deliberately separate threads so this
        # verifies the same bounded queue/backpressure used by the real backend.
        events: queue.Queue[tuple[int, int, int, float] | BaseException | None] = queue.Queue(maxsize=2)

        def producer() -> None:
            try:
                start = start_frame
                for emitted_idx, count in enumerate(counts):
                    t0 = time.perf_counter()
                    time.sleep(self.block_delay)
                    events.put(
                        (
                            emitted_idx + source_block_offset,
                            start,
                            count,
                            time.perf_counter() - t0,
                        )
                    )
                    start += count
            except BaseException as exc:
                events.put(exc)
            finally:
                events.put(None)

        threading.Thread(target=producer, name="mock-generator", daemon=True).start()
        emitted = 0
        while True:
            event = events.get()
            if event is None:
                self._session_frames[session_id] = start_frame + sum(counts)
                return
            if isinstance(event, BaseException):
                raise event
            block_idx, start, count, generation_s = event
            decode_start = time.perf_counter()
            frames = self._render_block(prompt, block_idx, start, count)
            sample_start = round(start * self.audio_sample_rate / self.fps)
            sample_end = round((start + count) * self.audio_sample_rate / self.fps)
            t = np.arange(sample_start, sample_end, dtype=np.float32) / self.audio_sample_rate
            envelope = np.minimum(1.0, np.arange(t.size, dtype=np.float32) / 240.0)
            left = 0.08 * envelope * np.sin(2.0 * np.pi * (220.0 + 22.0 * block_idx) * t)
            right = 0.08 * envelope * np.sin(2.0 * np.pi * (330.0 + 17.0 * block_idx) * t)
            audio_samples = np.stack((left, right), axis=1).astype(np.float32, copy=False)
            yield FrameBatch(
                request_id=request_id,
                block_idx=int(block_offset) + emitted,
                frames=frames,
                audio_samples=audio_samples,
                audio_sample_rate=self.audio_sample_rate,
                generation_s=generation_s,
                decode_s=time.perf_counter() - decode_start,
                segment_index=int(segment_index),
                segment_block_idx=int(block_idx),
                latent_handoff=bool(continue_session),
            )
            emitted += 1

    def generate(
        self,
        prompt: str,
        request_id: str,
        image_bytes: bytes,
        image_strength: float = 1.0,
    ) -> Iterator[FrameBatch]:
        yield from self.generate_segment(
            prompt,
            request_id,
            image_bytes,
            image_strength,
            session_id=request_id,
            continue_session=False,
            segment_index=0,
            block_offset=0,
        )
