from __future__ import annotations

import io
import math
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from PIL import Image

from .audio_stream import AudioHub
from .dialogue import (
    build_video_prompt,
    normalize_user_message,
    sanitize_dialogue_reply,
)
from .media_stream import MediaHub
from .protocol import FrameBatch, StreamingBackend


@dataclass(frozen=True)
class StartSessionJob:
    session_id: str
    prompt: str
    image_bytes: bytes
    image_strength: float
    submitted_at: float


@dataclass(frozen=True)
class ReferencePreencodeJob:
    request_id: str
    image_bytes: bytes
    submitted_at: float


@dataclass(frozen=True)
class _PlaybackEnd:
    session_id: str
    error: str | None = None


class FrameHub:
    """Fan-out of the latest in-memory JPEG to any number of MJPEG clients."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._sequence = 0
        self._jpeg: Optional[bytes] = None

    def publish(self, jpeg: bytes) -> None:
        with self._condition:
            self._jpeg = jpeg
            self._sequence += 1
            self._condition.notify_all()

    def wait_next(self, after_sequence: int, timeout: float = 10.0) -> tuple[int, Optional[bytes]]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence > after_sequence,
                timeout=timeout,
            )
            return self._sequence, self._jpeg


class GenerationEngine:
    """One pseudo-infinite session with decoupled generation and playback.

    The producer always stays at most one continuation segment ahead of playback.
    At each short-segment boundary it consumes the latest user instruction,
    otherwise it cycles through pre-encoded low-motion idle prompts.  The
    backend keeps the latent overlap on GPU; this class never writes media or
    extracts a new JPEG reference frame.
    """

    def __init__(
        self,
        backend: StreamingBackend,
        *,
        max_pending: int = 4,
        max_buffered_blocks: int = 2,
        jpeg_quality: int = 85,
        realtime_playback: bool = True,
        startup_buffer_seconds: float = 0.4,
        idle_prompts: tuple[str, ...] | None = None,
    ) -> None:
        startup_buffer_seconds = float(startup_buffer_seconds)
        if not math.isfinite(startup_buffer_seconds) or startup_buffer_seconds < 0.0:
            raise ValueError("startup_buffer_seconds must be a finite non-negative value")
        if max_buffered_blocks < 1:
            raise ValueError("max_buffered_blocks must be positive")
        configured_idle = idle_prompts if idle_prompts is not None else getattr(backend, "idle_prompts", ())
        normalized_idle = tuple(prompt.strip() for prompt in configured_idle if str(prompt).strip())
        if not normalized_idle:
            raise ValueError("at least one idle prompt is required")

        self.backend = backend
        self.jpeg_quality = int(jpeg_quality)
        self.realtime_playback = bool(realtime_playback)
        self.startup_buffer_seconds = startup_buffer_seconds
        self.idle_prompts = normalized_idle
        self.frame_hub = FrameHub()
        self.audio_hub = AudioHub()
        self.media_hub = MediaHub()

        self._jobs: queue.Queue[StartSessionJob | ReferencePreencodeJob | None] = queue.Queue(
            maxsize=max_pending
        )
        self._playback: queue.Queue[FrameBatch | _PlaybackEnd | None] = queue.Queue(
            maxsize=max_buffered_blocks
        )
        self._prompt_updates: deque[str] = deque()
        self._prompt_lock = threading.Lock()
        self._dialogue_lock = threading.Lock()
        self._lock = threading.Lock()
        self._stop_session = threading.Event()
        self._stop_after_segment: int | None = None
        self._closed = threading.Event()
        self._active_session_id: str | None = None
        self._status: dict[str, Any] = {
            "state": "idle",
            "producer_state": "idle",
            "request_id": None,
            "session_id": None,
            "prompt": None,
            "prompt_source": None,
            "segment_target_frames": None,
            "segment_index": None,
            "block_idx": None,
            "frames_displayed": 0,
            "audio_samples_streamed": 0,
            "audio_sample_rate": 0,
            "reference_key": None,
            "image_cache_hit": None,
            "dialogue_state": "idle",
            "dialogue_request_id": None,
            "dialogue_user_message": None,
            "dialogue_reply": None,
            "dialogue_video_prompt": None,
            "dialogue_s": None,
            "dialogue_error": None,
            "error": None,
        }
        self._producer = threading.Thread(
            target=self._run_producer,
            name="pseudo-infinite-producer",
            daemon=True,
        )
        self._player = threading.Thread(
            target=self._run_playback,
            name="pseudo-infinite-playback",
            daemon=True,
        )
        self._producer.start()
        self._player.start()

    def submit(
        self,
        prompt: str,
        image_bytes: bytes,
        image_strength: float = 1.0,
    ) -> str:
        """Start one continuous session; retained as the `/api/generate` API."""
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("prompt cannot be empty")
        if not image_bytes:
            raise ValueError("reference image is required")
        image_strength = float(image_strength)
        if not 0.0 <= image_strength <= 1.0:
            raise ValueError("image_strength must be between 0 and 1")
        with self._lock:
            if self._active_session_id is not None:
                raise ValueError("a pseudo-infinite session is already active; stop it first")
            session_id = uuid.uuid4().hex[:12]
            self._active_session_id = session_id
            self._stop_after_segment = None
            self._status.update(
                state="queued",
                producer_state="queued",
                request_id=session_id,
                session_id=session_id,
                prompt=prompt,
                prompt_source="initial",
                segment_target_frames=int(
                    getattr(self.backend, "user_command_frames", 81)
                ),
                segment_index=0,
                producer_segment_index=0,
                block_idx=None,
                frames_displayed=0,
                audio_samples_streamed=0,
                audio_sample_rate=0,
                reference_key=None,
                image_cache_hit=None,
                dialogue_state="idle",
                dialogue_request_id=None,
                dialogue_user_message=None,
                dialogue_reply=None,
                dialogue_video_prompt=None,
                dialogue_s=None,
                dialogue_error=None,
                error=None,
            )
        with self._prompt_lock:
            self._prompt_updates.clear()
        self._stop_session.clear()
        job = StartSessionJob(
            session_id=session_id,
            prompt=prompt,
            image_bytes=bytes(image_bytes),
            image_strength=image_strength,
            submitted_at=time.time(),
        )
        try:
            self._jobs.put_nowait(job)
        except BaseException:
            with self._lock:
                self._active_session_id = None
                self._status.update(state="idle", producer_state="idle")
            raise
        return session_id

    def submit_prompt(self, prompt: str, segments: int = 1) -> str:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("prompt cannot be empty")
        segments = int(segments)
        if not 1 <= segments <= 16:
            raise ValueError("segments must be between 1 and 16")
        with self._lock:
            session_id = self._active_session_id
        if session_id is None:
            raise ValueError("no pseudo-infinite session is active")
        with self._prompt_lock:
            # Interactive control is latest-wins: a newly sent instruction
            # replaces anything that has not started yet.  This prevents an
            # obsolete command from running before the user's newest request.
            self._prompt_updates.clear()
            self._prompt_updates.extend(prompt for _ in range(segments))
        return session_id

    def submit_dialogue(self, message: str) -> dict[str, Any]:
        """Generate one short Qwen reply and queue its fixed wrapped LTX prompt."""

        if not bool(getattr(self.backend, "dialogue_enabled", False)):
            raise ValueError("dialogue model is disabled")
        message = normalize_user_message(message)
        with self._dialogue_lock:
            with self._lock:
                session_id = self._active_session_id
            if session_id is None:
                raise ValueError("start the video session before sending a chat message")
            dialogue_request_id = uuid.uuid4().hex[:12]
            self._set_status(
                dialogue_state="generating",
                dialogue_request_id=dialogue_request_id,
                dialogue_user_message=message,
                dialogue_reply=None,
                dialogue_video_prompt=None,
                dialogue_s=None,
                dialogue_error=None,
            )
            started = time.perf_counter()
            try:
                result = dict(
                    self.backend.generate_dialogue(message, session_id=session_id)
                )
                max_chars = int(getattr(self.backend, "dialogue_max_chars", 10))
                reply = sanitize_dialogue_reply(
                    result.get("reply", ""),
                    max_chars=max_chars,
                )
                video_prompt = build_video_prompt(reply, max_chars=max_chars)
                self.submit_prompt(video_prompt)
                dialogue_s = float(
                    result.get("dialogue_s", time.perf_counter() - started)
                )
                response = {
                    "request_id": session_id,
                    "session_id": session_id,
                    "dialogue_request_id": dialogue_request_id,
                    "message": message,
                    "reply": reply,
                    "video_prompt": video_prompt,
                    "dialogue_s": dialogue_s,
                    "model": str(
                        result.get(
                            "model",
                            getattr(self.backend, "dialogue_model_name", "Qwen"),
                        )
                    ),
                    "thinking": False,
                    "max_chars": max_chars,
                }
                self._set_status(
                    dialogue_state="ready",
                    dialogue_reply=reply,
                    dialogue_video_prompt=video_prompt,
                    dialogue_s=dialogue_s,
                    dialogue_error=None,
                )
                return response
            except Exception as exc:
                self._set_status(
                    dialogue_state="error",
                    dialogue_s=time.perf_counter() - started,
                    dialogue_error=f"{type(exc).__name__}: {exc}",
                )
                raise

    def stop_session(self) -> str:
        with self._lock:
            session_id = self._active_session_id
            if session_id is None:
                raise ValueError("no pseudo-infinite session is active")
            displayed_segment = self._status.get("segment_index")
            self._stop_after_segment = max(0, int(displayed_segment or 0))
            self._status["state"] = "stopping"
            self._status["producer_state"] = "stopping_at_segment_boundary"
            self._status["stop_after_segment"] = self._stop_after_segment
        self._stop_session.set()
        return session_id

    def submit_reference_preencode(self, image_bytes: bytes) -> str:
        if not image_bytes:
            raise ValueError("reference image is required")
        with self._lock:
            if self._active_session_id is not None:
                raise ValueError("reference pre-encoding is only available while idle")
        job = ReferencePreencodeJob(
            request_id=uuid.uuid4().hex[:12],
            image_bytes=bytes(image_bytes),
            submitted_at=time.time(),
        )
        self._jobs.put_nowait(job)
        return job.request_id

    def status(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._status)
        with self._prompt_lock:
            out["queued_prompts"] = len(self._prompt_updates)
        out["queued_jobs"] = self._jobs.qsize()
        out["buffered_blocks"] = self._playback.qsize()
        out["backend"] = type(self.backend).__name__
        out["fps"] = float(self.backend.fps)
        out["initial_blocks"] = int(getattr(self.backend, "total_blocks", 3))
        out["continuation_blocks"] = int(getattr(self.backend, "continuation_blocks", 2))
        out["user_command_frames"] = int(
            getattr(self.backend, "user_command_frames", 81)
        )
        out["idle_command_frames"] = int(
            getattr(self.backend, "idle_command_frames", 33)
        )
        out["user_command_seconds"] = (
            max(0, out["user_command_frames"] - 1)
            / max(float(self.backend.fps), 1e-6)
        )
        out["idle_command_seconds"] = (
            max(0, out["idle_command_frames"] - 1)
            / max(float(self.backend.fps), 1e-6)
        )
        out["startup_buffer_seconds"] = self.startup_buffer_seconds
        out["idle_prompt_count"] = len(self.idle_prompts)
        out["prompt_queue_policy"] = "latest_wins"
        out["dialogue_enabled"] = bool(
            getattr(self.backend, "dialogue_enabled", False)
        )
        out["dialogue_model"] = str(
            getattr(self.backend, "dialogue_model_name", "disabled")
        )
        out["dialogue_model_device"] = str(
            getattr(self.backend, "dialogue_model_device", "disabled")
        )
        out["dialogue_max_chars"] = int(
            getattr(self.backend, "dialogue_max_chars", 0)
        )
        out["dialogue_thinking"] = bool(
            getattr(self.backend, "dialogue_thinking", False)
        )
        out["media_sequence"] = self.media_hub.latest_sequence()
        out["media_transport"] = "paired_websocket_v1"
        for name in (
            "prompt_cache_size",
            "image_cache_size",
            "gemma_compact_multiple",
            "preflight_overlap",
            "continuation_mode",
            "worker_layout",
        ):
            if hasattr(self.backend, name):
                out[name] = getattr(self.backend, name)
        return out

    def close(self) -> None:
        self._closed.set()
        self._stop_session.set()
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._playback.put_nowait(None)
        except queue.Full:
            pass

    def _set_status(self, **updates: Any) -> None:
        with self._lock:
            self._status.update(updates)

    def _encode_jpeg(self, frame) -> bytes:
        image = Image.fromarray(frame, mode="RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=False)
        return buffer.getvalue()

    def _next_prompt(self, idle_index: int) -> tuple[str, str, int]:
        with self._prompt_lock:
            if self._prompt_updates:
                return self._prompt_updates.popleft(), "user", idle_index
        prompt = self.idle_prompts[idle_index % len(self.idle_prompts)]
        return prompt, "idle", idle_index + 1

    def _put_playback(self, item: FrameBatch | _PlaybackEnd) -> None:
        while not self._closed.is_set():
            try:
                self._playback.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _run_producer(self) -> None:
        while not self._closed.is_set():
            job = self._jobs.get()
            if job is None:
                self._jobs.task_done()
                return
            if isinstance(job, ReferencePreencodeJob):
                self._set_status(
                    state="preencoding",
                    producer_state="preencoding",
                    request_id=job.request_id,
                    prompt=None,
                    block_idx=None,
                    reference_key=None,
                    image_cache_hit=None,
                    error=None,
                )
                try:
                    result = self.backend.preencode_reference(job.image_bytes)
                    self._set_status(
                        state="idle",
                        producer_state="idle",
                        reference_key=result.get("image_key"),
                        image_cache_hit=bool(result.get("image_cache_hit", False)),
                    )
                except Exception as exc:
                    self._set_status(
                        state="error",
                        producer_state="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                finally:
                    self._jobs.task_done()
                continue

            segment_index = 0
            block_offset = 0
            idle_index = 0
            prompt = job.prompt
            prompt_source = "initial"
            error: str | None = None
            try:
                while not self._closed.is_set():
                    if segment_index > 0:
                        if self._stop_session.is_set():
                            break
                        prompt, prompt_source, idle_index = self._next_prompt(idle_index)
                    self._set_status(
                        producer_state="generating_segment",
                        prompt=prompt,
                        prompt_source=prompt_source,
                        producer_segment_index=segment_index,
                    )
                    target_frames = int(
                        getattr(
                            self.backend,
                            "idle_command_frames"
                            if prompt_source == "idle"
                            else "user_command_frames",
                            33 if prompt_source == "idle" else 81,
                        )
                    )
                    self._set_status(segment_target_frames=target_frames)
                    emitted = 0
                    for batch in self.backend.generate_segment(
                        prompt,
                        job.session_id,
                        job.image_bytes if segment_index == 0 else b"",
                        job.image_strength,
                        session_id=job.session_id,
                        continue_session=segment_index > 0,
                        segment_index=segment_index,
                        block_offset=block_offset,
                        target_frames=target_frames,
                    ):
                        self._put_playback(batch)
                        emitted += 1
                    if emitted <= 0:
                        raise RuntimeError("pseudo-infinite segment emitted no blocks")
                    block_offset += emitted
                    segment_index += 1
                    self._set_status(
                        producer_state="segment_ready",
                        producer_segment_index=segment_index - 1,
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self._set_status(producer_state="error", error=error)
            finally:
                self._put_playback(_PlaybackEnd(job.session_id, error))
                self._jobs.task_done()

    def _run_playback(self) -> None:
        active_session: str | None = None
        displayed = 0
        audio_samples_streamed = 0
        playback_started = False
        frame_period = 1.0 / max(float(self.backend.fps), 1e-6)
        next_deadline = time.monotonic()

        while not self._closed.is_set():
            item = self._playback.get()
            if item is None:
                self._playback.task_done()
                return
            if isinstance(item, _PlaybackEnd):
                if item.session_id == active_session or active_session is None:
                    state = "error" if item.error else "idle"
                    self._set_status(
                        state=state,
                        producer_state=state,
                        block_idx=None,
                        error=item.error,
                    )
                    with self._lock:
                        if self._active_session_id == item.session_id:
                            self._active_session_id = None
                        self._stop_after_segment = None
                    with self._prompt_lock:
                        self._prompt_updates.clear()
                    self._stop_session.clear()
                    active_session = None
                    playback_started = False
                self._playback.task_done()
                continue

            batch = item
            with self._lock:
                stop_after_segment = self._stop_after_segment
            if stop_after_segment is not None and batch.segment_index > stop_after_segment:
                # Generation may already be one or more segments ahead.  A
                # stop request means "finish what is currently visible", not
                # "play everything already prefetched".  Discard only future
                # decoded batches; the distributed producer still exits at a
                # safe segment boundary and publishes its end marker.
                self._playback.task_done()
                continue
            if active_session != batch.request_id:
                active_session = batch.request_id
                displayed = 0
                audio_samples_streamed = 0
                playback_started = False
            if not playback_started:
                if self.realtime_playback and self.startup_buffer_seconds > 0.0:
                    self._set_status(state="buffering", block_idx=int(batch.block_idx))
                    time.sleep(self.startup_buffer_seconds)
                next_deadline = time.monotonic()
                playback_started = True

            batch_audio_start = audio_samples_streamed
            batch_audio = None
            if batch.audio_samples is not None and batch.audio_sample_rate > 0:
                batch_audio = batch.audio_samples
                self.audio_hub.publish(
                    request_id=batch.request_id,
                    block_idx=int(batch.block_idx),
                    sample_rate=int(batch.audio_sample_rate),
                    samples=batch_audio,
                )
                audio_samples_streamed += int(batch_audio.shape[0])
            self._set_status(
                state="displaying",
                request_id=batch.request_id,
                session_id=batch.request_id,
                segment_index=int(batch.segment_index),
                block_idx=int(batch.block_idx),
                generation_s=float(batch.generation_s),
                decode_s=float(batch.decode_s),
                audio_decode_s=float(batch.audio_decode_s),
                latent_handoff=bool(batch.latent_handoff),
                audio_samples_streamed=audio_samples_streamed,
                audio_sample_rate=int(batch.audio_sample_rate),
            )
            frame_count = int(batch.frames.shape[0])
            if frame_count <= 0:
                raise RuntimeError("decoded playback block contains no video frames")
            batch_audio_frames = int(batch_audio.shape[0]) if batch_audio is not None else 0
            for frame_offset, frame in enumerate(batch.frames):
                if self.realtime_playback:
                    delay = next_deadline - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                jpeg = self._encode_jpeg(frame)
                self.frame_hub.publish(jpeg)
                audio_slice = None
                sample_start = batch_audio_start
                sample_rate = 0
                if batch_audio is not None:
                    # Integer boundaries partition the decoded block exactly:
                    # no sample is duplicated or lost even when the first LTX
                    # block has 25 frames but 48,480 audio samples.
                    audio_start = frame_offset * batch_audio_frames // frame_count
                    audio_end = (frame_offset + 1) * batch_audio_frames // frame_count
                    audio_slice = batch_audio[audio_start:audio_end]
                    sample_start += audio_start
                    sample_rate = int(batch.audio_sample_rate)
                self.media_hub.publish(
                    request_id=batch.request_id,
                    block_idx=int(batch.block_idx),
                    frame_idx=displayed,
                    sample_start=sample_start,
                    sample_rate=sample_rate,
                    jpeg=jpeg,
                    samples=audio_slice,
                )
                displayed += 1
                next_deadline = max(next_deadline + frame_period, time.monotonic())
                self._set_status(frames_displayed=displayed)
            self._playback.task_done()
