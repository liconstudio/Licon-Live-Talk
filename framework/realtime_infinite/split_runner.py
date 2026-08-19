from __future__ import annotations

import hashlib
import io
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from ltx_causal.attention.mask_builder import (
    AUDIO_FRAMES_FIRST_BLOCK,
)
from ltx_pipelines.multigpu.runner import MGPURunner
from ltx_pipelines.utils.media_io import (
    normalize_images,
    preprocess as preprocess_image_crf,
    resize_and_center_crop,
)
from realtime_infinite.causal_inference import (
    add_noise,
    compute_latent_shapes,
    denoising_sigmas,
    parse_int_list,
)

from .distributed_models import (
    build_distributed_text_encoder,
    build_distributed_video_decoder,
    build_driver_audio_decoder,
    build_driver_image_encoder,
    build_sp_generator,
)
from .dialogue import QwenDialogueModel
from .block_layout import (
    compute_streaming_av_blocks,
    continuation_canvas_pixel_frames,
)
from .infinite_pipeline import PseudoInfiniteAVInferencePipeline
from .protocol import FrameBatch


_DRIVER_RANK = 0


@dataclass
class _SessionLatents:
    video_tail: torch.Tensor
    audio_tail: torch.Tensor | None
    segment_index: int
    video_anchor: torch.Tensor | None = None
    audio_anchor: torch.Tensor | None = None


def _cuda_stream_priority_range() -> tuple[int, int]:
    priority_range = getattr(torch.cuda.Stream, "priority_range", None)
    if callable(priority_range):
        return priority_range()
    legacy_priority_range = getattr(torch.cuda, "get_stream_priority_range", None)
    if callable(legacy_priority_range):
        return legacy_priority_range()
    return 0, 0


class DistributedDiTRunner(MGPURunner):
    """Four-rank DiT-only causal generator.

    Conditioning and reference-image latents arrive as top-level controller
    tensors. Only rank 0 copies completed latent blocks to host for the
    independent auxiliary fleet; all model/session state stays on GPUs 0-3.
    """

    @torch.inference_mode()
    def setup(
        self,
        *,
        base_checkpoint: str,
        generator_checkpoint: str,
        height: int,
        width: int,
        num_frames: int,
        idle_num_frames: int,
        fps: float,
        denoising_step_list: str,
        num_inference_steps: int,
        num_frame_per_block: int,
        num_frame_per_block_first: int,
        context_noise: int,
        num_train_timestep: int,
        use_ema: bool,
        fp32: bool,
        disable_causal_mask: bool,
        enable_causal_log_rescale: bool,
        sp_max_tokens: int,
        parallel_mode: str,
        a2a_num_sms: int | None,
        session_cache_size: int,
        continuation_mode: str,
        attention_backend: str = "sdpa",
        attention_fallback: str = "error",
        generator_quantization: str = "none",
    ) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if self.world_size != 4:
            raise ValueError(f"split DiT fleet requires exactly 4 ranks; got {self.world_size}")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.float32 if fp32 else torch.bfloat16
        self.fps = float(fps)
        self.prefix_video_frames = int(num_frame_per_block_first)
        self.history_video_frames = int(num_frame_per_block)
        self.continuation_mode = str(continuation_mode)
        if self.continuation_mode not in {"rolling_tail", "anchor_history"}:
            raise ValueError(
                "continuation_mode must be 'rolling_tail' or 'anchor_history'"
            )
        self.session_cache_size = int(session_cache_size)
        self._session_latents: OrderedDict[str, _SessionLatents] = OrderedDict()
        self._session_presence_flag = torch.zeros(1, device=self.device, dtype=torch.int32)
        _, greatest_priority = _cuda_stream_priority_range()
        self.generator_stream = torch.cuda.Stream(
            device=self.device,
            priority=greatest_priority,
        )

        self.generator = build_sp_generator(
            base_checkpoint=base_checkpoint,
            generator_checkpoint=generator_checkpoint,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.transformer_group,
            height=height,
            width=width,
            fps=fps,
            num_frame_per_block=num_frame_per_block,
            num_frame_per_block_first=num_frame_per_block_first,
            disable_causal_mask=disable_causal_mask,
            enable_causal_log_rescale=enable_causal_log_rescale,
            use_ema=use_ema,
            sp_max_tokens=sp_max_tokens,
            parallel_mode=parallel_mode,
            a2a_num_sms=a2a_num_sms,
            attention_backend=attention_backend,
            attention_fallback=attention_fallback,
            generator_quantization=generator_quantization,
        )
        sigmas = denoising_sigmas(
            parse_int_list(denoising_step_list),
            num_inference_steps,
            self.device,
        )
        self.pipeline = PseudoInfiniteAVInferencePipeline(
            generator=self.generator,
            add_noise_fn=add_noise,
            denoising_sigmas=sigmas,
            num_frame_per_block=num_frame_per_block,
            num_frame_per_block_first=num_frame_per_block_first,
            video_fps=fps,
            context_noise=context_noise,
            num_train_timestep=num_train_timestep,
            clear_cuda_cache_per_round=False,
        )
        video_shape, audio_shape = compute_latent_shapes(
            num_frames,
            height,
            width,
            fps=fps,
            batch_size=1,
        )
        self.video_shape = tuple(video_shape)
        self.audio_shape = tuple(audio_shape)
        self.user_command_frames = int(num_frames)
        self.idle_command_frames = int(idle_num_frames)
        causal_blocks = compute_streaming_av_blocks(
            total_video_latent_frames=self.video_shape[1],
            num_frame_per_block=num_frame_per_block,
            num_frame_per_block_first=num_frame_per_block_first,
            video_fps=fps,
        )
        if len(causal_blocks) < 2:
            raise ValueError("pseudo-infinite inference requires at least two causal blocks")
        self.prefix_audio_frames = int(
            causal_blocks[0].audio_end - causal_blocks[0].audio_start
        )
        self.history_audio_frames = int(
            causal_blocks[1].audio_end - causal_blocks[1].audio_start
        )
        prefix_video_latents = self.prefix_video_frames
        if self.continuation_mode == "anchor_history":
            prefix_video_latents += self.history_video_frames
        self._continuation_shapes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        for command_frames in {self.user_command_frames, self.idle_command_frames}:
            continuation_num_frames = continuation_canvas_pixel_frames(
                command_frames,
                prefix_video_latents,
            )
            continuation_video_shape, continuation_audio_shape = compute_latent_shapes(
                continuation_num_frames,
                height,
                width,
                fps=fps,
                batch_size=1,
            )
            self._continuation_shapes[command_frames] = (
                tuple(continuation_video_shape),
                tuple(continuation_audio_shape),
            )
        self.continuation_video_shape, self.continuation_audio_shape = (
            self._continuation_shapes[self.user_command_frames]
        )
        idle_video_shape, idle_audio_shape = self._continuation_shapes[
            self.idle_command_frames
        ]
        if self.rank == _DRIVER_RANK:
            print(
                "[init] split DiT ready "
                f"world=4 mode={self.continuation_mode} "
                f"user_frames={self.user_command_frames} "
                f"idle_frames={self.idle_command_frames} "
                f"initial={self.video_shape[1]}/{self.audio_shape[1]} "
                f"continuation={self.continuation_video_shape[1]}/"
                f"{self.continuation_audio_shape[1]} "
                f"idle_continuation={idle_video_shape[1]}/{idle_audio_shape[1]}",
                flush=True,
            )

    def _session_get(self, session_id: str) -> _SessionLatents | None:
        value = self._session_latents.get(session_id)
        if value is not None:
            self._session_latents.move_to_end(session_id)
        return value

    def _session_put(self, session_id: str, value: _SessionLatents) -> None:
        if self.session_cache_size <= 0:
            return
        self._session_latents[session_id] = value
        self._session_latents.move_to_end(session_id)
        while len(self._session_latents) > self.session_cache_size:
            self._session_latents.popitem(last=False)

    def _session_drop(self, session_id: str) -> None:
        old = self._session_latents.pop(session_id, None)
        if old is not None:
            del old

    def _synchronized_session_get(self, session_id: str) -> _SessionLatents:
        state = self._session_get(session_id)
        self._session_presence_flag.fill_(1 if state is not None else 0)
        dist.all_reduce(
            self._session_presence_flag,
            op=dist.ReduceOp.SUM,
            group=self.groups.transformer_group,
        )
        present = int(self._session_presence_flag.item())
        if present == 0:
            raise ValueError(f"pseudo-infinite session {session_id!r} has no latent handoff")
        if present != self.world_size:
            raise RuntimeError(
                f"session latent state diverged across DiT ranks: {present}/{self.world_size}"
            )
        if state is None:
            raise RuntimeError("local session state vanished after rank agreement")
        return state

    @staticmethod
    def _generation_elapsed(event: dict[str, Any]) -> float:
        start = event.get("cuda_start_event")
        end = event.get("cuda_end_event")
        if start is not None and end is not None:
            return float(start.elapsed_time(end)) / 1000.0
        return float(event.get("elapsed_s", 0.0))

    @torch.inference_mode()
    def __call__(
        self,
        *,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        attention_mask: torch.Tensor,
        image_latent: torch.Tensor | None,
        image_strength: float,
        seed: int,
        session_id: str,
        continue_session: bool,
        reset_session: bool,
        segment_index: int,
        target_frames: int | None = None,
    ) -> Iterator[dict[str, Any] | None]:
        request_t0 = time.perf_counter()
        target_frames = int(target_frames or self.user_command_frames)
        if target_frames not in self._continuation_shapes:
            raise ValueError(
                f"unsupported segment target {target_frames}; expected "
                f"{sorted(self._continuation_shapes)}"
            )
        if not continue_session and target_frames != self.user_command_frames:
            raise ValueError("the initial reference-image segment must use the user frame budget")
        session_id = str(session_id).strip()
        segment_index = int(segment_index)
        if not session_id:
            raise ValueError("session_id is required for pseudo-infinite generation")
        if reset_session and continue_session:
            raise ValueError("a segment cannot reset and continue the same session")
        if reset_session:
            self._session_drop(session_id)

        conditional = {
            "video_context": video_context.to(device=self.device, dtype=self.dtype),
            "audio_context": audio_context.to(device=self.device, dtype=self.dtype),
            "attention_mask": attention_mask.to(
                device=self.device,
                dtype=self.dtype if attention_mask.is_floating_point() else attention_mask.dtype,
            ),
        }
        initial_image_latent = (
            image_latent.to(device=self.device, dtype=self.dtype)
            if image_latent is not None
            else None
        )
        prefix_video_latent = None
        prefix_audio_latent = None
        session_state: _SessionLatents | None = None
        latent_handoff = bool(continue_session)
        if continue_session:
            session_state = self._synchronized_session_get(session_id)
            expected_segment = session_state.segment_index + 1
            if segment_index != expected_segment:
                raise ValueError(
                    f"session {session_id!r} expected segment {expected_segment}, "
                    f"received {segment_index}"
                )
            if self.continuation_mode == "anchor_history":
                if session_state.video_anchor is None:
                    raise RuntimeError("anchor_history session is missing its fixed video anchor")
                prefix_video_latent = torch.cat(
                    (session_state.video_anchor, session_state.video_tail), dim=1
                )
                if session_state.audio_anchor is not None:
                    if session_state.audio_tail is None:
                        raise RuntimeError(
                            "anchor_history session has an audio anchor but no audio history"
                        )
                    prefix_audio_latent = torch.cat(
                        (session_state.audio_anchor, session_state.audio_tail), dim=1
                    )
                elif session_state.audio_tail is not None:
                    raise RuntimeError(
                        "anchor_history session has audio history but no audio anchor"
                    )
            else:
                prefix_video_latent = session_state.video_tail
                prefix_audio_latent = session_state.audio_tail
        elif initial_image_latent is None:
            raise ValueError("the first split DiT segment requires an image latent")

        events: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue(maxsize=2)
        timing_start: dict[str, torch.cuda.Event | None] = {"event": None}

        def on_block(event: dict[str, Any]) -> None:
            ready = torch.cuda.Event(enable_timing=True, blocking=False)
            ready.record(self.generator_stream)
            events.put(
                {
                    **event,
                    "ready_event": ready,
                    "cuda_start_event": timing_start["event"],
                    "cuda_end_event": ready,
                }
            )
            timing_start["event"] = ready

        def generation_worker() -> None:
            try:
                torch.cuda.set_device(self.device)
                with torch.inference_mode(), torch.cuda.stream(self.generator_stream):
                    start = torch.cuda.Event(enable_timing=True)
                    start.record(self.generator_stream)
                    timing_start["event"] = start
                    if latent_handoff:
                        active_video_shape, active_audio_shape = self._continuation_shapes[
                            target_frames
                        ]
                    else:
                        active_video_shape, active_audio_shape = self.video_shape, self.audio_shape
                    generated_video, generated_audio = self.pipeline.generate(
                        video_shape=active_video_shape,
                        audio_shape=active_audio_shape,
                        conditional_dict=conditional,
                        seed=int(seed),
                        image_latent=None if latent_handoff else initial_image_latent,
                        image_conditioning_strength=float(image_strength),
                        prefix_video_latent=prefix_video_latent,
                        prefix_audio_latent=prefix_audio_latent,
                        block_callback=on_block,
                    )
                    if self.continuation_mode == "anchor_history":
                        if generated_video.shape[1] < self.history_video_frames:
                            raise RuntimeError(
                                "generated video is too short for the continuation history"
                            )
                        video_tail = (
                            generated_video[:, -self.history_video_frames :]
                            .detach()
                            .clone()
                        )
                        if latent_handoff:
                            if session_state is None or session_state.video_anchor is None:
                                raise RuntimeError("fixed video anchor vanished during continuation")
                            video_anchor = session_state.video_anchor
                        else:
                            video_anchor = (
                                generated_video[:, : self.prefix_video_frames]
                                .detach()
                                .clone()
                            )
                    else:
                        video_tail = (
                            generated_video[:, -self.prefix_video_frames :]
                            .detach()
                            .clone()
                        )
                        video_anchor = None

                    audio_tail = None
                    audio_anchor = None
                    if generated_audio is not None:
                        required_audio_frames = (
                            self.history_audio_frames
                            if self.continuation_mode == "anchor_history"
                            else AUDIO_FRAMES_FIRST_BLOCK
                        )
                        if generated_audio.shape[1] < required_audio_frames:
                            raise RuntimeError(
                                "generated audio is too short for the continuation prefix"
                            )
                        audio_tail = generated_audio[:, -required_audio_frames:].detach().clone()
                        if self.continuation_mode == "anchor_history":
                            if latent_handoff:
                                if session_state is None or session_state.audio_anchor is None:
                                    raise RuntimeError(
                                        "fixed audio anchor vanished during continuation"
                                    )
                                audio_anchor = session_state.audio_anchor
                            else:
                                audio_anchor = (
                                    generated_audio[:, : self.prefix_audio_frames]
                                    .detach()
                                    .clone()
                                )
                    self._session_put(
                        session_id,
                        _SessionLatents(
                            video_tail=video_tail,
                            audio_tail=audio_tail,
                            segment_index=segment_index,
                            video_anchor=video_anchor,
                            audio_anchor=audio_anchor,
                        ),
                    )
                    del generated_video, generated_audio
                self.generator_stream.synchronize()
            except BaseException as exc:
                events.put(exc)
            finally:
                events.put(None)

        producer = threading.Thread(
            target=generation_worker,
            name=f"split-dit-generator-rank-{self.rank}",
            daemon=True,
        )
        producer.start()

        while True:
            event = events.get()
            if event is None:
                break
            if isinstance(event, BaseException):
                raise event
            if self.rank != _DRIVER_RANK:
                continue
            event["ready_event"].synchronize()
            is_prefix = bool(event.get("is_prefix", False))
            decode_prefix = bool(event.get("decode_prefix", is_prefix))
            video_cpu = None
            audio_cpu = None
            if not is_prefix or decode_prefix:
                video_cpu = event["video_latent"].detach().to("cpu").contiguous()
                if event.get("audio_latent") is not None:
                    audio_cpu = event["audio_latent"].detach().to("cpu").contiguous()
            yield {
                "block_idx": int(event["block_idx"]),
                "segment_index": segment_index,
                "video_start": int(event["video_start"]),
                "video_end": int(event["video_end"]),
                "audio_start": int(event["audio_start"]),
                "audio_end": int(event["audio_end"]),
                "pixel_frames": int(event["pixel_frames"]),
                "is_prefix": is_prefix,
                "decode_prefix": decode_prefix,
                "video_latent": video_cpu,
                "audio_latent": audio_cpu,
                "generation_s": self._generation_elapsed(event),
                "request_elapsed_s": time.perf_counter() - request_t0,
                "latent_handoff": latent_handoff,
            }

        producer.join()
        dist.barrier(group=self.groups.transformer_group)
        if self.rank != _DRIVER_RANK:
            yield None


class DistributedAuxRunner(MGPURunner):
    """Four-rank Gemma + image/audio/video VAE fleet on GPUs 4-7."""

    @torch.inference_mode()
    def setup(
        self,
        *,
        base_checkpoint: str,
        gemma_path: str,
        vae_queue,
        vae_epoch_barrier: Any,
        height: int,
        width: int,
        fps: float,
        fp32: bool,
        prompt_cache_size: int,
        image_cache_size: int,
        gemma_compact_multiple: int,
        idle_prompts: list[str],
    ) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if self.world_size != 4:
            raise ValueError(f"split auxiliary fleet requires exactly 4 ranks; got {self.world_size}")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.float32 if fp32 else torch.bfloat16
        self.height = int(height)
        self.width = int(width)
        self.fps = float(fps)
        self.image_cache_size = int(image_cache_size)
        self.vae_epoch_barrier = vae_epoch_barrier
        self._image_latent_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        least_priority, greatest_priority = _cuda_stream_priority_range()
        self.decode_stream = torch.cuda.Stream(
            device=self.device,
            priority=least_priority,
        )
        self.image_encode_stream = (
            torch.cuda.Stream(device=self.device, priority=greatest_priority)
            if self.rank == _DRIVER_RANK
            else None
        )

        self.text_encoder = build_distributed_text_encoder(
            checkpoint_path=base_checkpoint,
            gemma_path=gemma_path,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.gemma_group,
            cache_size=prompt_cache_size,
            compact_multiple=gemma_compact_multiple,
        )
        self.image_encoder = build_driver_image_encoder(
            checkpoint_path=base_checkpoint,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.transformer_group,
        )
        self.audio_decoder = build_driver_audio_decoder(
            checkpoint_path=base_checkpoint,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.transformer_group,
        )
        self.audio_sample_rate = (
            int(getattr(self.audio_decoder.vocoder, "output_sampling_rate", 24_000))
            if self.audio_decoder is not None
            else 0
        )
        self.video_decoder = build_distributed_video_decoder(
            checkpoint_path=base_checkpoint,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.vae_group,
            queue=vae_queue,
            driver_global_rank=_DRIVER_RANK,
        )

        if self.audio_decoder is not None:
            warm_audio = torch.zeros(1, 26, 128, device=self.device, dtype=self.dtype)
            self.audio_decoder.decode_to_waveform(warm_audio)
            torch.cuda.synchronize(self.device)
            del warm_audio
        if self.rank == _DRIVER_RANK:
            if self.image_encoder is None or self.image_encode_stream is None:
                raise RuntimeError("auxiliary driver image encoder is unavailable")
            with torch.cuda.stream(self.image_encode_stream):
                warm_image = torch.zeros(
                    1, 3, 1, self.height, self.width,
                    device=self.device, dtype=self.dtype,
                )
                warm_latent = self.image_encoder.encode(warm_image)
            self.image_encode_stream.synchronize()
            del warm_image, warm_latent
        dist.barrier(group=self.groups.transformer_group)

        self.text_encoder.warmup()
        warmed_prompts: list[str] = []
        for prompt in idle_prompts:
            normalized = str(prompt).strip()
            if not normalized or normalized in warmed_prompts:
                continue
            warm_conditional = self.text_encoder(text_prompts=[normalized])
            del warm_conditional
            warmed_prompts.append(normalized)
        if self.rank == _DRIVER_RANK:
            print(
                "[init] split auxiliary fleet ready "
                f"world=4 prompts={len(warmed_prompts)} audio={self.audio_sample_rate}Hz",
                flush=True,
            )

    def _image_cache_get(self, key: str) -> torch.Tensor | None:
        value = self._image_latent_cache.get(key)
        if value is not None:
            self._image_latent_cache.move_to_end(key)
        return value

    def _image_cache_put(self, key: str, value: torch.Tensor) -> None:
        if self.image_cache_size <= 0:
            return
        self._image_latent_cache[key] = value
        self._image_latent_cache.move_to_end(key)
        while len(self._image_latent_cache) > self.image_cache_size:
            self._image_latent_cache.popitem(last=False)

    def _encode_reference_image(self, image_bytes: bytes) -> tuple[str, torch.Tensor, float, bool]:
        if self.rank != _DRIVER_RANK:
            raise RuntimeError("only the auxiliary driver may encode a reference image")
        if not image_bytes:
            raise ValueError("a reference image is required")
        key = hashlib.sha256(image_bytes).hexdigest()
        cached = self._image_cache_get(key)
        if cached is not None:
            return key, cached, 0.0, True
        if self.image_encoder is None or self.image_encode_stream is None:
            raise RuntimeError("auxiliary driver image encoder was not initialized")
        with Image.open(io.BytesIO(image_bytes)) as uploaded:
            image_array = np.array(uploaded.convert("RGB"), dtype=np.uint8)
        image_array = np.ascontiguousarray(preprocess_image_crf(image_array))
        started = time.perf_counter()
        with torch.inference_mode(), torch.cuda.stream(self.image_encode_stream):
            image_pixel = torch.from_numpy(image_array).to(
                device=self.device,
                dtype=torch.float32,
            )
            image_pixel = resize_and_center_crop(image_pixel, self.height, self.width)
            image_pixel = normalize_images(image_pixel, self.device, self.dtype)
            image_latent = self.image_encoder.encode(image_pixel)
            if image_latent.ndim == 5 and image_latent.shape[1] != 1:
                image_latent = image_latent.permute(0, 2, 1, 3, 4)
            image_latent = image_latent.to(
                device=self.device,
                dtype=self.dtype,
            ).contiguous()
        self.image_encode_stream.synchronize()
        elapsed = time.perf_counter() - started
        self._image_cache_put(key, image_latent)
        return key, image_latent, elapsed, False

    def _encode_reference_image_synchronized(
        self,
        image_bytes: bytes,
    ) -> tuple[str, torch.Tensor | None, float, bool]:
        """Encode on aux rank 0 and turn input failures into symmetric errors."""
        if not image_bytes:
            raise ValueError("a reference image is required")
        result: tuple[str, torch.Tensor, float, bool] | None = None
        error: BaseException | None = None
        if self.rank == _DRIVER_RANK:
            try:
                result = self._encode_reference_image(image_bytes)
            except BaseException as exc:
                error = exc

        control: list[dict[str, Any] | None] = [None]
        if self.rank == _DRIVER_RANK:
            control[0] = {
                "error": None if error is None else f"{type(error).__name__}: {error}",
                "key": result[0] if result is not None else None,
                "image_s": float(result[2]) if result is not None else 0.0,
                "cache_hit": bool(result[3]) if result is not None else False,
            }
        src = dist.get_global_rank(self.groups.transformer_group, 0)
        dist.broadcast_object_list(
            control,
            src=src,
            group=self.groups.transformer_group,
            device=self.device,
        )
        info = control[0]
        if info is None:
            raise RuntimeError("auxiliary driver produced no image control payload")
        if info["error"] is not None:
            raise ValueError(f"reference image encoding failed: {info['error']}")
        if info["key"] is None:
            raise RuntimeError("auxiliary driver produced no reference-image key")
        latent = result[1] if result is not None else None
        return (
            str(info["key"]),
            latent,
            float(info["image_s"]),
            bool(info["cache_hit"]),
        )

    @staticmethod
    def _waveform_to_cpu(waveform: torch.Tensor) -> torch.Tensor:
        waveform = waveform.detach()
        if waveform.ndim == 3:
            if waveform.shape[0] != 1:
                raise ValueError(f"expected one audio batch, got {tuple(waveform.shape)}")
            waveform = waveform[0]
        elif waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f"expected audio waveform [C,N], got {tuple(waveform.shape)}")
        if waveform.shape[0] > 8 and waveform.shape[1] <= 8:
            waveform = waveform.transpose(0, 1)
        return waveform

    @torch.inference_mode()
    def __call__(
        self,
        *,
        op: str,
        prompt: str = "",
        image_bytes: bytes = b"",
        video_latent: torch.Tensor | None = None,
        audio_latent: torch.Tensor | None = None,
        pixel_frames: int = 0,
        emitted_video_frames: int = 0,
        emitted_audio_samples: int = 0,
    ) -> Iterator[dict[str, Any] | None]:
        if op == "preencode_image":
            key, latent, image_s, cache_hit = self._encode_reference_image_synchronized(
                image_bytes
            )
            result = None
            if self.rank == _DRIVER_RANK:
                if latent is None:
                    raise RuntimeError("auxiliary driver produced no reference-image latent")
                result = {
                    "preencoded": True,
                    "image_key": key,
                    "image_latent": latent.detach().to("cpu").contiguous(),
                    "image_s": image_s,
                    "image_cache_hit": cache_hit,
                }
            yield result
            return

        if op == "prepare_segment":
            image_key = None
            prepared_image = None
            image_s = 0.0
            image_cache_hit = True
            if image_bytes:
                image_key, prepared_image, image_s, image_cache_hit = (
                    self._encode_reference_image_synchronized(image_bytes)
                )
            prompt_t0 = time.perf_counter()
            conditional = self.text_encoder(text_prompts=[prompt])
            torch.cuda.synchronize(self.device)
            prompt_s = time.perf_counter() - prompt_t0
            profile = dict(getattr(self.text_encoder, "last_profile", {}))
            if self.rank == _DRIVER_RANK:
                yield {
                    "video_context": conditional["video_context"].detach().to("cpu").contiguous(),
                    "audio_context": conditional["audio_context"].detach().to("cpu").contiguous(),
                    "attention_mask": conditional["attention_mask"].detach().to("cpu").contiguous(),
                    "image_latent": (
                        prepared_image.detach().to("cpu").contiguous()
                        if prepared_image is not None
                        else None
                    ),
                    "image_key": image_key,
                    "image_s": image_s,
                    "image_cache_hit": image_cache_hit,
                    "prompt_s": prompt_s,
                    "prompt_cache_hit": bool(profile.get("cache_hit", False)),
                    "gemma_tokens": int(profile.get("gemma_tokens", 0)),
                    "full_tokens": int(profile.get("full_tokens", 0)),
                }
            else:
                yield None
            return

        if op != "decode":
            raise ValueError(f"unknown split auxiliary operation: {op!r}")
        if video_latent is None:
            raise ValueError("split decode requires video_latent")
        pixel_frames = int(pixel_frames)
        if pixel_frames <= 0:
            raise ValueError("split decode requires a positive pixel_frames count")
        emitted_video_frames = int(emitted_video_frames)
        emitted_audio_samples = int(emitted_audio_samples)
        if emitted_video_frames < 0 or emitted_audio_samples < 0:
            raise ValueError("split decode offsets must be non-negative")

        decode_t0 = time.perf_counter()
        decoded_audio = None
        audio_start = None
        audio_end = None
        with torch.cuda.stream(self.decode_stream):
            latent_f = video_latent.to(device=self.device, dtype=self.dtype)
            latent_bcfhw = latent_f.permute(0, 2, 1, 3, 4).contiguous()
            chunks = list(
                self.video_decoder.decode_video(
                    latent_bcfhw,
                    tiling_config=None,
                    device_fn=lambda _batch: self.device,
                )
            )
            all_frames = torch.cat(chunks, dim=0) if self.rank == _DRIVER_RANK else None
            if self.rank == _DRIVER_RANK and audio_latent is not None:
                if self.audio_decoder is None:
                    raise RuntimeError("auxiliary audio decoder was not initialized")
                audio_start = torch.cuda.Event(enable_timing=True)
                audio_end = torch.cuda.Event(enable_timing=True)
                audio_start.record(self.decode_stream)
                decoded_audio = self.audio_decoder.decode_to_waveform(
                    audio_latent.to(device=self.device, dtype=self.dtype)
                )
                audio_end.record(self.decode_stream)
        self.decode_stream.synchronize()
        self.vae_epoch_barrier.wait()
        if self.rank != _DRIVER_RANK:
            yield None
            return
        if all_frames is None:
            raise RuntimeError("auxiliary driver received no distributed VAE frames")

        total_video_frames = int(all_frames.shape[0])
        if emitted_video_frames > total_video_frames:
            raise RuntimeError(
                "split video decode offset exceeds the cumulative frame count: "
                f"{emitted_video_frames}>{total_video_frames}"
            )
        new_frames = all_frames[emitted_video_frames:]
        frames_cpu = (
            new_frames
            .mul(255)
            .round()
            .to(torch.uint8)
            .cpu()
            .contiguous()
        )
        audio_samples = None
        total_audio_samples = 0
        if decoded_audio is not None:
            waveform = self._waveform_to_cpu(decoded_audio)
            total_audio_samples = int(waveform.shape[-1])
            if emitted_audio_samples > total_audio_samples:
                raise RuntimeError(
                    "split audio decode offset exceeds the cumulative sample count: "
                    f"{emitted_audio_samples}>{total_audio_samples}"
                )
            if total_audio_samples > emitted_audio_samples:
                new_audio = waveform[:, emitted_audio_samples:]
                audio_samples = (
                    new_audio.transpose(0, 1)
                    .float()
                    .clamp_(-1.0, 1.0)
                    .cpu()
                    .contiguous()
                )
        audio_decode_s = (
            float(audio_start.elapsed_time(audio_end)) / 1000.0
            if audio_start is not None and audio_end is not None
            else 0.0
        )
        yield {
            "frames": frames_cpu,
            "audio_samples": audio_samples,
            "audio_sample_rate": self.audio_sample_rate,
            "total_video_frames": total_video_frames,
            "total_audio_samples": total_audio_samples,
            "decode_s": time.perf_counter() - decode_t0,
            "audio_decode_s": audio_decode_s,
        }


class SplitDistributedStreamingBackend:
    """Controller-side orchestration for a DiT4 + Aux4 physical layout."""

    def __init__(
        self,
        dit_controller,
        aux_controller,
        *,
        fps: float = 24.0,
        seed: int = 12345,
        total_blocks: int = 3,
        continuation_blocks: int | None = None,
        idle_continuation_blocks: int | None = None,
        user_command_frames: int = 81,
        idle_command_frames: int = 33,
        prompt_cache_size: int = 16,
        image_cache_size: int = 8,
        gemma_compact_multiple: int = 64,
        idle_prompts: tuple[str, ...] = (),
        continuation_mode: str = "anchor_history",
    ) -> None:
        self.dit_controller = dit_controller
        self.aux_controller = aux_controller
        self.fps = float(fps)
        self.total_blocks = int(total_blocks)
        self.user_command_frames = int(user_command_frames)
        self.idle_command_frames = int(idle_command_frames)
        self.continuation_blocks = (
            max(1, int(continuation_blocks))
            if continuation_blocks is not None
            else max(1, self.total_blocks - 1)
        )
        self.idle_continuation_blocks = (
            max(1, int(idle_continuation_blocks))
            if idle_continuation_blocks is not None
            else self.continuation_blocks
        )
        self.prompt_cache_size = int(prompt_cache_size)
        self.image_cache_size = int(image_cache_size)
        self.gemma_compact_multiple = int(gemma_compact_multiple)
        self.preflight_overlap = False
        self.idle_prompts = tuple(idle_prompts)
        self.continuation_mode = str(continuation_mode)
        self.worker_layout = "dit4_aux4"
        self._seed = int(seed)
        self._lock = threading.Lock()

    def _next_seed(self) -> int:
        with self._lock:
            seed = self._seed
            self._seed += 1
            return seed

    @staticmethod
    def _single_result(controller, **kwargs) -> dict[str, Any]:
        stream = controller.stream(**kwargs)
        result = None
        try:
            for item in stream:
                if item is not None:
                    result = dict(item)
        finally:
            stream.drain()
        if result is None:
            raise RuntimeError("split auxiliary fleet returned no driver result")
        return result

    def preencode_reference(self, image_bytes: bytes) -> dict[str, object]:
        if not image_bytes:
            raise ValueError("reference image is required")
        result = self._single_result(
            self.aux_controller,
            op="preencode_image",
            image_bytes=image_bytes,
        )
        return {
            "preencoded": bool(result.get("preencoded", False)),
            "image_key": result.get("image_key"),
            "image_s": float(result.get("image_s", 0.0)),
            "image_cache_hit": bool(result.get("image_cache_hit", False)),
        }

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
        if not continue_session and not image_bytes:
            raise ValueError("the first pseudo-infinite segment requires a reference image")
        preflight_t0 = time.perf_counter()
        prepared = self._single_result(
            self.aux_controller,
            op="prepare_segment",
            prompt=prompt,
            image_bytes=image_bytes,
        )
        preflight_s = time.perf_counter() - preflight_t0
        image_latent = prepared.get("image_latent")
        if not continue_session and not isinstance(image_latent, torch.Tensor):
            raise RuntimeError("split auxiliary preflight returned no image latent")

        seed = self._next_seed()
        segment_t0 = time.perf_counter()
        gen_stream = self.dit_controller.stream(
            video_context=prepared["video_context"],
            audio_context=prepared["audio_context"],
            attention_mask=prepared["attention_mask"],
            image_latent=image_latent,
            image_strength=float(image_strength),
            seed=seed,
            session_id=session_id,
            continue_session=bool(continue_session),
            reset_session=not bool(continue_session),
            segment_index=int(segment_index),
            target_frames=int(target_frames or self.user_command_frames),
        )
        video_blocks: list[torch.Tensor] = []
        audio_blocks: list[torch.Tensor] = []
        decoded_video_frames = 0
        decoded_audio_samples = 0
        emitted = 0
        try:
            for item in gen_stream:
                if item is None:
                    continue
                is_prefix = bool(item.get("is_prefix", False))
                decode_prefix = bool(item.get("decode_prefix", is_prefix))
                if is_prefix and not decode_prefix:
                    continue
                video_block = item.get("video_latent")
                if not isinstance(video_block, torch.Tensor):
                    raise RuntimeError("split DiT event is missing its video latent")
                video_blocks.append(video_block)
                audio_block = item.get("audio_latent")
                if isinstance(audio_block, torch.Tensor):
                    audio_blocks.append(audio_block)

                latent_prefix = torch.cat(video_blocks, dim=1).contiguous()
                audio_prefix = (
                    torch.cat(audio_blocks, dim=1).contiguous()
                    if audio_blocks
                    else None
                )
                decoded = self._single_result(
                    self.aux_controller,
                    op="decode",
                    video_latent=latent_prefix,
                    audio_latent=audio_prefix,
                    pixel_frames=int(item["pixel_frames"]),
                    emitted_video_frames=decoded_video_frames,
                    emitted_audio_samples=decoded_audio_samples,
                )
                decoded_video_frames = int(decoded["total_video_frames"])
                decoded_audio_samples = int(decoded.get("total_audio_samples", 0))
                if is_prefix:
                    print(
                        "[profile] split_prefix "
                        f"seed={seed} segment={segment_index} "
                        f"block={int(item['block_idx'])} decode_prefix=1 "
                        f"decode_s={float(decoded.get('decode_s', 0.0)):.6f} "
                        f"audio_decode_s={float(decoded.get('audio_decode_s', 0.0)):.6f} "
                        f"request_elapsed_s={time.perf_counter() - segment_t0:.6f}",
                        flush=True,
                    )
                    continue
                if emitted == 0:
                    print(
                        "[profile] split_preflight "
                        f"segment={segment_index} total_s={preflight_s:.6f} "
                        f"prompt_s={float(prepared.get('prompt_s', 0.0)):.6f} "
                        f"image_s={float(prepared.get('image_s', 0.0)):.6f} "
                        f"prompt_cache_hit={int(bool(prepared.get('prompt_cache_hit', False)))} "
                        f"image_cache_hit={int(bool(prepared.get('image_cache_hit', False)))}",
                        flush=True,
                    )
                print(
                    "[profile] split "
                    f"seed={seed} segment={segment_index} "
                    f"block={int(item['block_idx'])} "
                    f"generation_s={float(item.get('generation_s', 0.0)):.6f} "
                    f"decode_s={float(decoded.get('decode_s', 0.0)):.6f} "
                    f"audio_decode_s={float(decoded.get('audio_decode_s', 0.0)):.6f} "
                    f"request_elapsed_s={time.perf_counter() - segment_t0:.6f}",
                    flush=True,
                )
                frames = decoded["frames"]
                if isinstance(frames, torch.Tensor):
                    frames = frames.numpy()
                audio_samples = decoded.get("audio_samples")
                if isinstance(audio_samples, torch.Tensor):
                    audio_samples = audio_samples.numpy()
                expected_pixel_frames = int(item["pixel_frames"])
                if int(frames.shape[0]) != expected_pixel_frames:
                    raise RuntimeError(
                        "split VAE produced an unexpected visible frame count: "
                        f"{int(frames.shape[0])}!={expected_pixel_frames}"
                    )
                yield FrameBatch(
                    request_id=request_id,
                    block_idx=int(block_offset) + emitted,
                    frames=np.asarray(frames, dtype=np.uint8),
                    audio_samples=(
                        np.asarray(audio_samples, dtype=np.float32)
                        if audio_samples is not None
                        else None
                    ),
                    audio_sample_rate=int(decoded.get("audio_sample_rate", 0)),
                    generation_s=float(item.get("generation_s", 0.0)),
                    decode_s=float(decoded.get("decode_s", 0.0)),
                    audio_decode_s=float(decoded.get("audio_decode_s", 0.0)),
                    segment_index=int(segment_index),
                    segment_block_idx=int(item["block_idx"]),
                    latent_handoff=bool(item.get("latent_handoff", False)),
                )
                emitted += 1
        finally:
            gen_stream.drain()
        if emitted <= 0:
            raise RuntimeError("split pseudo-infinite segment produced no visible blocks")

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
            target_frames=self.user_command_frames,
        )


class DistributedGemmaRunner(MGPURunner):
    """Gemma TP4 plus one text-only Qwen dialogue model on the driver GPU."""

    @torch.inference_mode()
    def setup(
        self,
        *,
        base_checkpoint: str,
        gemma_path: str,
        fp32: bool,
        prompt_cache_size: int,
        gemma_compact_multiple: int,
        idle_prompts: list[str],
        dialogue_model_path: str,
        dialogue_enabled: bool,
        dialogue_max_chars: int,
        dialogue_max_new_tokens: int,
        dialogue_history_turns: int,
    ) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if self.world_size != 4:
            raise ValueError(f"split Gemma fleet requires exactly 4 ranks; got {self.world_size}")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.float32 if fp32 else torch.bfloat16
        self.text_encoder = build_distributed_text_encoder(
            checkpoint_path=base_checkpoint,
            gemma_path=gemma_path,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.gemma_group,
            cache_size=prompt_cache_size,
            compact_multiple=gemma_compact_multiple,
        )
        self.text_encoder.warmup()
        warmed_prompts: list[str] = []
        for prompt in idle_prompts:
            normalized = str(prompt).strip()
            if not normalized or normalized in warmed_prompts:
                continue
            conditional = self.text_encoder(text_prompts=[normalized])
            del conditional
            warmed_prompts.append(normalized)
        self.dialogue_model = None
        if self.rank == _DRIVER_RANK and dialogue_enabled:
            self.dialogue_model = QwenDialogueModel(
                dialogue_model_path,
                device=self.device,
                max_chars=dialogue_max_chars,
                max_new_tokens=dialogue_max_new_tokens,
                history_turns=dialogue_history_turns,
            )
        if self.rank == _DRIVER_RANK:
            print(
                "[init] rear Gemma+Qwen fleet ready "
                f"world=4 prompts={len(warmed_prompts)} "
                f"compact_multiple={gemma_compact_multiple} "
                f"dialogue={int(bool(dialogue_enabled))} "
                f"dialogue_model={dialogue_model_path if dialogue_enabled else 'disabled'}",
                flush=True,
            )

    @torch.inference_mode()
    def __call__(
        self,
        *,
        operation: str = "encode_prompt",
        prompt: str = "",
        message: str = "",
        session_id: str = "",
    ) -> Iterator[dict[str, Any] | None]:
        if operation == "dialogue":
            if self.rank == _DRIVER_RANK:
                try:
                    if self.dialogue_model is None:
                        raise RuntimeError("Qwen dialogue model is disabled")
                    result = self.dialogue_model.generate(
                        message,
                        session_id=session_id,
                    )
                except Exception as exc:
                    # A dialogue failure is rank-0-only.  Returning a small
                    # error envelope lets every rank publish its terminal and
                    # keeps the Gemma fleet usable for later prompt encoding.
                    try:
                        error_message = str(exc).strip()
                    except Exception:
                        error_message = ""
                    if not error_message:
                        try:
                            error_message = repr(exc)
                        except Exception:
                            error_message = "<unprintable exception>"
                    print(
                        "[dialogue:error] "
                        f"{type(exc).__name__}: {error_message}",
                        flush=True,
                    )
                    yield {
                        "dialogue_result_ok": False,
                        "dialogue_error": error_message[:2_000],
                        "dialogue_error_type": type(exc).__name__,
                    }
                else:
                    yield result
            else:
                yield None
            return
        if operation != "encode_prompt":
            raise ValueError(f"unknown rear-fleet operation {operation!r}")
        started = time.perf_counter()
        conditional = self.text_encoder(text_prompts=[prompt])
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        profile = dict(getattr(self.text_encoder, "last_profile", {}))
        if self.rank == _DRIVER_RANK:
            yield {
                "video_context": conditional["video_context"].detach().to("cpu").contiguous(),
                "audio_context": conditional["audio_context"].detach().to("cpu").contiguous(),
                "attention_mask": conditional["attention_mask"].detach().to("cpu").contiguous(),
                "prompt_s": elapsed,
                "prompt_cache_hit": bool(profile.get("cache_hit", False)),
                "gemma_tokens": int(profile.get("gemma_tokens", 0)),
                "full_tokens": int(profile.get("full_tokens", 0)),
            }
        else:
            yield None


class SplitGemmaConditionedStreamingBackend:
    """Gemma4 conditions a front DiT+AV-VAE4 colocated generation fleet."""

    def __init__(
        self,
        front_controller,
        gemma_controller,
        *,
        fps: float = 24.0,
        seed: int = 12345,
        total_blocks: int = 3,
        continuation_blocks: int | None = None,
        idle_continuation_blocks: int | None = None,
        user_command_frames: int = 81,
        idle_command_frames: int = 33,
        prompt_cache_size: int = 16,
        image_cache_size: int = 8,
        gemma_compact_multiple: int = 64,
        idle_prompts: tuple[str, ...] = (),
        continuation_mode: str = "anchor_history",
        dialogue_enabled: bool = True,
        dialogue_model_name: str = "Qwen3.5-4B",
        dialogue_max_chars: int = 10,
    ) -> None:
        self.front_controller = front_controller
        self.gemma_controller = gemma_controller
        self.fps = float(fps)
        self.total_blocks = int(total_blocks)
        self.user_command_frames = int(user_command_frames)
        self.idle_command_frames = int(idle_command_frames)
        self.continuation_blocks = (
            max(1, int(continuation_blocks))
            if continuation_blocks is not None
            else max(1, self.total_blocks - 1)
        )
        self.idle_continuation_blocks = (
            max(1, int(idle_continuation_blocks))
            if idle_continuation_blocks is not None
            else self.continuation_blocks
        )
        self.prompt_cache_size = int(prompt_cache_size)
        self.image_cache_size = int(image_cache_size)
        self.gemma_compact_multiple = int(gemma_compact_multiple)
        self.preflight_overlap = False
        self.idle_prompts = tuple(idle_prompts)
        self.continuation_mode = str(continuation_mode)
        self.worker_layout = "ditvae4_gemma4"
        self.dialogue_enabled = bool(dialogue_enabled)
        self.dialogue_model_name = str(dialogue_model_name)
        self.dialogue_model_device = "gemma-fleet-driver"
        self.dialogue_max_chars = int(dialogue_max_chars)
        self.dialogue_thinking = False
        self._seed = int(seed)
        self._lock = threading.Lock()
        self._gemma_lock = threading.Lock()

    def _next_seed(self) -> int:
        with self._lock:
            seed = self._seed
            self._seed += 1
            return seed

    @staticmethod
    def _single_result(controller, **kwargs) -> dict[str, Any]:
        stream = controller.stream(**kwargs)
        result = None
        try:
            for item in stream:
                if item is not None:
                    result = dict(item)
        finally:
            stream.drain()
        if result is None:
            raise RuntimeError("split fleet returned no driver result")
        return result

    def preencode_reference(self, image_bytes: bytes) -> dict[str, object]:
        if not image_bytes:
            raise ValueError("reference image is required")
        result = self._single_result(
            self.front_controller,
            prompt="",
            seed=0,
            image_bytes=image_bytes,
            image_strength=1.0,
            preencode_only=True,
        )
        if not result.get("preencoded"):
            raise RuntimeError("front VAE reference pre-encoding returned no result")
        return result

    def generate_dialogue(
        self,
        message: str,
        *,
        session_id: str,
    ) -> dict[str, Any]:
        if not self.dialogue_enabled:
            raise ValueError("dialogue model is disabled")
        with self._gemma_lock:
            result = self._single_result(
                self.gemma_controller,
                operation="dialogue",
                message=message,
                session_id=session_id,
            )
        if result.get("dialogue_result_ok") is False:
            error_type = str(result.get("dialogue_error_type", "Exception"))
            error_message = str(result["dialogue_error"])
            raise RuntimeError(
                f"Qwen dialogue failed with {error_type}: {error_message}"
            )
        return result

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
        if not continue_session and not image_bytes:
            raise ValueError("the first pseudo-infinite segment requires a reference image")
        condition_t0 = time.perf_counter()
        with self._gemma_lock:
            conditioning = self._single_result(
                self.gemma_controller,
                operation="encode_prompt",
                prompt=prompt,
            )
        condition_dispatch_s = time.perf_counter() - condition_t0
        seed = self._next_seed()
        stream = self.front_controller.stream(
            prompt=prompt,
            seed=seed,
            image_bytes=image_bytes,
            image_strength=float(image_strength),
            session_id=session_id,
            continue_session=bool(continue_session),
            reset_session=not bool(continue_session),
            segment_index=int(segment_index),
            video_context=conditioning["video_context"],
            audio_context=conditioning["audio_context"],
            attention_mask=conditioning["attention_mask"],
            target_frames=int(target_frames or self.user_command_frames),
        )
        emitted = 0
        try:
            for item in stream:
                if item is None:
                    continue
                if emitted == 0:
                    print(
                        "[profile] rear_gemma "
                        f"segment={segment_index} dispatch_s={condition_dispatch_s:.6f} "
                        f"prompt_s={float(conditioning.get('prompt_s', 0.0)):.6f} "
                        f"cache_hit={int(bool(conditioning.get('prompt_cache_hit', False)))} "
                        f"tokens={int(conditioning.get('gemma_tokens', 0))}/"
                        f"{int(conditioning.get('full_tokens', 0))}",
                        flush=True,
                    )
                frames = item["frames"]
                if isinstance(frames, torch.Tensor):
                    frames = frames.numpy()
                audio_samples = item.get("audio_samples")
                if isinstance(audio_samples, torch.Tensor):
                    audio_samples = audio_samples.numpy()
                yield FrameBatch(
                    request_id=request_id,
                    block_idx=int(block_offset) + emitted,
                    frames=np.asarray(frames, dtype=np.uint8),
                    audio_samples=(
                        np.asarray(audio_samples, dtype=np.float32)
                        if audio_samples is not None
                        else None
                    ),
                    audio_sample_rate=int(item.get("audio_sample_rate", 0)),
                    generation_s=float(item["generation_s"]),
                    decode_s=float(item["decode_s"]),
                    audio_decode_s=float(item.get("audio_decode_s", 0.0)),
                    segment_index=int(segment_index),
                    segment_block_idx=int(item["block_idx"]),
                    latent_handoff=bool(item.get("latent_handoff", False)),
                )
                emitted += 1
        finally:
            stream.drain()
        if emitted <= 0:
            raise RuntimeError("front DiT+VAE fleet produced no visible blocks")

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
            target_frames=self.user_command_frames,
        )
