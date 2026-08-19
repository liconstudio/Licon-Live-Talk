from __future__ import annotations

import hashlib
import io
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.multiprocessing import Queue
from PIL import Image
from ltx_causal.config import (
    AUDIO_LATENT_FPS,
    AUDIO_VAE_TEMPORAL_COMPRESSION,
)
from ltx_causal.attention.mask_builder import (
    AUDIO_FRAMES_FIRST_BLOCK,
    VIDEO_VAE_TEMPORAL_COMPRESSION,
)
from ltx_pipelines.utils.media_io import (
    normalize_images,
    preprocess as preprocess_image_crf,
    resize_and_center_crop,
)

from ltx_pipelines.multigpu.runner import MGPURunner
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


def _decoded_video_frames_from_latents(latent_frames: int) -> int:
    """Exact output length of the configured causal video VAE."""
    latent_frames = int(latent_frames)
    if latent_frames <= 0:
        return 0
    return 1 + (latent_frames - 1) * VIDEO_VAE_TEMPORAL_COMPRESSION


def _decoded_audio_samples_from_latents(
    latent_frames: int,
    *,
    output_sample_rate: int,
) -> int:
    """Exact causal Audio-VAE + vocoder output length without decoding.

    One audio latent expands to four mel frames. Causal decoding removes the
    first three mel frames, and the vocoder maps the remaining 100-Hz mel
    stream to its configured output sample rate.
    """
    latent_frames = int(latent_frames)
    if latent_frames <= 0:
        return 0
    output_sample_rate = int(output_sample_rate)
    if output_sample_rate <= 0:
        raise ValueError("audio output sample rate must be positive")
    mel_frames = 1 + (latent_frames - 1) * AUDIO_VAE_TEMPORAL_COMPRESSION
    mel_fps = AUDIO_LATENT_FPS * AUDIO_VAE_TEMPORAL_COMPRESSION
    exact_samples = mel_frames * output_sample_rate / mel_fps
    samples = int(round(exact_samples))
    if abs(exact_samples - samples) > 1e-9:
        raise ValueError(
            "audio prefix length does not map to an integral waveform length: "
            f"latent_frames={latent_frames} output_sample_rate={output_sample_rate}"
        )
    return samples


def _use_concurrent_audio_decode(
    requested: bool,
    *,
    rank: int,
    has_audio: bool,
) -> bool:
    """Limit the opt-in overlap to the rank that owns the Audio VAE."""
    return bool(requested and rank == _DRIVER_RANK and has_audio)


def _use_terminal_batch_decode(
    requested: bool,
    *,
    latent_handoff: bool,
    visible_blocks: int,
) -> bool:
    """Limit the request to two-block continuation segments.

    The playback queue holds two blocks, so deferring both visible VAE decodes
    until the terminal latent is ready preserves the existing one-segment
    lookahead contract.  Initial generation and longer user continuations keep
    the normal per-block decode path.
    """
    return bool(requested and latent_handoff and int(visible_blocks) == 2)


def _use_merge_idle_visible_blocks(
    requested: bool,
    *,
    latent_handoff: bool,
    target_frames: int,
    idle_target_frames: int,
    fps: float,
    continuation_mode: str,
    prefix_video_frames: int,
    history_video_frames: int,
    visible_blocks: int,
) -> bool:
    """Gate merge6 to the one audited 24-FPS idle continuation geometry."""
    return bool(
        requested
        and latent_handoff
        and int(target_frames) == 49
        and int(idle_target_frames) == 49
        and float(fps) == 24.0
        and str(continuation_mode) == "anchor_history"
        and int(prefix_video_frames) == 4
        and int(history_video_frames) == 3
        and int(visible_blocks) == 2
    )


def _use_merge_user_visible_pairs(
    requested: bool,
    *,
    latent_handoff: bool,
    target_frames: int,
    user_target_frames: int,
    idle_target_frames: int,
    fps: float,
    continuation_mode: str,
    prefix_video_frames: int,
    history_video_frames: int,
    visible_blocks: int,
) -> bool:
    """Gate pair-merge to the audited 121-frame user continuation only."""
    return bool(
        requested
        and latent_handoff
        and int(target_frames) == 121
        and int(user_target_frames) == 121
        and int(idle_target_frames) == 49
        and float(fps) == 24.0
        and str(continuation_mode) == "anchor_history"
        and int(prefix_video_frames) == 4
        and int(history_video_frames) == 3
        and int(visible_blocks) == 5
    )


def _next_visible_kv_local_tokens(
    requested: bool,
    *,
    latent_handoff: bool,
    is_prefix: bool,
    video_end: int,
    total_video_frames: int,
    regular_video_frames: int,
    video_frame_tokens: int,
    world_size: int,
) -> int | None:
    """Return the next visible block's cumulative per-rank KV token count."""
    if not requested or not latent_handoff or is_prefix:
        return None
    video_end = int(video_end)
    total_video_frames = int(total_video_frames)
    if video_end >= total_video_frames:
        return None
    next_video_end = min(
        video_end + int(regular_video_frames),
        total_video_frames,
    )
    global_tokens = next_video_end * int(video_frame_tokens)
    world_size = int(world_size)
    if world_size <= 0 or global_tokens % world_size:
        raise ValueError(
            "next video KV layout must divide the sequence-parallel world size: "
            f"tokens={global_tokens} world_size={world_size}"
        )
    return global_tokens // world_size


def _split_terminal_outputs(
    frames: torch.Tensor,
    audio_samples: torch.Tensor | None,
    *,
    frame_counts: list[int],
    audio_sample_counts: list[int],
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Split one cumulative decode back into original logical block batches."""
    if not frame_counts or len(frame_counts) != len(audio_sample_counts):
        raise ValueError("terminal batch boundaries must be non-empty and aligned")
    if any(int(count) <= 0 for count in frame_counts):
        raise ValueError("terminal video block sizes must be positive")
    if any(int(count) < 0 for count in audio_sample_counts):
        raise ValueError("terminal audio block sizes cannot be negative")
    if int(frames.shape[0]) != sum(int(count) for count in frame_counts):
        raise ValueError(
            "terminal video decode length does not match block boundaries: "
            f"decoded={int(frames.shape[0])} expected={sum(frame_counts)}"
        )
    if audio_samples is None:
        if any(audio_sample_counts):
            raise ValueError("terminal audio boundaries require decoded audio")
    elif int(audio_samples.shape[0]) != sum(int(count) for count in audio_sample_counts):
        raise ValueError(
            "terminal audio decode length does not match block boundaries: "
            f"decoded={int(audio_samples.shape[0])} expected={sum(audio_sample_counts)}"
        )

    outputs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    frame_start = 0
    audio_start = 0
    for frame_count, audio_count in zip(frame_counts, audio_sample_counts):
        frame_end = frame_start + int(frame_count)
        audio_end = audio_start + int(audio_count)
        frame_chunk = frames[frame_start:frame_end].contiguous()
        audio_chunk = (
            audio_samples[audio_start:audio_end].contiguous()
            if audio_samples is not None
            else None
        )
        outputs.append((frame_chunk, audio_chunk))
        frame_start = frame_end
        audio_start = audio_end
    return outputs


def _merged_visible_output_plan(
    event: dict[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
    """Validate merge metadata and return logical indices/video/audio sizes."""
    merged_idle = bool(event.get("merged_idle_visible_blocks", False))
    merged_user = bool(event.get("merged_user_visible_pairs", False))
    if not (merged_idle or merged_user):
        return None
    if merged_idle and merged_user:
        raise RuntimeError("idle and user merge modes cannot share one physical block")

    indices = tuple(int(value) for value in event.get("logical_block_indices", ()))
    pixel_frames = tuple(
        int(value) for value in event.get("logical_pixel_frames", ())
    )
    audio_frames = tuple(
        int(value) for value in event.get("logical_audio_frames", ())
    )
    physical = (
        int(event["block_idx"]),
        int(event["video_start"]),
        int(event["video_end"]),
        int(event["audio_start"]),
        int(event["audio_end"]),
    )
    if merged_idle:
        expected = ((2, 3), (24, 24), (25, 25), (2, 7, 13, 51, 101))
    else:
        expected_by_physical_block = {
            2: ((2, 3), (24, 24), (25, 25), (2, 7, 13, 51, 101)),
            3: ((4, 5), (24, 24), (25, 25), (3, 13, 19, 101, 151)),
            4: ((6,), (24,), (25,), (4, 19, 22, 151, 176)),
        }
        expected = expected_by_physical_block.get(int(event["block_idx"]))
        if expected is None:
            raise RuntimeError("user visible-pair merge has an unknown physical block")
    if (indices, pixel_frames, audio_frames, physical) != expected:
        raise RuntimeError(
            "visible merge metadata does not match the audited logical geometry: "
            f"got {(indices, pixel_frames, audio_frames, physical)} expected {expected}"
        )
    return indices, pixel_frames, audio_frames


@dataclass
class _ImagePreencodeTask:
    key: str
    cached: torch.Tensor | None
    all_cache_hit: bool
    started_at: float
    thread: threading.Thread | None = None
    result: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SessionLatents:
    video_tail: torch.Tensor
    audio_tail: torch.Tensor | None
    segment_index: int
    video_anchor: torch.Tensor | None = None
    audio_anchor: torch.Tensor | None = None


def _cuda_stream_priority_range() -> tuple[int, int]:
    """Return (least, greatest) CUDA priorities across supported torch APIs."""
    priority_range = getattr(torch.cuda.Stream, "priority_range", None)
    if callable(priority_range):
        return priority_range()

    legacy_priority_range = getattr(torch.cuda, "get_stream_priority_range", None)
    if callable(legacy_priority_range):
        return legacy_priority_range()

    # CUDA accepts priority=0 on versions that expose neither query API.
    return 0, 0


class DistributedCausalRunner(MGPURunner):
    """SPMD causal generator with colocated, spatially sharded VAE decode."""

    @torch.inference_mode()
    def setup(
        self,
        *,
        base_checkpoint: str,
        generator_checkpoint: str,
        gemma_path: str,
        vae_queue: Queue,
        vae_epoch_barrier: Any,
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
        skip_terminal_context_refresh: bool,
        skip_history_prefix_decode: bool,
        concurrent_av_decode: bool,
        terminal_batch_decode: bool,
        merge_idle_visible_blocks: bool,
        merge_user_visible_pairs: bool,
        prime_next_kv_layout: bool,
        kv_layout_pool: bool,
        anchor_kv_cache_size: int,
        num_train_timestep: int,
        use_ema: bool,
        fp32: bool,
        disable_causal_mask: bool,
        enable_causal_log_rescale: bool,
        sp_max_tokens: int,
        parallel_mode: str,
        a2a_num_sms: int | None,
        attention_backend: str,
        attention_fallback: str,
        generator_quantization: str,
        prompt_cache_size: int,
        image_cache_size: int,
        gemma_compact_multiple: int,
        preflight_overlap: bool,
        idle_prompts: list[str],
        session_cache_size: int,
        continuation_mode: str,
        dialogue_model_path: str,
        dialogue_enabled: bool,
        dialogue_max_chars: int,
        dialogue_max_new_tokens: int,
        dialogue_history_turns: int,
        external_conditioning: bool = False,
    ) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.float32 if fp32 else torch.bfloat16
        self.fps = float(fps)
        self.image_cache_size = int(image_cache_size)
        self.preflight_overlap = bool(preflight_overlap)
        self.external_conditioning = bool(external_conditioning)
        self.skip_terminal_context_refresh = bool(skip_terminal_context_refresh)
        self.skip_history_prefix_decode = bool(skip_history_prefix_decode)
        self.concurrent_av_decode = bool(concurrent_av_decode)
        self.terminal_batch_decode = bool(terminal_batch_decode)
        self.merge_idle_visible_blocks = bool(merge_idle_visible_blocks)
        self.merge_user_visible_pairs = bool(merge_user_visible_pairs)
        self.prime_next_kv_layout = bool(prime_next_kv_layout)
        self.kv_layout_pool = bool(kv_layout_pool)
        if self.prime_next_kv_layout and self.kv_layout_pool:
            raise ValueError("next-KV layout priming and the KV layout pool are mutually exclusive")
        self.anchor_kv_cache_size = int(anchor_kv_cache_size)
        self.prefix_video_frames = int(num_frame_per_block_first)
        self.history_video_frames = int(num_frame_per_block)
        self.continuation_mode = str(continuation_mode)
        if self.continuation_mode not in {"rolling_tail", "anchor_history"}:
            raise ValueError(
                "continuation_mode must be 'rolling_tail' or 'anchor_history'"
            )
        if self.merge_idle_visible_blocks:
            if self.terminal_batch_decode:
                raise ValueError(
                    "idle visible-block merge and terminal batch decode are mutually exclusive"
                )
            if not self.skip_terminal_context_refresh:
                raise ValueError(
                    "idle visible-block merge requires terminal context refresh to be skipped"
                )
            if not self.skip_history_prefix_decode:
                raise ValueError(
                    "idle visible-block merge requires hidden history decode to be skipped"
                )
            if (
                self.continuation_mode != "anchor_history"
                or int(idle_num_frames) != 49
                or self.fps != 24.0
                or self.prefix_video_frames != 4
                or self.history_video_frames != 3
            ):
                raise ValueError(
                    "idle visible-block merge requires anchor_history, 24 FPS, "
                    "idle target 49, and 4+3 causal geometry"
                )
            if parse_int_list(denoising_step_list) != [1000, 909, 736, 387, 0]:
                raise ValueError(
                    "idle visible-block merge requires the strict four-forward "
                    "1000,909,736,387,0 schedule"
                )
        if self.merge_user_visible_pairs:
            if not self.skip_terminal_context_refresh:
                raise ValueError(
                    "user visible-pair merge requires terminal context refresh to be skipped"
                )
            if not self.skip_history_prefix_decode:
                raise ValueError(
                    "user visible-pair merge requires hidden history decode to be skipped"
                )
            if (
                self.continuation_mode != "anchor_history"
                or int(num_frames) != 121
                or int(idle_num_frames) != 49
                or self.fps != 24.0
                or self.prefix_video_frames != 4
                or self.history_video_frames != 3
            ):
                raise ValueError(
                    "user visible-pair merge requires anchor_history, 24 FPS, "
                    "user target 121, idle target 49, and 4+3 causal geometry"
                )
            if parse_int_list(denoising_step_list) != [1000, 909, 736, 387, 0]:
                raise ValueError(
                    "user visible-pair merge requires the strict four-forward "
                    "1000,909,736,387,0 schedule"
                )
        self.session_cache_size = int(session_cache_size)
        self.vae_epoch_barrier = vae_epoch_barrier
        least_priority, greatest_priority = _cuda_stream_priority_range()
        self.generator_stream = torch.cuda.Stream(device=self.device, priority=greatest_priority)
        # Decode is allowed to fill spare SM/HBM capacity but must not starve
        # generator TP collectives.
        self.decode_stream = torch.cuda.Stream(device=self.device, priority=least_priority)
        # Video VAE is spatially sharded over every DiT rank, while the native
        # Audio VAE + vocoder live only on the driver.  An opt-in second stream
        # lets the two independent decoder graphs overlap on the driver without
        # changing the default serial launch order.
        self.audio_decode_stream = (
            torch.cuda.Stream(device=self.device, priority=least_priority)
            if self.rank == _DRIVER_RANK and self.concurrent_av_decode
            else None
        )
        self.image_encode_stream = (
            torch.cuda.Stream(device=self.device, priority=greatest_priority)
            if self.rank == _DRIVER_RANK
            else None
        )

        self.height = int(height)
        self.width = int(width)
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
            kv_layout_pool=self.kv_layout_pool,
            attention_backend=attention_backend,
            attention_fallback=attention_fallback,
            generator_quantization=generator_quantization,
        )
        generator_model = getattr(self.generator, "model", None)
        self.sp_runtime = getattr(
            generator_model,
            "_causal_sequence_parallel",
            None,
        )
        if self.prime_next_kv_layout and self.sp_runtime is None:
            raise ValueError("next-KV layout priming requires sequence parallel mode")
        self.video_frame_tokens = (self.height // 32) * (self.width // 32)
        self.text_encoder = None
        if not self.external_conditioning:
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
        self._image_latent_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._image_cache_hit_flag = torch.zeros(1, device=self.device, dtype=torch.int32)
        self._session_latents: OrderedDict[str, _SessionLatents] = OrderedDict()
        self._session_presence_flag = torch.zeros(1, device=self.device, dtype=torch.int32)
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
        if self.audio_decoder is not None:
            # Pay one-time CUDA kernel/setup cost during server startup rather
            # than adding ~0.5 s to the first generated audio block.
            warm_audio = torch.zeros(1, 26, 128, device=self.device, dtype=self.dtype)
            self.audio_decoder.decode_to_waveform(warm_audio)
            torch.cuda.synchronize(self.device)
            del warm_audio
            print(f"[init] native audio stream ready: {self.audio_sample_rate} Hz", flush=True)
        self.video_decoder = build_distributed_video_decoder(
            checkpoint_path=base_checkpoint,
            device=self.device,
            dtype=self.dtype,
            group=self.groups.vae_group,
            queue=vae_queue,
            driver_global_rank=_DRIVER_RANK,
        )

        # Move one-time VAE/Gemma kernel initialization into service startup.
        if self.rank == _DRIVER_RANK:
            if self.image_encoder is None or self.image_encode_stream is None:
                raise RuntimeError("driver image encoder warmup is unavailable")
            with torch.inference_mode(), torch.cuda.stream(self.image_encode_stream):
                warm_image = torch.zeros(
                    1,
                    3,
                    1,
                    self.height,
                    self.width,
                    device=self.device,
                    dtype=self.dtype,
                )
                warm_latent = self.image_encoder.encode(warm_image)
            self.image_encode_stream.synchronize()
            del warm_image, warm_latent
            print("[init] reference image encoder ready", flush=True)
        dist.barrier(group=self.groups.transformer_group)
        warmed_prompts: list[str] = []
        if self.text_encoder is not None:
            self.text_encoder.warmup()
            for prompt in idle_prompts:
                normalized = str(prompt).strip()
                if not normalized or normalized in warmed_prompts:
                    continue
                warm_conditional = self._encode_prompt(normalized)
                del warm_conditional
                warmed_prompts.append(normalized)
        if self.rank == _DRIVER_RANK:
            if self.external_conditioning:
                print(
                    "[init] front DiT+VAE fleet ready for external Gemma conditioning "
                    f"image_cache={image_cache_size}",
                    flush=True,
                )
            else:
                print(
                    f"[init] compact Gemma ready: multiple={gemma_compact_multiple} "
                    f"prompt_cache={prompt_cache_size} image_cache={image_cache_size} "
                    f"idle_prompts={len(warmed_prompts)}",
                    flush=True,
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
            # empty_cache synchronizes allocators and destroys block overlap.
            clear_cuda_cache_per_round=False,
            skip_terminal_context_refresh=skip_terminal_context_refresh,
            anchor_kv_cache_size=self.anchor_kv_cache_size,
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

        # The hidden handoff prefix must not consume the command's visible
        # frame budget.  For an 81-frame command this canvas leaves exactly
        # 80 new frames after either rolling-tail or anchor+history context.
        prefix_video_latents = self.prefix_video_frames
        if self.continuation_mode == "anchor_history":
            prefix_video_latents += self.history_video_frames
        self._continuation_shapes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self._continuation_visible_blocks: dict[int, int] = {}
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
            visible_latents = int(continuation_video_shape[1]) - prefix_video_latents
            if visible_latents <= 0 or visible_latents % self.history_video_frames:
                raise ValueError(
                    "continuation canvas must contain complete visible causal blocks: "
                    f"latents={visible_latents} block={self.history_video_frames}"
                )
            self._continuation_visible_blocks[command_frames] = (
                visible_latents // self.history_video_frames
            )
        self.continuation_video_shape, self.continuation_audio_shape = (
            self._continuation_shapes[self.user_command_frames]
        )
        idle_video_shape, idle_audio_shape = self._continuation_shapes[
            self.idle_command_frames
        ]
        if self.rank == _DRIVER_RANK:
            print(
                "[init] continuation "
                f"mode={self.continuation_mode} "
                f"user_frames={self.user_command_frames} "
                f"idle_frames={self.idle_command_frames} "
                f"initial_latents={self.video_shape[1]}/{self.audio_shape[1]} "
                f"continuation_latents={self.continuation_video_shape[1]}/"
                f"{self.continuation_audio_shape[1]} "
                f"idle_continuation_latents={idle_video_shape[1]}/{idle_audio_shape[1]} "
                f"anchor={self.prefix_video_frames}/{self.prefix_audio_frames} "
                f"history={self.history_video_frames}/{self.history_audio_frames} "
                f"skip_history_prefix_decode={int(self.skip_history_prefix_decode)} "
                f"concurrent_av_decode={int(self.concurrent_av_decode)} "
                f"terminal_batch_decode={int(self.terminal_batch_decode)} "
                f"merge_idle_visible_blocks={int(self.merge_idle_visible_blocks)} "
                f"merge_user_visible_pairs={int(self.merge_user_visible_pairs)} "
                f"prime_next_kv_layout={int(self.prime_next_kv_layout)} "
                f"kv_layout_pool={int(self.kv_layout_pool)} "
                f"anchor_kv_cache={self.anchor_kv_cache_size}",
                flush=True,
            )
        self.dialogue_model = None
        if (
            self.rank == _DRIVER_RANK
            and dialogue_enabled
            and not self.external_conditioning
        ):
            self.dialogue_model = QwenDialogueModel(
                dialogue_model_path,
                device=self.device,
                max_chars=dialogue_max_chars,
                max_new_tokens=dialogue_max_new_tokens,
                history_turns=dialogue_history_turns,
            )
            print(
                "[init] colocated Qwen dialogue model ready "
                f"model={dialogue_model_path} max_chars={dialogue_max_chars} "
                "thinking=0",
                flush=True,
            )

    def _encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        if self.text_encoder is None:
            raise RuntimeError("this runner expects external Gemma conditioning")
        with torch.inference_mode(), torch.cuda.stream(self.generator_stream):
            conditional = self.text_encoder(text_prompts=[prompt])
        self.generator_stream.synchronize()
        return {
            key: value.to(
                device=self.device,
                dtype=self.dtype if value.is_floating_point() else value.dtype,
            )
            for key, value in conditional.items()
        }

    def _prepare_external_conditioning(
        self,
        video_context: torch.Tensor | None,
        audio_context: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        if video_context is None or audio_context is None or attention_mask is None:
            raise ValueError(
                "external conditioning requires video_context, audio_context, and attention_mask"
            )
        return {
            "video_context": video_context.to(device=self.device, dtype=self.dtype),
            "audio_context": audio_context.to(device=self.device, dtype=self.dtype),
            "attention_mask": attention_mask.to(
                device=self.device,
                dtype=(
                    self.dtype
                    if attention_mask.is_floating_point()
                    else attention_mask.dtype
                ),
            ),
        }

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
            evicted_session_id, evicted = self._session_latents.popitem(last=False)
            self.pipeline.invalidate_anchor_kv_cache(evicted_session_id)
            del evicted

    def _session_drop(self, session_id: str) -> None:
        old = self._session_latents.pop(session_id, None)
        self.pipeline.invalidate_anchor_kv_cache(session_id)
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
                f"session latent state diverged across ranks: {present}/{self.world_size} present"
            )
        if state is None:
            raise RuntimeError("local session state vanished after rank agreement")
        return state

    def _encode_reference_image_local(self, image_bytes: bytes) -> torch.Tensor:
        """Native TI2AV preprocessing without a PNG tempfile round trip."""
        if not image_bytes:
            raise ValueError("a reference image is required")
        if self.image_encoder is None or self.image_encode_stream is None:
            raise RuntimeError("driver image encoder was not initialized")
        with Image.open(io.BytesIO(image_bytes)) as uploaded:
            image_array = np.array(uploaded.convert("RGB"), dtype=np.uint8)
        image_array = np.ascontiguousarray(preprocess_image_crf(image_array))

        torch.cuda.set_device(self.device)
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
            image_latent = image_latent.to(device=self.device, dtype=self.dtype).contiguous()
        self.image_encode_stream.synchronize()
        return image_latent

    def _start_reference_image_preencode(self, image_bytes: bytes) -> _ImagePreencodeTask:
        if not image_bytes:
            raise ValueError("a reference image is required")
        key = hashlib.sha256(image_bytes).hexdigest()
        cached = self._image_cache_get(key)
        all_cache_hit = False
        if self.image_cache_size > 0:
            self._image_cache_hit_flag.fill_(1 if cached is not None else 0)
            dist.all_reduce(
                self._image_cache_hit_flag,
                op=dist.ReduceOp.MIN,
                group=self.groups.transformer_group,
            )
            all_cache_hit = int(self._image_cache_hit_flag.item()) == 1

        task = _ImagePreencodeTask(
            key=key,
            cached=cached,
            all_cache_hit=all_cache_hit,
            started_at=time.perf_counter(),
        )
        if all_cache_hit or self.rank != _DRIVER_RANK:
            return task
        if cached is not None:
            task.result["latent"] = cached
            task.result["encode_s"] = 0.0
            task.result["cache_hit"] = True
            return task

        def worker() -> None:
            encode_t0 = time.perf_counter()
            try:
                task.result["latent"] = self._encode_reference_image_local(image_bytes)
            except BaseException as exc:
                task.result["error"] = exc
            finally:
                task.result["encode_s"] = time.perf_counter() - encode_t0
                task.result["cache_hit"] = False

        task.thread = threading.Thread(
            target=worker,
            name="reference-image-preencoder",
            daemon=True,
        )
        task.thread.start()
        return task

    def _finish_reference_image_preencode(
        self,
        task: _ImagePreencodeTask,
    ) -> tuple[torch.Tensor, float, bool]:
        if task.all_cache_hit:
            if task.cached is None:
                raise RuntimeError("image cache agreement reported a missing local latent")
            return task.cached, 0.0, True
        if task.thread is not None:
            task.thread.join()

        src = dist.get_global_rank(self.groups.transformer_group, 0)
        image_latent = task.result.get("latent") if self.rank == _DRIVER_RANK else None
        error = task.result.get("error") if self.rank == _DRIVER_RANK else None
        control: list[dict[str, Any] | None] = [None]
        if self.rank == _DRIVER_RANK:
            control[0] = {
                "error": None if error is None else f"{type(error).__name__}: {error}",
                "shape": tuple(image_latent.shape) if image_latent is not None else None,
                "encode_s": float(task.result.get("encode_s", 0.0)),
                "cache_hit": bool(task.result.get("cache_hit", False)),
            }
        dist.broadcast_object_list(
            control,
            src=src,
            group=self.groups.transformer_group,
            device=self.device,
        )
        info = control[0]
        if info is None:
            raise RuntimeError("driver produced no reference-image control payload")
        if info["error"] is not None:
            raise RuntimeError(f"reference image encoding failed: {info['error']}")
        if info["shape"] is None:
            raise RuntimeError("driver produced no reference-image latent")
        if image_latent is None:
            image_latent = torch.empty(info["shape"], device=self.device, dtype=self.dtype)
        dist.broadcast(image_latent, src=src, group=self.groups.transformer_group)
        # Cache entries may be consumed later from the high-priority generator
        # stream, including by a separate request. Make the small latent
        # broadcast fully visible before publishing it into the persistent LRU.
        torch.cuda.current_stream(self.device).synchronize()
        self._image_cache_put(task.key, image_latent)
        return image_latent, float(info["encode_s"]), bool(info["cache_hit"])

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
        operation: str = "generate_segment",
        prompt: str = "",
        seed: int = 0,
        image_bytes: bytes = b"",
        image_strength: float = 1.0,
        preencode_only: bool = False,
        session_id: str = "",
        continue_session: bool = False,
        reset_session: bool = False,
        segment_index: int = 0,
        target_frames: int | None = None,
        video_context: torch.Tensor | None = None,
        audio_context: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> Iterator[dict[str, Any] | None]:
        if operation == "dialogue":
            if self.rank == _DRIVER_RANK:
                if self.dialogue_model is None:
                    raise RuntimeError("Qwen dialogue model is disabled")
                yield self.dialogue_model.generate(prompt, session_id=session_id)
            else:
                yield None
            return
        if operation != "generate_segment":
            raise ValueError(f"unknown colocated-fleet operation {operation!r}")
        request_t0 = time.perf_counter()
        if preencode_only:
            image_task = self._start_reference_image_preencode(image_bytes)
            image_latent, image_s, image_cache_hit = self._finish_reference_image_preencode(image_task)
            if self.rank == _DRIVER_RANK:
                print(
                    f"[profile] reference_preencode key={image_task.key[:12]} "
                    f"image_s={image_s:.6f} image_cache_hit={int(image_cache_hit)}",
                    flush=True,
                )
                yield {
                    "preencoded": True,
                    "image_key": image_task.key,
                    "image_s": image_s,
                    "image_cache_hit": image_cache_hit,
                }
            else:
                yield None
            del image_latent
            return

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

        image_latent = None
        prefix_video_latent = None
        prefix_audio_latent = None
        session_state: _SessionLatents | None = None
        latent_handoff = bool(continue_session)
        terminal_batch_decode_active = _use_terminal_batch_decode(
            self.terminal_batch_decode,
            latent_handoff=latent_handoff,
            visible_blocks=self._continuation_visible_blocks[target_frames],
        )
        merge_idle_visible_blocks_active = _use_merge_idle_visible_blocks(
            self.merge_idle_visible_blocks,
            latent_handoff=latent_handoff,
            target_frames=target_frames,
            idle_target_frames=self.idle_command_frames,
            fps=self.fps,
            continuation_mode=self.continuation_mode,
            prefix_video_frames=self.prefix_video_frames,
            history_video_frames=self.history_video_frames,
            visible_blocks=self._continuation_visible_blocks[target_frames],
        )
        merge_user_visible_pairs_active = _use_merge_user_visible_pairs(
            self.merge_user_visible_pairs,
            latent_handoff=latent_handoff,
            target_frames=target_frames,
            user_target_frames=self.user_command_frames,
            idle_target_frames=self.idle_command_frames,
            fps=self.fps,
            continuation_mode=self.continuation_mode,
            prefix_video_frames=self.prefix_video_frames,
            history_video_frames=self.history_video_frames,
            visible_blocks=self._continuation_visible_blocks[target_frames],
        )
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
            if not self.external_conditioning:
                prompt_t0 = time.perf_counter()
                conditional = self._encode_prompt(prompt)
                prompt_s = time.perf_counter() - prompt_t0
            image_s = 0.0
            image_cache_hit = True
        elif self.external_conditioning:
            image_task = self._start_reference_image_preencode(image_bytes)
            image_latent, image_s, image_cache_hit = self._finish_reference_image_preencode(
                image_task
            )
        elif self.preflight_overlap:
            image_task = self._start_reference_image_preencode(image_bytes)
            prompt_t0 = time.perf_counter()
            conditional = self._encode_prompt(prompt)
            prompt_s = time.perf_counter() - prompt_t0
            image_latent, image_s, image_cache_hit = self._finish_reference_image_preencode(image_task)
        else:
            image_task = self._start_reference_image_preencode(image_bytes)
            image_latent, image_s, image_cache_hit = self._finish_reference_image_preencode(image_task)
            prompt_t0 = time.perf_counter()
            conditional = self._encode_prompt(prompt)
            prompt_s = time.perf_counter() - prompt_t0
        if self.external_conditioning:
            prompt_t0 = time.perf_counter()
            conditional = self._prepare_external_conditioning(
                video_context,
                audio_context,
                attention_mask,
            )
            prompt_s = time.perf_counter() - prompt_t0
        preflight_s = time.perf_counter() - request_t0
        prompt_profile = (
            {}
            if self.text_encoder is None
            else dict(getattr(self.text_encoder, "last_profile", {}))
        )
        overlap_s = max(0.0, prompt_s + image_s - preflight_s)
        if self.rank == _DRIVER_RANK:
            print(
                "[profile] "
                f"seed={seed} preflight_s={preflight_s:.6f} "
                f"prompt_s={prompt_s:.6f} image_s={image_s:.6f} "
                f"preflight_overlap_s={overlap_s:.6f} "
                f"prompt_cache_hit={int(bool(prompt_profile.get('cache_hit', False)))} "
                f"image_cache_hit={int(image_cache_hit)} "
                f"latent_handoff={int(latent_handoff)} segment={segment_index} "
                f"target_frames={target_frames} "
                f"gemma_tokens={int(prompt_profile.get('gemma_tokens', 0))}/"
                f"{int(prompt_profile.get('full_tokens', 0))}",
                flush=True,
            )
        events: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue(maxsize=2)
        timing_start: dict[str, torch.cuda.Event | None] = {"event": None}
        anchor_kv_cache_key = (
            f"{session_id}\0{prompt}"
            if (
                latent_handoff
                and self.continuation_mode == "anchor_history"
                and self.anchor_kv_cache_size > 0
            )
            else None
        )
        active_video_frames = int(
            self._continuation_shapes[target_frames][0][1]
            if latent_handoff
            else self.video_shape[1]
        )

        def on_block(event: dict[str, Any]) -> None:
            next_kv_local_tokens = _next_visible_kv_local_tokens(
                self.prime_next_kv_layout,
                latent_handoff=latent_handoff,
                is_prefix=bool(event.get("is_prefix", False)),
                video_end=int(event["video_end"]),
                total_video_frames=active_video_frames,
                regular_video_frames=(
                    2 * self.history_video_frames
                    if merge_user_visible_pairs_active
                    else self.history_video_frames
                ),
                video_frame_tokens=self.video_frame_tokens,
                world_size=self.world_size,
            )
            next_kv_layout_primed = False
            if next_kv_local_tokens is not None:
                if self.sp_runtime is None:
                    raise RuntimeError("sequence-parallel runtime vanished during KV priming")
                # Pipeline invokes this callback only after the current block's
                # denoise/context-refresh forward has returned. No attention
                # call follows before the event is published to the VAE thread,
                # so the next layout cannot be overwritten with the old count.
                next_kv_layout_primed = bool(
                    self.sp_runtime.prime_kv_rank_tokens(next_kv_local_tokens)
                )
            ready = torch.cuda.Event(enable_timing=True, blocking=False)
            ready.record(self.generator_stream)
            events.put(
                {
                    **event,
                    "next_kv_layout_primed": next_kv_layout_primed,
                    "next_kv_local_tokens": int(next_kv_local_tokens or 0),
                    "kv_layout_pool_hits": int(
                        getattr(self.sp_runtime, "kv_layout_pool_hits", 0)
                    ),
                    "kv_layout_pool_fallbacks": int(
                        getattr(self.sp_runtime, "kv_layout_pool_fallbacks", 0)
                    ),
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
                        image_latent=None if latent_handoff else image_latent,
                        image_conditioning_strength=float(image_strength),
                        prefix_video_latent=prefix_video_latent,
                        prefix_audio_latent=prefix_audio_latent,
                        anchor_kv_cache_key=anchor_kv_cache_key,
                        merge_terminal_visible_blocks=merge_idle_visible_blocks_active,
                        merge_user_visible_pairs=merge_user_visible_pairs_active,
                        block_callback=on_block,
                    )
                    if self.continuation_mode == "anchor_history":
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
            name=f"tp-generator-rank-{self.rank}",
            daemon=True,
        )
        producer.start()

        latent_blocks: list[torch.Tensor] = []
        audio_latent_blocks: list[torch.Tensor] = []
        emitted_frames = 0
        emitted_audio_samples = 0
        deferred_visible_events: list[dict[str, Any]] = []
        while True:
            event = events.get()
            if event is None:
                break
            if isinstance(event, BaseException):
                raise event

            is_prefix = bool(event.get("is_prefix", False))
            decode_prefix = bool(event.get("decode_prefix", is_prefix))
            merged_idle_visible_blocks = bool(
                event.get("merged_idle_visible_blocks", False)
            )
            merged_user_visible_pairs = bool(
                event.get("merged_user_visible_pairs", False)
            )
            merged_output_plan = _merged_visible_output_plan(event)
            if merged_idle_visible_blocks:
                if terminal_batch_decode_active:
                    raise RuntimeError(
                        "merged idle block cannot enter terminal batch decode"
                    )
            profile_block_idx = (
                merged_output_plan[0][-1]
                if merged_output_plan is not None
                else int(event["block_idx"])
            )
            ready_event = event["ready_event"]
            next_kv_profile = (
                f"next_kv_layout_primed={int(bool(event.get('next_kv_layout_primed', False)))} "
                f"next_kv_local_tokens={int(event.get('next_kv_local_tokens', 0))} "
                f"kv_layout_pool_hits={int(event.get('kv_layout_pool_hits', 0))} "
                f"kv_layout_pool_fallbacks={int(event.get('kv_layout_pool_fallbacks', 0))}"
            )
            if is_prefix and not decode_prefix:
                # A fixed anchor is useful to DiT but decoding it before the
                # latest motion history would reset the VAE chain toward the
                # original pose. Keep all ranks aligned while omitting this
                # event from both video and audio decoder state.
                ready_event.synchronize()
                generation_s = self._generation_elapsed(event)
                if self.rank == _DRIVER_RANK:
                    print(
                        "[profile] "
                        f"seed={seed} segment={segment_index} "
                        f"block={int(event['block_idx'])} prefix=1 decode_prefix=0 "
                        f"generation_s={generation_s:.6f} decode_s=0.000000 "
                        f"audio_decode_s=0.000000 "
                        f"request_elapsed_s={time.perf_counter() - request_t0:.6f} "
                        f"anchor_kv_cache_hit={int(bool(event.get('anchor_kv_cache_hit', False)))} "
                        f"anchor_kv_cache_bytes={int(event.get('anchor_kv_cache_bytes', 0))} "
                        f"{next_kv_profile}",
                        flush=True,
                    )
                continue

            if is_prefix and decode_prefix and self.skip_history_prefix_decode:
                # Decoder calls are pure functions of the complete cumulative
                # latent prefix. Preserve that prefix and the exact emitted
                # lengths, then let the first visible block perform the first
                # VAE call. This removes a decode whose pixels/audio are never
                # emitted, plus its queue epoch barrier.
                ready_event.synchronize()
                latent_blocks.append(event["video_latent"].detach())
                emitted_frames = _decoded_video_frames_from_latents(
                    sum(int(block.shape[1]) for block in latent_blocks)
                )
                if self.rank == _DRIVER_RANK and event.get("audio_latent") is not None:
                    audio_latent_blocks.append(event["audio_latent"].detach())
                    emitted_audio_samples = _decoded_audio_samples_from_latents(
                        sum(int(block.shape[1]) for block in audio_latent_blocks),
                        output_sample_rate=self.audio_sample_rate,
                    )
                generation_s = self._generation_elapsed(event)
                if self.rank == _DRIVER_RANK:
                    print(
                        "[profile] "
                        f"seed={seed} segment={segment_index} "
                        f"block={int(event['block_idx'])} prefix=1 decode_prefix=1 "
                        "history_prefix_decode_skipped=1 "
                        f"generation_s={generation_s:.6f} decode_s=0.000000 "
                        "audio_decode_s=0.000000 "
                        f"request_elapsed_s={time.perf_counter() - request_t0:.6f} "
                        f"anchor_kv_cache_hit={int(bool(event.get('anchor_kv_cache_hit', False)))} "
                        f"anchor_kv_cache_bytes={int(event.get('anchor_kv_cache_bytes', 0))} "
                        f"{next_kv_profile}",
                        flush=True,
                    )
                continue

            if terminal_batch_decode_active and not is_prefix and not deferred_visible_events:
                # Keep the first visible latent in the cumulative decoder input,
                # but make no VAE call yet.  The terminal decode produces both
                # original 24-frame blocks, which are split and yielded in order.
                ready_event.synchronize()
                latent_blocks.append(event["video_latent"].detach())
                if self.rank == _DRIVER_RANK and event.get("audio_latent") is not None:
                    audio_latent_blocks.append(event["audio_latent"].detach())
                deferred_visible_events.append(event)
                generation_s = self._generation_elapsed(event)
                if self.rank == _DRIVER_RANK:
                    print(
                        "[profile] "
                        f"seed={seed} segment={segment_index} "
                        f"block={int(event['block_idx'])} prefix=0 decode_prefix=0 "
                        "terminal_batch_decode_deferred=1 "
                        f"generation_s={generation_s:.6f} decode_s=0.000000 "
                        "audio_decode_s=0.000000 "
                        f"request_elapsed_s={time.perf_counter() - request_t0:.6f} "
                        f"anchor_kv_cache_hit={int(bool(event.get('anchor_kv_cache_hit', False)))} "
                        f"anchor_kv_cache_bytes={int(event.get('anchor_kv_cache_bytes', 0))} "
                        f"{next_kv_profile}",
                        flush=True,
                    )
                continue

            decode_t0 = time.perf_counter()
            audio_prefix = None
            decoded_audio = None
            new_audio = None
            audio_decode_start = None
            audio_decode_end = None

            event_audio_latent = event.get("audio_latent")
            use_concurrent_audio = _use_concurrent_audio_decode(
                self.concurrent_av_decode,
                rank=self.rank,
                has_audio=event_audio_latent is not None,
            )
            if use_concurrent_audio:
                if self.audio_decoder is None or self.audio_decode_stream is None:
                    raise RuntimeError("concurrent driver audio decoder was not initialized")
                audio_latent_blocks.append(event_audio_latent.detach())
                with torch.cuda.stream(self.audio_decode_stream):
                    self.audio_decode_stream.wait_event(ready_event)
                    audio_prefix = torch.cat(audio_latent_blocks, dim=1)
                    audio_decode_start = torch.cuda.Event(enable_timing=True)
                    audio_decode_end = torch.cuda.Event(enable_timing=True)
                    audio_decode_start.record(self.audio_decode_stream)
                    decoded_audio = self.audio_decoder.decode_to_waveform(audio_prefix)
                    audio_decode_end.record(self.audio_decode_stream)

            with torch.cuda.stream(self.decode_stream):
                self.decode_stream.wait_event(ready_event)
                latent_blocks.append(event["video_latent"].detach())
                prefix = torch.cat(latent_blocks, dim=1)
                latent_bcfhw = prefix.permute(0, 2, 1, 3, 4).contiguous()
                chunks = list(
                    self.video_decoder.decode_video(
                        latent_bcfhw,
                        tiling_config=None,
                        device_fn=lambda _batch: self.device,
                    )
                )
                all_frames = torch.cat(chunks, dim=0) if self.rank == _DRIVER_RANK else None
                if (
                    self.rank == _DRIVER_RANK
                    and event_audio_latent is not None
                    and not use_concurrent_audio
                ):
                    if self.audio_decoder is None:
                        raise RuntimeError("driver audio decoder was not initialized")
                    audio_latent_blocks.append(event_audio_latent.detach())
                    audio_prefix = torch.cat(audio_latent_blocks, dim=1)
                    audio_decode_start = torch.cuda.Event(enable_timing=True)
                    audio_decode_end = torch.cuda.Event(enable_timing=True)
                    audio_decode_start.record(self.decode_stream)
                    decoded_audio = self.audio_decoder.decode_to_waveform(audio_prefix)
                    audio_decode_end.record(self.decode_stream)

            self.decode_stream.synchronize()
            if self.audio_decode_stream is not None and decoded_audio is not None:
                self.audio_decode_stream.synchronize()
            # DistributedVideoDecoder's shared IPC queue carries rank/tile
            # payloads but no block id. Keep ranks at the same decode epoch so
            # a fast worker can never enqueue Block k+1 before the driver has
            # finished collecting Block k. This must be a CPU process barrier:
            # concurrently submitting collectives to separate NCCL groups from
            # two threads has no globally guaranteed launch order and can hang.
            self.vae_epoch_barrier.wait()
            if self.rank != _DRIVER_RANK:
                if terminal_batch_decode_active and deferred_visible_events:
                    deferred_visible_events.clear()
                continue
            if all_frames is None:
                raise RuntimeError("driver rank did not receive distributed VAE frames")
            new_frames = all_frames[emitted_frames:]
            emitted_frames = int(all_frames.shape[0])
            frames_cpu = new_frames.mul(255).round().to(torch.uint8).cpu().contiguous()
            audio_samples = None
            if decoded_audio is not None:
                waveform = decoded_audio.detach()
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
                total_audio_samples = int(waveform.shape[-1])
                if total_audio_samples > emitted_audio_samples:
                    new_audio = waveform[:, emitted_audio_samples:]
                    audio_samples = (
                        new_audio.transpose(0, 1)
                        .float()
                        .clamp_(-1.0, 1.0)
                        .cpu()
                        .contiguous()
                    )
                    emitted_audio_samples = total_audio_samples
                else:
                    new_audio = None
            audio_decode_s = (
                float(audio_decode_start.elapsed_time(audio_decode_end)) / 1000.0
                if audio_decode_start is not None and audio_decode_end is not None
                else 0.0
            )
            decode_s = time.perf_counter() - decode_t0
            generation_s = self._generation_elapsed(event)
            if self.rank == _DRIVER_RANK:
                print(
                    "[profile] "
                    f"seed={seed} segment={segment_index} block={profile_block_idx} "
                    f"prefix={int(is_prefix)} decode_prefix={int(decode_prefix)} "
                    f"generation_s={generation_s:.6f} decode_s={decode_s:.6f} "
                    f"audio_decode_s={audio_decode_s:.6f} "
                    f"terminal_batch_decode={int(bool(terminal_batch_decode_active and deferred_visible_events))} "
                    f"merge_idle_visible_blocks={int(merged_idle_visible_blocks)} "
                    f"merge_user_visible_pairs={int(merged_user_visible_pairs)} "
                    f"request_elapsed_s={time.perf_counter() - request_t0:.6f} "
                    f"anchor_kv_cache_hit={int(bool(event.get('anchor_kv_cache_hit', False)))} "
                    f"anchor_kv_cache_bytes={int(event.get('anchor_kv_cache_bytes', 0))} "
                    f"{next_kv_profile}",
                    flush=True,
                )
            # The continuation prefix is decoded so Video/Audio VAE temporal
            # state matches the previous tail, but replaying it would duplicate
            # roughly one second at every segment boundary.
            if not is_prefix:
                split_visible_outputs = bool(
                    deferred_visible_events
                    or (
                        merged_output_plan is not None
                        and len(merged_output_plan[0]) > 1
                    )
                )
                if merged_output_plan is not None:
                    (
                        logical_block_indices,
                        logical_pixel_frames,
                        logical_audio_frames,
                    ) = merged_output_plan
                    expected_video_latents = 3 * len(logical_block_indices)
                    expected_audio_latents = 25 * len(logical_block_indices)
                    if (
                        int(event["video_latent"].shape[1]) != expected_video_latents
                        or event.get("audio_latent") is None
                        or int(event["audio_latent"].shape[1])
                        != expected_audio_latents
                    ):
                        raise RuntimeError(
                            "merged physical block does not match its logical "
                            "3/25 block count"
                        )
                    visible_events = [
                        {**event, "block_idx": logical_block_idx}
                        for logical_block_idx in logical_block_indices
                    ]
                    frame_counts = list(logical_pixel_frames)
                    visible_audio_latents = list(logical_audio_frames)
                else:
                    visible_events = [*deferred_visible_events, event]
                if split_visible_outputs:
                    if merged_output_plan is None:
                        frame_counts = [int(item["pixel_frames"]) for item in visible_events]
                        visible_audio_latents = [
                            int(item["audio_latent"].shape[1])
                            if item.get("audio_latent") is not None else 0
                            for item in visible_events
                        ]
                    if any(visible_audio_latents):
                        total_audio_latents = sum(
                            int(block.shape[1]) for block in audio_latent_blocks
                        )
                        base_audio_latents = total_audio_latents - sum(visible_audio_latents)
                        previous_total = _decoded_audio_samples_from_latents(
                            base_audio_latents,
                            output_sample_rate=self.audio_sample_rate,
                        )
                        audio_sample_counts = []
                        running_latents = base_audio_latents
                        for latent_count in visible_audio_latents:
                            running_latents += latent_count
                            current_total = _decoded_audio_samples_from_latents(
                                running_latents,
                                output_sample_rate=self.audio_sample_rate,
                            )
                            audio_sample_counts.append(current_total - previous_total)
                            previous_total = current_total
                    else:
                        audio_sample_counts = [0] * len(visible_events)
                    batch_outputs = _split_terminal_outputs(
                        frames_cpu,
                        audio_samples,
                        frame_counts=frame_counts,
                        audio_sample_counts=audio_sample_counts,
                    )
                else:
                    batch_outputs = [(frames_cpu, audio_samples)]

                for output_idx, (output_frames, output_audio) in enumerate(batch_outputs):
                    output_event = visible_events[output_idx]
                    is_terminal_output = output_idx == len(batch_outputs) - 1
                    if merged_output_plan is not None:
                        output_generation_s = generation_s if is_terminal_output else 0.0
                    else:
                        output_generation_s = self._generation_elapsed(output_event)
                    yield {
                        "block_idx": int(output_event["block_idx"]),
                        "segment_index": segment_index,
                        "frames": output_frames,
                        "audio_samples": output_audio,
                        "audio_sample_rate": self.audio_sample_rate,
                        "generation_s": output_generation_s,
                        "decode_s": decode_s if is_terminal_output else 0.0,
                        "audio_decode_s": audio_decode_s if is_terminal_output else 0.0,
                        "profile_prompt_s": prompt_s,
                        "profile_image_s": image_s,
                        "profile_preflight_s": preflight_s,
                        "latent_handoff": latent_handoff,
                    }
                deferred_visible_events.clear()
            del prefix, latent_bcfhw, all_frames, new_frames, frames_cpu
            if audio_prefix is not None:
                del audio_prefix
            if decoded_audio is not None:
                del decoded_audio
            if audio_samples is not None:
                del audio_samples
            if new_audio is not None:
                del new_audio

        producer.join()
        del conditional, image_latent, latent_blocks, audio_latent_blocks
        if prefix_video_latent is not None:
            del prefix_video_latent
        if prefix_audio_latent is not None:
            del prefix_audio_latent

        dist.barrier(group=self.groups.transformer_group)
        if self.rank != _DRIVER_RANK:
            yield None


class DistributedStreamingBackend:
    """Controller-side adapter from MGPU result stream to browser FrameBatch."""

    def __init__(
        self,
        controller,
        *,
        fps: float = 24.0,
        seed: int = 12345,
        total_blocks: int = 5,
        continuation_blocks: int | None = None,
        idle_continuation_blocks: int | None = None,
        user_command_frames: int = 81,
        idle_command_frames: int = 33,
        prompt_cache_size: int = 8,
        image_cache_size: int = 8,
        gemma_compact_multiple: int = 64,
        preflight_overlap: bool = True,
        idle_prompts: tuple[str, ...] = (),
        continuation_mode: str = "rolling_tail",
        dialogue_enabled: bool = True,
        dialogue_model_name: str = "Qwen3.5-4B",
        dialogue_max_chars: int = 10,
    ) -> None:
        self.controller = controller
        self.fps = float(fps)
        self.total_blocks = int(total_blocks)
        self.user_command_frames = int(user_command_frames)
        self.idle_command_frames = int(idle_command_frames)
        self.prompt_cache_size = int(prompt_cache_size)
        self.image_cache_size = int(image_cache_size)
        self.gemma_compact_multiple = int(gemma_compact_multiple)
        self.preflight_overlap = bool(preflight_overlap)
        self.idle_prompts = tuple(idle_prompts)
        self.continuation_mode = str(continuation_mode)
        self.worker_layout = "colocated"
        self.dialogue_enabled = bool(dialogue_enabled)
        self.dialogue_model_name = str(dialogue_model_name)
        self.dialogue_model_device = "gemma-colocated-driver"
        self.dialogue_max_chars = int(dialogue_max_chars)
        self.dialogue_thinking = False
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
        self._seed = int(seed)
        self._lock = threading.Lock()
        self._controller_lock = threading.Lock()

    def _next_seed(self) -> int:
        with self._lock:
            seed = self._seed
            self._seed += 1
            return seed

    def preencode_reference(self, image_bytes: bytes) -> dict[str, object]:
        if not image_bytes:
            raise ValueError("reference image is required")
        with self._controller_lock:
            stream = self.controller.stream(
                operation="generate_segment",
                prompt="",
                seed=0,
                image_bytes=image_bytes,
                image_strength=1.0,
                preencode_only=True,
            )
            result: dict[str, object] | None = None
            try:
                for item in stream:
                    if item is not None:
                        result = dict(item)
            finally:
                stream.drain()
        if result is None or not result.get("preencoded"):
            raise RuntimeError("distributed reference pre-encoding returned no result")
        return result

    def generate_dialogue(
        self,
        message: str,
        *,
        session_id: str,
    ) -> dict[str, Any]:
        if not self.dialogue_enabled:
            raise ValueError("dialogue model is disabled")
        with self._controller_lock:
            stream = self.controller.stream(
                operation="dialogue",
                prompt=message,
                session_id=session_id,
            )
            result: dict[str, Any] | None = None
            try:
                for item in stream:
                    if item is not None:
                        result = dict(item)
            finally:
                stream.drain()
        if result is None:
            raise RuntimeError("colocated Qwen fleet returned no dialogue reply")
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
        dispatch_t0 = time.perf_counter()
        if not continue_session and not image_bytes:
            raise ValueError("the first pseudo-infinite segment requires a reference image")
        emitted = 0
        with self._controller_lock:
            stream = self.controller.stream(
                operation="generate_segment",
                prompt=prompt,
                seed=self._next_seed(),
                image_bytes=image_bytes,
                image_strength=float(image_strength),
                session_id=session_id,
                continue_session=bool(continue_session),
                reset_session=not bool(continue_session),
                segment_index=int(segment_index),
                target_frames=int(target_frames or self.user_command_frames),
            )
            try:
                for item in stream:
                    if item is None:
                        continue
                    print(
                        "[profile] "
                        f"controller_segment={int(segment_index)} "
                        f"controller_block={int(item['block_idx'])} "
                        f"dispatch_elapsed_s={time.perf_counter() - dispatch_t0:.6f} "
                        f"preflight_s={float(item.get('profile_preflight_s', 0.0)):.6f}",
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
            raise RuntimeError("distributed pseudo-infinite segment produced no new blocks")

    def generate(
        self,
        prompt: str,
        request_id: str,
        image_bytes: bytes,
        image_strength: float = 1.0,
    ) -> Iterator[FrameBatch]:
        """Compatibility wrapper: generate only the first short segment."""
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
