"""
Pseudo-infinite causal AV inference pipeline.

Mirrors Self-Forcing's `pipeline/causal_inference.py`:
  1. Allocate per-layer KV caches (video_self, audio_self, A2V, V2A,
     video_text, audio_text) once.
  2. For each generated block, run the denoising_step_list against pure noise.
  3. After each block, re-noise the denoised output with `context_noise`
     and run a no_grad refresh forward to overwrite cache entries with
     the representation the next block expects to read.

For continuation segments, one or more complete leading causal blocks may be
copied in as clean latent context.  Every prefix block refreshes the DiT KV
cache without denoising.  The realtime decoder can use only the final prefix
block as its hidden temporal primer, allowing a fixed identity/background
anchor to influence DiT while keeping it out of the visible VAE time chain.
"""

import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .block_layout import (
    compute_streaming_aligned_audio_frames,
    compute_streaming_av_blocks,
    merge_idle_visible_av_blocks,
    merge_user_visible_av_pairs,
)


class PseudoInfiniteAVInferencePipeline:
    """Short-horizon KV-cache inference with latent overlap handoff.

    The generator argument must be a `CausalLTX2DiffusionWrapper` (it exposes
    `init_av_kv_caches` and `forward_with_cache`).
    """

    def __init__(
        self,
        generator: nn.Module,
        add_noise_fn,
        denoising_sigmas: torch.Tensor,
        num_frame_per_block: int = 3,
        num_frame_per_block_first: int = 4,
        video_fps: float = 24.0,
        context_noise: int = 0,
        num_train_timestep: int = 1000,
        clear_cuda_cache_per_round: bool = True,
        skip_terminal_context_refresh: bool = False,
        anchor_kv_cache_size: int = 0,
        # Kept for backward-compatible config keys (no-op now).
        use_kv_cache: bool = True,
        tether_config=None,
    ):
        if denoising_sigmas.ndim != 1 or denoising_sigmas.numel() < 2:
            raise ValueError(
                "denoising_sigmas must be a 1D tensor with at least 2 entries"
            )
        self.generator = generator
        self.add_noise_fn = add_noise_fn
        self.denoising_sigmas = denoising_sigmas
        # Materialize scalar control flow once during pipeline setup. Calling
        # .item() on a CUDA sigma inside the denoising loop serializes every
        # DiT forward with the host.
        sigma_values = denoising_sigmas.detach().float().cpu().tolist()
        self._next_sigma_is_positive = tuple(value > 0.0 for value in sigma_values[1:])
        self.num_frame_per_block = max(1, int(num_frame_per_block))
        self.num_frame_per_block_first = max(1, int(num_frame_per_block_first))
        self.video_fps = float(video_fps)
        if self.video_fps <= 0.0:
            raise ValueError(f"video_fps must be positive, got {video_fps}")
        self.context_noise = int(context_noise)
        self.num_train_timestep = int(num_train_timestep)
        self.clear_cuda_cache_per_round = bool(clear_cuda_cache_per_round)
        self.skip_terminal_context_refresh = bool(skip_terminal_context_refresh)
        self.anchor_kv_cache_size = int(anchor_kv_cache_size)
        if self.anchor_kv_cache_size < 0:
            raise ValueError("anchor_kv_cache_size cannot be negative")
        if self.anchor_kv_cache_size and self.context_noise:
            raise ValueError(
                "anchor KV reuse requires context_noise=0 for deterministic equivalence"
            )
        self._anchor_kv_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self.tether_config = tether_config
        del use_kv_cache  # legacy; pipeline always uses KV cache

    # ---------------- helpers ----------------

    @staticmethod
    def _module_device_dtype(module: nn.Module) -> Tuple[torch.device, torch.dtype]:
        param = next(module.parameters())
        return param.device, param.dtype

    _TEMPORAL_CACHE_NAMES = ("video_self", "audio_self", "a2v", "v2a")

    def invalidate_anchor_kv_cache(self, session_id: Optional[str] = None) -> None:
        """Drop all fixed-anchor snapshots, or only entries for one session."""
        if session_id is None:
            self._anchor_kv_cache.clear()
            return
        prefix = f"{session_id}\0"
        for key in tuple(self._anchor_kv_cache):
            if key.startswith(prefix):
                del self._anchor_kv_cache[key]

    def _anchor_kv_get(self, key: str) -> Optional[Dict[str, Any]]:
        snapshot = self._anchor_kv_cache.get(key)
        if snapshot is not None:
            self._anchor_kv_cache.move_to_end(key)
        return snapshot

    @classmethod
    def _snapshot_temporal_kv(
        cls, kv_caches: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        layers: List[Dict[str, Any]] = []
        total_bytes = 0
        for layer in kv_caches:
            saved_layer: Dict[str, Any] = {}
            for name in cls._TEMPORAL_CACHE_NAMES:
                source = layer[name]
                if source.get("tether_enabled"):
                    raise ValueError("anchor KV reuse does not support TetherCache")
                end = int(source.get("end", 0))
                saved_k = source["k"][:, :end].clone()
                saved_v = source["v"][:, :end].clone()
                total_bytes += (
                    saved_k.numel() * saved_k.element_size()
                    + saved_v.numel() * saved_v.element_size()
                )
                saved_layer[name] = {"k": saved_k, "v": saved_v, "end": end}
            layers.append(saved_layer)
        return {"layers": layers, "bytes": total_bytes}

    @classmethod
    def _restore_temporal_kv(
        cls,
        kv_caches: List[Dict[str, Any]],
        snapshot: Dict[str, Any],
    ) -> None:
        saved_layers = snapshot["layers"]
        if len(saved_layers) != len(kv_caches):
            raise RuntimeError("anchor KV layer count changed within one service")
        for layer, saved_layer in zip(kv_caches, saved_layers):
            for name in cls._TEMPORAL_CACHE_NAMES:
                target = layer[name]
                saved = saved_layer[name]
                end = int(saved["end"])
                if target["k"].shape[1] < end or target["v"].shape[1] < end:
                    raise RuntimeError("anchor KV snapshot exceeds request cache geometry")
                target["k"][:, :end].copy_(saved["k"])
                target["v"][:, :end].copy_(saved["v"])
                target["end"] = end

    def _anchor_kv_put(
        self,
        key: str,
        kv_caches: List[Dict[str, Any]],
    ) -> int:
        if self.anchor_kv_cache_size <= 0 or not kv_caches:
            return 0
        snapshot = self._snapshot_temporal_kv(kv_caches)
        self._anchor_kv_cache[key] = snapshot
        self._anchor_kv_cache.move_to_end(key)
        while len(self._anchor_kv_cache) > self.anchor_kv_cache_size:
            self._anchor_kv_cache.popitem(last=False)
        return int(snapshot["bytes"])

    def _full_sigma(
        self,
        sigma: torch.Tensor,
        batch_size: int,
        frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return sigma.to(device=device, dtype=dtype).expand(batch_size, frames)

    def _renoise_block(self, clean_block: torch.Tensor, next_sigma: torch.Tensor) -> torch.Tensor:
        if clean_block is None:
            return None
        sigma = self._full_sigma(
            next_sigma,
            batch_size=clean_block.shape[0],
            frames=clean_block.shape[1],
            device=clean_block.device,
            dtype=clean_block.dtype,
        )
        return self.add_noise_fn(clean_block, torch.randn_like(clean_block), sigma)

    @staticmethod
    def _lock_first_frame(
        video_block: torch.Tensor,
        image_latent: Optional[torch.Tensor],
        strength: float,
        enabled: bool,
    ) -> torch.Tensor:
        """LTX-2 ``post_process_latent`` on frame 0.

        Matches ``VideoConditionByLatentIndex`` with
        ``denoise_mask = 1 - strength``:

            x = denoised * denoise_mask + clean * (1 - denoise_mask)

        With ``strength=1.0``, frame 0 stays the clean reference image latent
        and is never noised.
        """
        if not enabled or image_latent is None:
            return video_block
        img = image_latent.to(device=video_block.device, dtype=video_block.dtype)
        n_img = min(img.shape[1], video_block.shape[1])
        if n_img <= 0:
            return video_block
        denoise_mask = 1.0 - float(strength)
        out = video_block.clone()
        out[:, :n_img] = (
            denoise_mask * out[:, :n_img] + (1.0 - denoise_mask) * img[:, :n_img]
        )
        return out

    def _apply_first_frame_sigma(
        self,
        v_sigma: torch.Tensor,
        image_latent: Optional[torch.Tensor],
        strength: float,
        enabled: bool,
    ) -> torch.Tensor:
        """LTX-2 ``timesteps_from_mask``: ``sigma * denoise_mask`` on frame 0."""
        if not enabled or image_latent is None:
            return v_sigma
        n_img = min(image_latent.shape[1], v_sigma.shape[1])
        if n_img <= 0:
            return v_sigma
        denoise_mask = 1.0 - float(strength)
        out = v_sigma.clone()
        out[:, :n_img] = denoise_mask * out[:, :n_img]
        return out

    # ---------------- generate ----------------

    @staticmethod
    def latent_range_to_pixel_frames(video_start: int, video_end: int) -> int:
        """Map a video latent range to pixel-frame count (VAE temporal x8).

        Full clip: ``1 + (F - 1) * 8``. For range ``[s, e)``:
        ``pixel_end - pixel_start`` with the same mapping.
        """
        if video_end <= video_start:
            return 0
        pixel_end = 1 + (video_end - 1) * 8
        pixel_start = 0 if video_start == 0 else 1 + (video_start - 1) * 8
        return int(pixel_end - pixel_start)

    @torch.no_grad()
    def generate(
        self,
        video_shape: Tuple[int, ...],
        audio_shape: Optional[Tuple[int, ...]],
        conditional_dict: Dict[str, Any],
        seed: Optional[int] = None,
        image_latent: Optional[torch.Tensor] = None,
        image_conditioning_strength: float = 1.0,
        prefix_video_latent: Optional[torch.Tensor] = None,
        prefix_audio_latent: Optional[torch.Tensor] = None,
        anchor_kv_cache_key: Optional[str] = None,
        merge_terminal_visible_blocks: bool = False,
        merge_user_visible_pairs: bool = False,
        block_timings: Optional[List[Dict[str, Any]]] = None,
        block_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Causal AV generate with optional LTX-2 TI2AV first-frame lock.

        Image path mirrors LTX-2 ``ti2vid_*`` / ``combined_image_conditionings``:

        1. ``VideoConditionByLatentIndex`` — store clean image at latent idx 0,
           ``denoise_mask = 1 - strength``
        2. ``GaussianNoiser`` — ``lerp(clean, noise, denoise_mask)``
           (``strength=1`` => frame 0 stays clean, no noise)
        3. Each step — ``timesteps = denoise_mask * sigma``, then
           ``post_process_latent`` to re-lock clean frame 0

        ``prefix_video_latent`` and ``prefix_audio_latent`` are used only for a
        continuation segment.  They must cover one or more complete leading
        causal blocks and leave at least one block to generate.  Prefix blocks
        are copied into the output and refresh the new segment's KV cache, but
        skip all denoising steps.  All are marked ``is_prefix``; only the final
        prefix block is marked ``decode_prefix`` so the realtime layer can use
        the latest motion block as hidden VAE context without decoding a fixed
        anchor block.

        If ``block_timings`` is a list, append one dict per finished block with
        wall-clock streaming latency (denoise + context-noise cache refresh).
        ``block_callback`` is invoked after the cache refresh with the final
        latent block, allowing a decoder on another device to overlap with the
        next causal block.  The default remains fully backward compatible.
        """
        if len(video_shape) != 5:
            raise ValueError(f"Expected video_shape=[B,F,C,H,W], got {video_shape}")
        if prefix_audio_latent is not None and prefix_video_latent is None:
            raise ValueError("prefix_audio_latent requires prefix_video_latent")
        if prefix_video_latent is not None and image_latent is not None:
            raise ValueError("continuation prefix and initial image conditioning are exclusive")
        if anchor_kv_cache_key is not None and prefix_video_latent is None:
            raise ValueError("anchor_kv_cache_key requires a continuation prefix")
        if merge_terminal_visible_blocks and not self.skip_terminal_context_refresh:
            raise ValueError(
                "merged idle visible blocks require terminal context refresh to be skipped"
            )
        if merge_user_visible_pairs and not self.skip_terminal_context_refresh:
            raise ValueError(
                "merged user visible pairs require terminal context refresh to be skipped"
            )
        if merge_terminal_visible_blocks and merge_user_visible_pairs:
            raise ValueError("idle and user visible-block merge modes are request-exclusive")

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        # Under FSDP, parameter tensors may be sharded/empty on non-rank-0.
        # Use cuda current device and a safe dtype probe.
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")
        dtype = torch.bfloat16
        try:
            for p in self.generator.parameters():
                if p.numel() > 0:
                    dtype = p.dtype
                    break
        except Exception:
            pass

        batch_size = video_shape[0]
        total_video_frames = video_shape[1]
        blocks = compute_streaming_av_blocks(
            total_video_latent_frames=total_video_frames,
            num_frame_per_block=self.num_frame_per_block,
            num_frame_per_block_first=self.num_frame_per_block_first,
            video_fps=self.video_fps,
        )

        video = torch.zeros(video_shape, device=device, dtype=dtype)
        audio = None
        total_audio_frames = 0
        audio_channels = None
        if audio_shape is not None:
            if len(audio_shape) != 3:
                raise ValueError(f"Expected audio_shape=[B,F,C], got {audio_shape}")
            expected_audio_frames = compute_streaming_aligned_audio_frames(
                total_video_latent_frames=total_video_frames,
                num_frame_per_block=self.num_frame_per_block,
                num_frame_per_block_first=self.num_frame_per_block_first,
                video_fps=self.video_fps,
            )
            if audio_shape[1] != expected_audio_frames:
                raise ValueError(
                    "audio_shape does not match causal block alignment: "
                    f"got F_a={audio_shape[1]}, expected {expected_audio_frames}"
                )
            audio = torch.zeros(audio_shape, device=device, dtype=dtype)
            total_audio_frames = audio_shape[1]
            audio_channels = audio_shape[2]

        # Allocate KV caches once. Cache buffers are independent of FSDP-sharded
        # parameters, so we can access the unwrapped wrapper directly.
        gen = self.generator
        while hasattr(gen, "module"):
            gen = gen.module
        text_seq_len = conditional_dict["video_context"].shape[1]
        kv_caches = gen.init_av_kv_caches(
            batch_size=batch_size,
            max_video_frames=total_video_frames,
            max_audio_frames=total_audio_frames,
            text_seq_len=text_seq_len,
            device=device,
            dtype=dtype,
            tether_config=self.tether_config,
        )
        tether_runtime = None
        if self.tether_config is not None and kv_caches:
            tether_runtime = kv_caches[0].get("tether_runtime")
            if getattr(self.tether_config, "verbose", False):
                k_v, s_v, m_v, r_v = self.tether_config.video_geometry()
                k_a, s_a, m_a, r_a = self.tether_config.audio_geometry()
                print(
                    f"[TetherCache] video K={k_v}=S{s_v}+M{m_v}+R{r_v}; "
                    f"audio K={k_a}=S{s_a}+M{m_a}+R{r_a}; "
                    f"alpha={self.tether_config.alpha} tau={self.tether_config.tau}",
                    flush=True,
                )

        # image_latent: [B, 1, C, H, W] clean first-frame latent (F-major layout)
        img_lat = None
        if image_latent is not None:
            img_lat = image_latent.to(device=device, dtype=dtype)

        prefix_video = None
        prefix_audio = None
        prefix_block_count = 0
        if prefix_video_latent is not None:
            prefix_video_frames = int(prefix_video_latent.shape[1])
            matching_prefixes = [
                block_idx + 1
                for block_idx, block in enumerate(blocks)
                if block.video_end == prefix_video_frames
            ]
            if (
                prefix_video_latent.shape[0] != batch_size
                or tuple(prefix_video_latent.shape[2:]) != tuple(video_shape[2:])
                or not matching_prefixes
                or matching_prefixes[0] >= len(blocks)
            ):
                valid_ends = [block.video_end for block in blocks[:-1]]
                raise ValueError(
                    "prefix video must cover complete leading causal blocks "
                    "and leave at least one block to generate: "
                    f"got {tuple(prefix_video_latent.shape)}, expected batch={batch_size}, "
                    f"frame ends in {valid_ends}, latent shape={tuple(video_shape[2:])}"
                )
            prefix_block_count = matching_prefixes[0]
            prefix_video = prefix_video_latent.to(device=device, dtype=dtype)
            if audio is not None:
                expected_audio_frames = blocks[prefix_block_count - 1].audio_end
                if prefix_audio_latent is None:
                    raise ValueError("AV continuation requires an audio latent prefix")
                if (
                    tuple(prefix_audio_latent.shape[:2])
                    != (batch_size, expected_audio_frames)
                    or tuple(prefix_audio_latent.shape[2:]) != tuple(audio_shape[2:])
                ):
                    raise ValueError(
                        "prefix audio must cover the same complete leading causal blocks: "
                        f"got {tuple(prefix_audio_latent.shape)}, expected batch={batch_size}, "
                        f"frames={expected_audio_frames}, latent shape={tuple(audio_shape[2:])}"
                    )
                prefix_audio = prefix_audio_latent.to(device=device, dtype=dtype)
            elif prefix_audio_latent is not None:
                raise ValueError("prefix_audio_latent requires an audio_shape")

        if merge_terminal_visible_blocks or merge_user_visible_pairs:
            if audio is None:
                raise ValueError("visible-block merge requires AV generation")
            # This path differs from the regular validated 3/25 block layout.
            # A single 6/50 block allows two seconds of intra-block attention
            # and is intentionally isolated behind the per-request opt-in.
            if merge_terminal_visible_blocks:
                blocks = merge_idle_visible_av_blocks(
                    blocks,
                    prefix_block_count=prefix_block_count,
                )
            else:
                blocks = merge_user_visible_av_pairs(
                    blocks,
                    prefix_block_count=prefix_block_count,
                )

        stream_t0 = time.perf_counter()
        anchor_cache_eligible = bool(
            self.anchor_kv_cache_size
            and anchor_kv_cache_key
            and prefix_block_count >= 2
            and kv_caches
        )
        anchor_snapshot = (
            self._anchor_kv_get(str(anchor_kv_cache_key))
            if anchor_cache_eligible else None
        )
        for block_idx, block in enumerate(blocks):
            v_len = block.video_end - block.video_start
            a_len = block.audio_end - block.audio_start
            lock_image = block_idx == 0 and img_lat is not None
            use_prefix = block_idx < prefix_block_count
            decode_prefix = use_prefix and block_idx == prefix_block_count - 1
            anchor_kv_cache_hit = bool(block_idx == 0 and anchor_snapshot is not None)
            anchor_kv_cache_bytes = 0

            if block_timings is not None and device.type == "cuda":
                torch.cuda.synchronize()
            block_t0 = time.perf_counter()

            if use_prefix:
                # Prefix blocks are already clean. Re-denoising them would
                # waste DiT forwards and mutate the fixed anchor/history. The
                # common cache-refresh pass below is the only model forward
                # needed to prime each position in the fresh segment cache.
                denoised_v = prefix_video[:, block.video_start:block.video_end]
                denoised_a = (
                    prefix_audio[:, block.audio_start:block.audio_end]
                    if audio is not None
                    else None
                )
            else:
                current_video = torch.randn(
                    (batch_size, v_len, *video_shape[2:]),
                    device=device, dtype=dtype,
                )
                # GaussianNoiser + VideoConditionByLatentIndex:
                # lerp(clean_image, noise, denoise_mask=1-strength)
                current_video = self._lock_first_frame(
                    current_video, img_lat, image_conditioning_strength, lock_image
                )

                current_audio = None
                if audio is not None:
                    current_audio = torch.randn(
                        (batch_size, a_len, audio_channels),
                        device=device, dtype=dtype,
                    )

                # --- Block denoising loop ---
                if tether_runtime is not None:
                    tether_runtime.is_context_pass = False
                for sigma_idx, sigma in enumerate(self.denoising_sigmas[:-1]):
                    v_sigma = self._full_sigma(sigma, batch_size, v_len, device, dtype)
                    # timesteps_from_mask(denoise_mask, sigma)
                    v_sigma = self._apply_first_frame_sigma(
                        v_sigma, img_lat, image_conditioning_strength, lock_image
                    )
                    a_sigma = (
                        self._full_sigma(sigma, batch_size, a_len, device, dtype)
                        if current_audio is not None else None
                    )
                    pred_v, pred_a = self.generator(
                        noisy_image_or_video=current_video,
                        conditional_dict=conditional_dict,
                        timestep=v_sigma,
                        noisy_audio=current_audio,
                        audio_timestep=a_sigma,
                        kv_caches=kv_caches,
                        current_video_start_frame=block.video_start,
                        current_audio_start_frame=block.audio_start,
                        # Block 0's locked reference frame forces the video
                        # prompt sigma to zero; later blocks use stable slots.
                        video_text_cache_slot=sigma_idx if not lock_image else None,
                        audio_text_cache_slot=sigma_idx,
                    )
                    # post_process_latent after model prediction
                    pred_v = self._lock_first_frame(
                        pred_v, img_lat, image_conditioning_strength, lock_image
                    )

                    next_sigma = self.denoising_sigmas[sigma_idx + 1]
                    if self._next_sigma_is_positive[sigma_idx]:
                        current_video = self._renoise_block(pred_v, next_sigma)
                        # post_process_latent after Euler / re-noise step
                        current_video = self._lock_first_frame(
                            current_video, img_lat, image_conditioning_strength, lock_image
                        )
                        if pred_a is not None:
                            current_audio = self._renoise_block(pred_a, next_sigma)
                    else:
                        current_video = pred_v
                        if pred_a is not None:
                            current_audio = pred_a

                # Final block output: keep frame-0 locked to clean image.
                denoised_v = self._lock_first_frame(
                    pred_v, img_lat, image_conditioning_strength, lock_image
                )
                denoised_a = pred_a if current_audio is not None else None

            video[:, block.video_start:block.video_end] = denoised_v
            if audio is not None and denoised_a is not None:
                audio[:, block.audio_start:block.audio_end] = denoised_a

            # --- Context-noise cache refresh ---
            # A request owns this cache only for the duration of generate().
            # The terminal block has no successor, so its refresh is optional
            # dead work; keeping the switch explicit preserves an instant
            # rollback path for validation and future cache-persistence modes.
            is_terminal_block = block_idx == len(blocks) - 1
            merged_idle_visible_blocks = bool(
                merge_terminal_visible_blocks
                and not use_prefix
                and is_terminal_block
                and v_len == 6
                and a_len == 50
            )
            user_visible_pair_schedule_active = bool(
                merge_user_visible_pairs and not use_prefix
            )
            if merged_idle_visible_blocks:
                logical_block_indices = (2, 3)
            elif user_visible_pair_schedule_active:
                logical_block_indices = {
                    2: (2, 3),
                    3: (4, 5),
                    4: (6,),
                }.get(block_idx, ())
                if not logical_block_indices:
                    raise RuntimeError(
                        "user visible-pair layout lost its logical block mapping"
                    )
            else:
                logical_block_indices = (block_idx,)
            logical_pixel_frames = tuple(24 for _ in logical_block_indices)
            logical_audio_frames = tuple(25 for _ in logical_block_indices)
            if not (
                merged_idle_visible_blocks or user_visible_pair_schedule_active
            ):
                logical_pixel_frames = (
                    self.latent_range_to_pixel_frames(
                        block.video_start, block.video_end
                    ),
                )
                logical_audio_frames = (a_len,)
            refresh_context = not (
                self.skip_terminal_context_refresh and is_terminal_block
            )
            if anchor_kv_cache_hit:
                self._restore_temporal_kv(kv_caches, anchor_snapshot)
                anchor_kv_cache_bytes = int(anchor_snapshot["bytes"])
                refresh_context = False
            if refresh_context:
                ctx_t = float(self.context_noise) / float(self.num_train_timestep)
                ctx_sigma_v = torch.full(
                    (batch_size, v_len), ctx_t, device=device, dtype=dtype
                )
                ctx_sigma_v = self._apply_first_frame_sigma(
                    ctx_sigma_v, img_lat, image_conditioning_strength, lock_image
                )
                if ctx_t > 0.0:
                    noisy_ctx_v = self.add_noise_fn(
                        denoised_v, torch.randn_like(denoised_v), ctx_sigma_v,
                    )
                    noisy_ctx_v = self._lock_first_frame(
                        noisy_ctx_v,
                        img_lat,
                        image_conditioning_strength,
                        lock_image,
                    )
                else:
                    noisy_ctx_v = denoised_v

                noisy_ctx_a = None
                ctx_sigma_a = None
                if denoised_a is not None:
                    ctx_sigma_a = torch.full(
                        (batch_size, a_len), ctx_t, device=device, dtype=dtype
                    )
                    if ctx_t > 0.0:
                        noisy_ctx_a = self.add_noise_fn(
                            denoised_a, torch.randn_like(denoised_a), ctx_sigma_a,
                        )
                    else:
                        noisy_ctx_a = denoised_a

                if tether_runtime is not None:
                    tether_runtime.is_context_pass = True
                try:
                    self.generator(
                        noisy_image_or_video=noisy_ctx_v,
                        conditional_dict=conditional_dict,
                        timestep=ctx_sigma_v,
                        noisy_audio=noisy_ctx_a,
                        audio_timestep=ctx_sigma_a,
                        kv_caches=kv_caches,
                        current_video_start_frame=block.video_start,
                        current_audio_start_frame=block.audio_start,
                        video_text_cache_slot=(
                            len(self.denoising_sigmas) - 1
                            if not lock_image or ctx_t == 0.0
                            else None
                        ),
                        audio_text_cache_slot=len(self.denoising_sigmas) - 1,
                    )
                finally:
                    if tether_runtime is not None:
                        tether_runtime.is_context_pass = False

            if (
                anchor_cache_eligible
                and block_idx == 0
                and anchor_snapshot is None
            ):
                anchor_kv_cache_bytes = self._anchor_kv_put(
                    str(anchor_kv_cache_key), kv_caches
                )

            if block_timings is not None and device.type == "cuda":
                torch.cuda.synchronize()
            block_elapsed = time.perf_counter() - block_t0
            if block_timings is not None:
                pixel_frames = self.latent_range_to_pixel_frames(
                    block.video_start, block.video_end
                )
                block_timings.append(
                    {
                        "block_idx": block_idx,
                        "video_start": block.video_start,
                        "video_end": block.video_end,
                        "latent_frames": v_len,
                        "audio_frames": a_len,
                        "pixel_frames": pixel_frames,
                        "merged_idle_visible_blocks": merged_idle_visible_blocks,
                        "merged_user_visible_pairs": user_visible_pair_schedule_active,
                        "logical_block_indices": logical_block_indices,
                        "logical_pixel_frames": logical_pixel_frames,
                        "logical_audio_frames": logical_audio_frames,
                        "is_prefix": use_prefix,
                        "decode_prefix": decode_prefix,
                        "anchor_kv_cache_hit": anchor_kv_cache_hit,
                        "anchor_kv_cache_bytes": anchor_kv_cache_bytes,
                        "elapsed_s": block_elapsed,
                        "t_since_start_s": time.perf_counter() - stream_t0,
                        "block_fps": pixel_frames / max(block_elapsed, 1e-9),
                    }
                )

            if block_callback is not None:
                block_callback(
                    {
                        "block_idx": block_idx,
                        "video_start": block.video_start,
                        "video_end": block.video_end,
                        "audio_start": block.audio_start,
                        "audio_end": block.audio_end,
                        "is_prefix": use_prefix,
                        "decode_prefix": decode_prefix,
                        "anchor_kv_cache_hit": anchor_kv_cache_hit,
                        "anchor_kv_cache_bytes": anchor_kv_cache_bytes,
                        "pixel_frames": self.latent_range_to_pixel_frames(
                            block.video_start, block.video_end
                        ),
                        "merged_idle_visible_blocks": merged_idle_visible_blocks,
                        "merged_user_visible_pairs": user_visible_pair_schedule_active,
                        "logical_block_indices": logical_block_indices,
                        "logical_pixel_frames": logical_pixel_frames,
                        "logical_audio_frames": logical_audio_frames,
                        "elapsed_s": block_elapsed,
                        "video_latent": denoised_v.detach(),
                        "audio_latent": (
                            denoised_a.detach() if denoised_a is not None else None
                        ),
                    }
                )

            if self.clear_cuda_cache_per_round and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return video, audio
