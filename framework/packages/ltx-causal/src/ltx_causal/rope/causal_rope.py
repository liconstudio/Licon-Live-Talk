"""
Causal RoPE: Rotary Position Embedding with temporal offset for causal training.

LTX-2.3 / causal student uses SPLIT RoPE only (matches upstream ltx-core default).

This module implements:
- causal_precompute_freqs_cis: Precompute RoPE frequencies with frame offset
- apply_split_rotary_emb: Apply split rotary embedding
- Supports both video (3D positions) and audio (1D positions)

Positions are in PHYSICAL coordinates (seconds / pixels), matching the
original LTX-2 pipeline.
"""

import math
from enum import Enum
from typing import List, Optional, Tuple, Union

import torch
from einops import rearrange


class CausalRopeType(Enum):
    """RoPE type for causal LTX — LTX-2.3 SPLIT only."""

    SPLIT = "split"


# ============================================================================
# LTX-2 Physical Coordinate Constants
# ============================================================================
# Positions must be in PHYSICAL space (seconds / pixels), NOT latent indices.
# Using latent indices causes ~33x spatial error and ~3-5x temporal error,
# leading to gradient norms of 1e+15.

_VIDEO_TEMPORAL_SCALE = 8        # VAE temporal downsampling factor
_VIDEO_SPATIAL_SCALE = 32        # VAE spatial downsampling factor
_VIDEO_FPS = 24                  # Video frames per second
_AUDIO_DOWNSAMPLE_FACTOR = 4     # Audio latent temporal downsample factor
_AUDIO_HOP_LENGTH = 160          # Mel spectrogram hop length
_AUDIO_SAMPLE_RATE = 16000       # Audio mel processing sample rate


# ============================================================================
# Frequency Grid Generation
# ============================================================================

def generate_freq_grid(
    theta: float,
    max_pos_count: int,
    inner_dim: int,
    device: Union[torch.device, str] = "cuda",
) -> torch.Tensor:
    """
    Generate frequency grid for RoPE.

    Compatible with LTX-2's generate_freq_grid_pytorch.

    Args:
        theta: Base frequency (typically 10000)
        max_pos_count: Number of position dimensions
        inner_dim: Inner dimension of attention
        device: Target device

    Returns:
        Frequency indices tensor
    """
    start = 1
    end = theta
    n_elem = 2 * max_pos_count

    indices = theta ** (
        torch.linspace(
            math.log(start, theta),
            math.log(end, theta),
            inner_dim // n_elem,
            dtype=torch.float32,
            device=device,
        )
    )
    indices = indices * math.pi / 2

    return indices


# ============================================================================
# Standard RoPE Application (SPLIT / LTX-2.3)
# ============================================================================

def apply_split_rotary_emb(
    input_tensor: torch.Tensor,
    cos_freqs: torch.Tensor,
    sin_freqs: torch.Tensor,
) -> torch.Tensor:
    """Apply SPLIT RoPE — aligned with ltx_core.model.transformer.rope.apply_split_rotary_emb."""
    if sin_freqs.shape != cos_freqs.shape:
        raise ValueError(
            f"apply_split_rotary_emb: sin_freqs.shape {tuple(sin_freqs.shape)} must equal "
            f"cos_freqs.shape {tuple(cos_freqs.shape)}."
        )
    needs_reshape = input_tensor.ndim != 4 and cos_freqs.ndim == 4
    if needs_reshape:
        b_freq = cos_freqs.shape[0]
        h = cos_freqs.shape[1]
        b_in = input_tensor.shape[0]
        if b_freq not in (1, b_in):
            raise ValueError(
                f"apply_split_rotary_emb: cos_freqs batch ({b_freq}) must be 1 "
                f"(broadcast) or equal input_tensor batch ({b_in})."
            )
        # `unflatten` only touches the last dim, keeping the batch and seq dims as
        # the input tensor's own symbolic ints under torch.compile.
        input_tensor = input_tensor.unflatten(-1, (h, -1)).transpose(1, 2)

    split_input = rearrange(input_tensor, "... (d r) -> ... d r", d=2)
    first_half_input = split_input[..., :1, :]
    second_half_input = split_input[..., 1:, :]

    output = split_input * cos_freqs.unsqueeze(-2)
    first_half_output = output[..., :1, :]
    second_half_output = output[..., 1:, :]

    first_half_output.addcmul_(-sin_freqs.unsqueeze(-2), second_half_input)
    second_half_output.addcmul_(sin_freqs.unsqueeze(-2), first_half_input)

    output = rearrange(output, "... d r -> ... (d r)")
    if needs_reshape:
        output = output.transpose(1, 2).flatten(-2)

    return output


def split_freqs_cis(
    freqs: torch.Tensor,
    pad_size: int,
    num_attention_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split freqs into multi-head cos/sin — aligned with ltx-core split_freqs_cis."""
    cos_freq = freqs.cos()
    sin_freq = freqs.sin()
    if pad_size != 0:
        cos_padding = torch.ones_like(cos_freq[:, :, :pad_size])
        sin_padding = torch.zeros_like(sin_freq[:, :, :pad_size])
        cos_freq = torch.cat([cos_padding, cos_freq], dim=-1)
        sin_freq = torch.cat([sin_padding, sin_freq], dim=-1)

    batch_size, seq_len = cos_freq.shape[0], cos_freq.shape[1]
    cos_freq = cos_freq.reshape(batch_size, seq_len, num_attention_heads, -1)
    sin_freq = sin_freq.reshape(batch_size, seq_len, num_attention_heads, -1)
    cos_freq = cos_freq.transpose(1, 2)  # (B, H, T, D//2)
    sin_freq = sin_freq.transpose(1, 2)
    return cos_freq, sin_freq


def _require_split(rope_type: CausalRopeType) -> None:
    if rope_type != CausalRopeType.SPLIT:
        raise ValueError(
            f"Causal RoPE only supports CausalRopeType.SPLIT (LTX-2.3); got {rope_type!r}"
        )


# ============================================================================
# Causal RoPE with Frame Offset
# ============================================================================

def causal_precompute_freqs_cis(
    grid_sizes: torch.Tensor,
    dim: int,
    theta: float = 10000.0,
    max_pos: Optional[List[int]] = None,
    start_frame: int = 0,
    rope_type: CausalRopeType = CausalRopeType.SPLIT,
    device: Union[torch.device, str] = "cuda",
    dtype: torch.dtype = torch.float32,
    is_audio: bool = False,
    num_attention_heads: int = 32,
    video_fps: float = _VIDEO_FPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute RoPE frequencies with causal frame offset.

    CRITICAL: Positions are in PHYSICAL coordinates (seconds / pixels), matching
    the original LTX-2 pipeline (ltx-core). Using bare latent indices causes
    gradient norm explosion (~1e15).

    For video 3D:
        - Temporal: pixel frames with causal fix → seconds (/ fps=24)
        - Spatial: pixel midpoints (latent * 32 + 16)
    For audio 1D (is_audio=True):
        - Temporal: mel frames with causal fix → seconds (* hop/sr)
    For video temporal 1D (is_audio=False):
        - Same as video temporal axis

    Args:
        grid_sizes: Position grid sizes [B, num_dims] or [B, num_dims, 2]
                   For video: [B, 3] with (F, H, W)
                   For audio: [B, 1] with (F,)
        dim: Inner dimension for RoPE
        theta: Base frequency
        max_pos: Maximum positions per dimension (default [20, 2048, 2048])
        start_frame: Starting frame offset for causal generation
        rope_type: Must be CausalRopeType.SPLIT (LTX-2.3)
        device: Target device
        dtype: Output dtype
        is_audio: If True and num_pos_dims==1, use audio timing conversion.
                  If False and num_pos_dims==1, use video temporal conversion.

    Returns:
        (cos_freq, sin_freq): Tuple of frequency tensors, layout [B, H, T, D//2]
    """
    _require_split(rope_type)
    if video_fps <= 0.0:
        raise ValueError(f"video_fps must be positive, got {video_fps}")

    if max_pos is None:
        max_pos = [20, 2048, 2048]

    # Handle 2D grid_sizes (start/end format) by taking mean
    if grid_sizes.ndim == 3:
        grid_sizes = (grid_sizes[..., 0] + grid_sizes[..., 1]) / 2.0

    num_pos_dims = grid_sizes.shape[1]

    # Generate frequency indices
    indices = generate_freq_grid(theta, num_pos_dims, dim, device)

    # Build position indices with frame offset
    all_freqs = []

    for batch_idx in range(grid_sizes.shape[0]):
        sizes = grid_sizes[batch_idx].tolist()
        seq_len = int(math.prod(sizes))

        if num_pos_dims == 3:
            # Video: 3D positions (F, H, W) in PHYSICAL coordinates
            f, h, w = [int(s) for s in sizes]

            # Temporal: latent frame → pixel bounds → midpoint in seconds
            # Matches get_pixel_coords() + causal_fix + /fps in ltx-core
            latent_t = torch.arange(start_frame, start_frame + f, device=device, dtype=torch.float32)
            pixel_t_start = (latent_t * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
            pixel_t_end = ((latent_t + 1) * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
            t_seconds = (pixel_t_start + pixel_t_end) / 2.0 / float(video_fps)

            # Spatial: latent coord → pixel bounds → midpoint
            # Matches get_pixel_coords() (no causal fix for spatial)
            h_pixels = torch.arange(h, device=device, dtype=torch.float32) * _VIDEO_SPATIAL_SCALE + _VIDEO_SPATIAL_SCALE / 2.0
            w_pixels = torch.arange(w, device=device, dtype=torch.float32) * _VIDEO_SPATIAL_SCALE + _VIDEO_SPATIAL_SCALE / 2.0

            # Normalize by max_pos (matching get_fractional_positions)
            t_frac = t_seconds / max_pos[0]
            h_frac = h_pixels / max_pos[1]
            w_frac = w_pixels / max_pos[2]

            # Build meshgrid: [F, H, W, 3]
            grid_t, grid_h, grid_w = torch.meshgrid(t_frac, h_frac, w_frac, indexing="ij")
            fractional_positions = torch.stack([grid_t, grid_h, grid_w], dim=-1)
            fractional_positions = fractional_positions.reshape(seq_len, num_pos_dims)

            # Compute frequencies matching original generate_freqs:
            #   freqs = (indices * (frac * 2 - 1)).transpose(-1, -2).flatten(2)
            freqs = (indices * (fractional_positions.unsqueeze(-1) * 2 - 1))
            freqs = freqs.transpose(-1, -2).flatten(1)

        elif num_pos_dims == 1:
            # 1D temporal positions
            f = int(sizes[0])
            latent_t = torch.arange(start_frame, start_frame + f, device=device, dtype=torch.float32)

            if is_audio:
                # Audio: latent frame → mel frame with causal fix → seconds
                # Matches AudioPatchifier._get_audio_latent_time_in_sec()
                mel_start = (latent_t * _AUDIO_DOWNSAMPLE_FACTOR + 1 - _AUDIO_DOWNSAMPLE_FACTOR).clamp(min=0)
                mel_end = ((latent_t + 1) * _AUDIO_DOWNSAMPLE_FACTOR + 1 - _AUDIO_DOWNSAMPLE_FACTOR).clamp(min=0)
                t_seconds = (mel_start + mel_end) / 2.0 * _AUDIO_HOP_LENGTH / _AUDIO_SAMPLE_RATE
            else:
                # Video temporal: latent frame → pixel frame with causal fix → seconds
                pixel_t_start = (latent_t * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
                pixel_t_end = ((latent_t + 1) * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
                t_seconds = (pixel_t_start + pixel_t_end) / 2.0 / float(video_fps)

            t_frac = t_seconds / max_pos[0]

            fractional_positions = t_frac.unsqueeze(-1)
            freqs = (indices * (fractional_positions.unsqueeze(-1) * 2 - 1))
            freqs = freqs.transpose(-1, -2).flatten(1)

        else:
            raise ValueError(f"Unsupported num_pos_dims: {num_pos_dims}")

        all_freqs.append(freqs)

    freqs = torch.stack(all_freqs, dim=0)

    expected_freqs = dim // 2
    pad_size = expected_freqs - freqs.shape[-1]
    cos_freq, sin_freq = split_freqs_cis(freqs, pad_size, num_attention_heads)
    return cos_freq.to(dtype), sin_freq.to(dtype)


def _latent_frames_to_seconds(
    latent_t: torch.Tensor,
    is_audio: bool,
    video_fps: float = _VIDEO_FPS,
) -> torch.Tensor:
    """Convert latent frame indices to physical seconds (LTX-2 patchifier convention)."""
    if is_audio:
        mel_start = (latent_t * _AUDIO_DOWNSAMPLE_FACTOR + 1 - _AUDIO_DOWNSAMPLE_FACTOR).clamp(min=0)
        mel_end = ((latent_t + 1) * _AUDIO_DOWNSAMPLE_FACTOR + 1 - _AUDIO_DOWNSAMPLE_FACTOR).clamp(min=0)
        return (mel_start + mel_end) / 2.0 * _AUDIO_HOP_LENGTH / _AUDIO_SAMPLE_RATE

    pixel_t_start = (latent_t * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
    pixel_t_end = ((latent_t + 1) * _VIDEO_TEMPORAL_SCALE + 1 - _VIDEO_TEMPORAL_SCALE).clamp(min=0)
    if video_fps <= 0.0:
        raise ValueError(f"video_fps must be positive, got {video_fps}")
    return (pixel_t_start + pixel_t_end) / 2.0 / float(video_fps)


def causal_precompute_temporal_cross_freqs_cis(
    num_frames: int,
    tokens_per_frame: int,
    dim: int,
    theta: float = 10000.0,
    max_pos: Optional[List[int]] = None,
    start_frame: int = 0,
    rope_type: CausalRopeType = CausalRopeType.SPLIT,
    device: Union[torch.device, str] = "cuda",
    dtype: torch.dtype = torch.float32,
    is_audio: bool = False,
    num_attention_heads: int = 32,
    video_fps: float = _VIDEO_FPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute A/V cross-attention RoPE like LTX-2 upstream.

    Upstream builds cross PE from ``modality.positions[:, 0:1, :]``:
    temporal-only coordinates that are already per-token (video length F*H*W,
    audio length F). Same-frame spatial tokens share the same time.

    Returns SPLIT layout ``[B, H, T, D]`` matching LTX-2.3.
    """
    _require_split(rope_type)

    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")

    if max_pos is None:
        max_pos = [20]
    temporal_max_pos = int(max_pos[0])

    indices = generate_freq_grid(theta, 1, dim, device)
    latent_t = torch.arange(
        start_frame, start_frame + num_frames, device=device, dtype=torch.float32
    )
    t_frac = _latent_frames_to_seconds(
        latent_t,
        is_audio=is_audio,
        video_fps=video_fps,
    ) / temporal_max_pos

    # Per-token temporal axis: frame-major order matching video patchify (F, H, W).
    if tokens_per_frame > 1:
        t_frac = t_frac.repeat_interleave(int(tokens_per_frame))

    fractional_positions = t_frac.unsqueeze(-1)  # [T, 1]
    freqs = (indices * (fractional_positions.unsqueeze(-1) * 2 - 1))
    freqs = freqs.transpose(-1, -2).flatten(1).unsqueeze(0)  # [1, T, D_freq]

    expected_freqs = dim // 2
    pad_size = expected_freqs - freqs.shape[-1]
    cos_freq, sin_freq = split_freqs_cis(freqs, pad_size, num_attention_heads)
    return cos_freq.to(dtype), sin_freq.to(dtype)
