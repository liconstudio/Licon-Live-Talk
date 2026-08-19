from __future__ import annotations

import math

from ltx_causal.attention.mask_builder import (
    AUDIO_LATENT_FPS,
    VIDEO_VAE_TEMPORAL_COMPRESSION,
    AVBlock,
)


def pixel_frames_from_video_latents(video_latent_frames: int) -> int:
    """Return the LTX ``8n+1`` pixel-frame canvas for video latents."""
    video_latent_frames = int(video_latent_frames)
    if video_latent_frames <= 0:
        raise ValueError("video_latent_frames must be positive")
    return 1 + (video_latent_frames - 1) * VIDEO_VAE_TEMPORAL_COMPRESSION


def video_latents_from_pixel_frames(pixel_frames: int) -> int:
    """Convert an LTX ``8n+1`` frame canvas to temporal video latents."""
    pixel_frames = int(pixel_frames)
    if pixel_frames <= 0 or (pixel_frames - 1) % VIDEO_VAE_TEMPORAL_COMPRESSION:
        raise ValueError("pixel_frames must satisfy 1 + 8*k")
    return 1 + (pixel_frames - 1) // VIDEO_VAE_TEMPORAL_COMPRESSION


def _audio_end_for_video_end(video_end: int, video_fps: float) -> int:
    if video_fps <= 0.0:
        raise ValueError(f"video_fps must be positive, got {video_fps}")
    pixel_frames = pixel_frames_from_video_latents(video_end)
    return int(round(pixel_frames / float(video_fps) * AUDIO_LATENT_FPS))


def compute_streaming_av_blocks(
    total_video_latent_frames: int,
    num_frame_per_block: int = 3,
    num_frame_per_block_first: int = 4,
    video_fps: float = 24.0,
) -> list[AVBlock]:
    """Build the realtime 4/3 layout and allow one short final block.

    Training clips remain on the strict ``first + k * regular`` layout.  A
    realtime command, however, may end between regular block boundaries.  In
    particular, native 16 FPS for five seconds is 81 frames / 11 latents:
    ``[4, 3, 3, 1]``.  The short block is allowed only at the tail; every
    preceding block keeps the validated 4/3 geometry.
    """
    total_video_latent_frames = int(total_video_latent_frames)
    first = int(num_frame_per_block_first)
    regular = int(num_frame_per_block)
    if first <= 0 or regular <= 0:
        raise ValueError("causal block sizes must be positive")
    if total_video_latent_frames < first:
        raise ValueError(
            f"need at least {first} video latents, got {total_video_latent_frames}"
        )

    blocks: list[AVBlock] = []
    video_start = 0
    audio_start = 0
    block_idx = 0
    while video_start < total_video_latent_frames:
        target = first if block_idx == 0 else regular
        video_end = min(video_start + target, total_video_latent_frames)
        audio_end = _audio_end_for_video_end(video_end, video_fps)
        blocks.append(
            AVBlock(
                block_idx=block_idx,
                video_start=video_start,
                video_end=video_end,
                audio_start=audio_start,
                audio_end=audio_end,
            )
        )
        video_start = video_end
        audio_start = audio_end
        block_idx += 1
    return blocks


def merge_idle_visible_av_blocks(
    blocks: list[AVBlock],
    *,
    prefix_block_count: int,
) -> list[AVBlock]:
    """Merge the exact 24-FPS idle continuation tail from 3+3 to 6 latents.

    This is deliberately *not* a general block coalescer.  Stage2/Stage3 were
    validated with the causal 4/3 video and 26/25 audio geometry, so a 6/50
    block is out of distribution and can introduce motion anticipation,
    smearing, or AV boundary drift.  The caller must opt in and provide the
    one audited layout: fixed anchor 4/26, motion history 3/25, then exactly
    two visible 3/25 blocks.
    """
    if int(prefix_block_count) != 2:
        raise ValueError("idle visible-block merge requires exactly two prefix blocks")

    layout = [
        (
            int(block.block_idx),
            int(block.video_start),
            int(block.video_end),
            int(block.audio_start),
            int(block.audio_end),
        )
        for block in blocks
    ]
    expected = [
        (0, 0, 4, 0, 26),
        (1, 4, 7, 26, 51),
        (2, 7, 10, 51, 76),
        (3, 10, 13, 76, 101),
    ]
    if layout != expected:
        raise ValueError(
            "idle visible-block merge requires the exact 24-FPS "
            f"4/3/3/3 and 26/25/25/25 layout, got {layout}"
        )

    return [
        blocks[0],
        blocks[1],
        AVBlock(
            block_idx=2,
            video_start=7,
            video_end=13,
            audio_start=51,
            audio_end=101,
        ),
    ]


def merge_user_visible_av_pairs(
    blocks: list[AVBlock],
    *,
    prefix_block_count: int,
) -> list[AVBlock]:
    """Pair the exact 121-frame continuation tail as ``[6, 6, 3]``.

    This opt-in layout is out of distribution: Stage2/Stage3 learned regular
    3/25 causal blocks, while each 6/50 pair has two seconds of intra-block
    attention.  Keep the fixed 4/26 anchor and 3/25 motion-history prefix,
    pair only the first four of exactly five visible blocks, and retain the
    final 3/25 block so only it can use the terminal-refresh skip.
    """
    if int(prefix_block_count) != 2:
        raise ValueError("user visible-pair merge requires exactly two prefix blocks")

    layout = [
        (
            int(block.block_idx),
            int(block.video_start),
            int(block.video_end),
            int(block.audio_start),
            int(block.audio_end),
        )
        for block in blocks
    ]
    expected = [
        (0, 0, 4, 0, 26),
        (1, 4, 7, 26, 51),
        (2, 7, 10, 51, 76),
        (3, 10, 13, 76, 101),
        (4, 13, 16, 101, 126),
        (5, 16, 19, 126, 151),
        (6, 19, 22, 151, 176),
    ]
    if layout != expected:
        raise ValueError(
            "user visible-pair merge requires the exact 24-FPS 121-frame "
            f"continuation layout, got {layout}"
        )

    return [
        blocks[0],
        blocks[1],
        AVBlock(
            block_idx=2,
            video_start=7,
            video_end=13,
            audio_start=51,
            audio_end=101,
        ),
        AVBlock(
            block_idx=3,
            video_start=13,
            video_end=19,
            audio_start=101,
            audio_end=151,
        ),
        AVBlock(
            block_idx=4,
            video_start=19,
            video_end=22,
            audio_start=151,
            audio_end=176,
        ),
    ]


def compute_streaming_aligned_audio_frames(
    total_video_latent_frames: int,
    num_frame_per_block: int = 3,
    num_frame_per_block_first: int = 4,
    video_fps: float = 24.0,
) -> int:
    blocks = compute_streaming_av_blocks(
        total_video_latent_frames,
        num_frame_per_block=num_frame_per_block,
        num_frame_per_block_first=num_frame_per_block_first,
        video_fps=video_fps,
    )
    return blocks[-1].audio_end


def continuation_canvas_pixel_frames(
    command_pixel_frames: int,
    prefix_video_latents: int,
) -> int:
    """Internal canvas needed to append one full command after a prefix.

    An 81-frame command has one boundary/reference frame and 80 new frames.
    A continuation therefore generates 10 new temporal latents after its
    hidden anchor/history prefix, rather than treating the prefix as part of
    the command's five-second budget.
    """
    command_latents = video_latents_from_pixel_frames(command_pixel_frames)
    new_latents = command_latents - 1
    prefix_video_latents = int(prefix_video_latents)
    if prefix_video_latents <= 0 or new_latents <= 0:
        raise ValueError("continuation requires a positive prefix and new content")
    return pixel_frames_from_video_latents(prefix_video_latents + new_latents)


def continuation_block_count(
    command_pixel_frames: int,
    num_frame_per_block: int,
) -> int:
    """Number of visible causal blocks in one continuation command."""
    command_latents = video_latents_from_pixel_frames(command_pixel_frames)
    return int(math.ceil((command_latents - 1) / int(num_frame_per_block)))
