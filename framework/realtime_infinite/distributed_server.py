from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from contextlib import contextmanager
from datetime import timedelta

import torch

from ltx_pipelines.multigpu.controller import MGPUController

from .block_layout import (
    compute_streaming_aligned_audio_frames,
    compute_streaming_av_blocks,
    continuation_block_count,
)
from .distributed_runner import DistributedCausalRunner, DistributedStreamingBackend
from .distributed_sp import validate_world_size
from .dialogue import validate_qwen_model_directory
from .engine import GenerationEngine
from .server import serve
from .split_runner import (
    DistributedGemmaRunner,
    SplitGemmaConditionedStreamingBackend,
)


DEFAULT_IDLE_PROMPTS = (
    "A calm, quiet close-up portrait of a girl listening attentively, with gently "
    "closed lips, a relaxed face, subtle blinking, and natural breathing.",
    "A peaceful, quiet close-up portrait of a girl listening attentively, with gently "
    "closed lips, a relaxed face, subtle blinking, and natural breathing.",
)
DEFAULT_DIALOGUE_MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "qwen-3.5-4B",
)


def _parse_devices(text: str | None, num_gpus: int) -> list[int] | None:
    if text is None or not text.strip():
        return None
    devices = [int(item.strip()) for item in text.split(",") if item.strip()]
    if len(devices) != num_gpus:
        raise ValueError(
            f"--devices must contain exactly {num_gpus} entries; got {devices}"
        )
    if len(set(devices)) != len(devices):
        raise ValueError(f"--devices contains duplicates: {devices}")
    return devices


def _limit_visible_devices(num_gpus: int, physical_devices: list[int] | None) -> None:
    if physical_devices is not None:
        selected = [str(device) for device in physical_devices]
    else:
        configured = os.environ.get("CUDA_VISIBLE_DEVICES")
        if configured:
            selected = [item.strip() for item in configured.split(",") if item.strip()]
            if len(selected) < num_gpus:
                raise RuntimeError(
                    f"requested {num_gpus} GPUs but CUDA_VISIBLE_DEVICES contains {selected}"
                )
            selected = selected[:num_gpus]
        else:
            selected = [str(device) for device in range(num_gpus)]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)


@contextmanager
def _temporary_cuda_visibility(selected: list[str]):
    """Constrain newly spawned workers without changing already-running fleets."""
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def main() -> None:
    parser = argparse.ArgumentParser(
        description="4/8-GPU LTX latent-handoff pseudo-infinite realtime server"
    )
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--generator-ckpt", required=True)
    parser.add_argument("--gemma-path", required=True)
    parser.add_argument(
        "--dialogue-model-path",
        default=DEFAULT_DIALOGUE_MODEL_PATH,
        help="local Qwen3.5 model directory loaded on the Gemma fleet driver",
    )
    parser.add_argument(
        "--disable-dialogue",
        action="store_true",
        help="start the video service without loading the Qwen dialogue model",
    )
    parser.add_argument("--dialogue-max-chars", type=int, default=10)
    parser.add_argument("--dialogue-max-new-tokens", type=int, default=16)
    parser.add_argument("--dialogue-history-turns", type=int, default=4)
    parser.add_argument("--num-gpus", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--worker-layout",
        choices=("colocated", "split4"),
        default="colocated",
        help=(
            "colocated runs every model on every visible rank; split4 requires 8 GPUs "
            "and runs DiT+image/AV VAE on logical GPUs 0-3 with Gemma+Qwen on 4-7"
        ),
    )
    parser.add_argument("--devices", default=None, help="physical GPU ids, e.g. 0,1,2,3")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--num-frames",
        type=int,
        default=121,
        help="user instruction frame budget; default 121 (five seconds at 24 FPS)",
    )
    parser.add_argument(
        "--idle-num-frames",
        type=int,
        default=49,
        help="automatic listen/wait frame budget; default 49 (two seconds at 24 FPS)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=24.0,
        help="native model and playback FPS used by video RoPE and AV alignment",
    )
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument(
        "--denoising-step-list",
        default="1000,909,736,387,0",
        help=(
            "Denoising trajectory including the terminal zero; the default "
            "uses four DiT forwards on the validated scheduler nodes"
        ),
    )
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--num-frame-per-block", type=int, default=3)
    parser.add_argument("--num-frame-per-block-first", type=int, default=4)
    parser.add_argument("--context-noise", type=int, default=0)
    parser.add_argument(
        "--skip-terminal-context-refresh",
        action="store_true",
        help=(
            "skip the final block's cache-refresh forward when the request-local "
            "KV cache has no downstream consumer"
        ),
    )
    parser.add_argument(
        "--skip-history-prefix-decode",
        action="store_true",
        help=(
            "defer the hidden continuation-history VAE decode until the first "
            "visible cumulative block; disabled by default for instant rollback"
        ),
    )
    parser.add_argument(
        "--concurrent-av-decode",
        action="store_true",
        help=(
            "run the driver Audio VAE/vocoder concurrently with the distributed "
            "Video VAE; disabled by default for instant rollback"
        ),
    )
    parser.add_argument(
        "--terminal-batch-decode",
        action="store_true",
        help=(
            "decode the two visible blocks of a continuation segment once at "
            "the terminal block, then publish the original two batches; disabled "
            "by default for instant rollback"
        ),
    )
    parser.add_argument(
        "--merge-idle-visible-blocks",
        action="store_true",
        help=(
            "merge the exact two idle continuation blocks into one 6/50 "
            "out-of-distribution AV block, then decode and publish the original "
            "two batches; disabled by default for instant rollback"
        ),
    )
    parser.add_argument(
        "--merge-user-visible-pairs",
        action="store_true",
        help=(
            "pair only a 121-frame user continuation's five visible 3/25 "
            "blocks as 6/50, 6/50, 3/25, then publish the original five "
            "batches; disabled by default for isolated A/B and rollback"
        ),
    )
    parser.add_argument(
        "--prime-next-kv-layout",
        action="store_true",
        help=(
            "publish the next visible block's shared video-KV All2All layout "
            "before its predecessor is released to VAE decode; disabled by default"
        ),
    )
    parser.add_argument(
        "--kv-layout-pool",
        action="store_true",
        help=(
            "preconfigure fixed-layout video-KV All2All instances during startup "
            "so known hot layouts require no metadata upload; disabled by default"
        ),
    )
    parser.add_argument(
        "--anchor-kv-cache-size",
        type=int,
        default=0,
        help=(
            "LRU entries for deterministic fixed-anchor temporal KV snapshots; "
            "zero disables the optimization"
        ),
    )
    parser.add_argument("--num-train-timestep", type=int, default=1000)
    parser.add_argument("--disable-causal-mask", action="store_true")
    parser.add_argument("--enable-causal-log-rescale", action="store_true")
    parser.add_argument("--startup-timeout-minutes", type=float, default=90.0)
    parser.add_argument("--startup-buffer-seconds", type=float, default=1.0)
    parser.add_argument("--prompt-cache-size", type=int, default=16)
    parser.add_argument("--image-cache-size", type=int, default=8)
    parser.add_argument("--gemma-compact-multiple", type=int, default=64)
    parser.add_argument("--disable-preflight-overlap", action="store_true")
    parser.add_argument(
        "--idle-prompt",
        action="append",
        default=None,
        help="pre-encode and cycle this prompt while no user prompt is queued; repeatable",
    )
    parser.add_argument("--session-cache-size", type=int, default=2)
    parser.add_argument(
        "--continuation-mode",
        choices=("rolling_tail", "anchor_history"),
        default="anchor_history",
        help=(
            "rolling_tail reuses only the latest first-block-sized tail; "
            "anchor_history gives DiT a fixed first-block anchor plus the latest "
            "regular motion block while VAE decodes only the motion history"
        ),
    )
    parser.add_argument("--max-buffered-blocks", type=int, default=2)
    parser.add_argument("--sp-max-tokens", type=int, default=32768)
    parser.add_argument("--parallel-mode", choices=("sp", "tp"), default="sp")
    parser.add_argument(
        "--attention-backend",
        choices=("sdpa", "fa3", "sage2"),
        default="sdpa",
        help="unmasked causal attention kernel; explicit-mask calls stay on SDPA",
    )
    parser.add_argument(
        "--attention-fallback",
        choices=("error", "sdpa"),
        default="error",
        help="behavior for unsupported unmasked inputs or external-kernel failures",
    )
    parser.add_argument(
        "--generator-quantization",
        choices=("none", "fp8-blockwise", "int8-quanto"),
        default="none",
        help=(
            "quantize causal DiT linears after checkpoint load; int8-quanto "
            "reproduces the official LTX weight-only policy"
        ),
    )
    parser.add_argument(
        "--a2a-num-sms",
        type=int,
        default=None,
        help="SMs reserved by each causal SP IPC collective (SP mode only)",
    )
    args = parser.parse_args()

    if not 1 <= args.dialogue_max_chars <= 10:
        raise ValueError("--dialogue-max-chars must be between 1 and 10")
    if not 1 <= args.dialogue_max_new_tokens <= 32:
        raise ValueError("--dialogue-max-new-tokens must be between 1 and 32")
    if not 0 <= args.dialogue_history_turns <= 8:
        raise ValueError("--dialogue-history-turns must be between 0 and 8")
    dialogue_enabled = not args.disable_dialogue
    dialogue_metadata = (
        validate_qwen_model_directory(args.dialogue_model_path)
        if dialogue_enabled
        else {"name": "disabled"}
    )

    validate_world_size(args.num_gpus)
    if args.worker_layout == "split4" and args.num_gpus != 8:
        raise ValueError("--worker-layout split4 requires --num-gpus 8")
    if args.fp32 and args.generator_quantization != "none":
        raise ValueError("generator quantization requires the default BF16 activation dtype")
    if args.prime_next_kv_layout and args.parallel_mode != "sp":
        raise ValueError("--prime-next-kv-layout requires --parallel-mode sp")
    if args.kv_layout_pool and args.parallel_mode != "sp":
        raise ValueError("--kv-layout-pool requires --parallel-mode sp")
    if args.kv_layout_pool and args.prime_next_kv_layout:
        raise ValueError("--kv-layout-pool and --prime-next-kv-layout are mutually exclusive")
    physical_devices = _parse_devices(args.devices, args.num_gpus)
    # ltx_kernels.All2All requires logical cuda index == distributed rank.
    # Remap a requested physical subset before the first CUDA query, then let
    # the fleet bind ranks to logical cuda:0..N-1.
    _limit_visible_devices(args.num_gpus, physical_devices)
    visible_gpus = torch.cuda.device_count()
    if visible_gpus != args.num_gpus:
        raise RuntimeError(
            f"requested exactly {args.num_gpus} GPUs but {visible_gpus} are visible"
        )
    if args.height <= 0 or args.width <= 0 or args.height % 32 or args.width % 32:
        raise ValueError("--height and --width must be positive multiples of the VAE spatial factor 32")
    for option_name, frame_count in (
        ("--num-frames", args.num_frames),
        ("--idle-num-frames", args.idle_num_frames),
    ):
        if frame_count <= 0 or (frame_count - 1) % 8:
            raise ValueError(
                f"{option_name} must satisfy 1 + 8*k (for example 25, 33, 49, 81, 121)"
            )
    if args.fps <= 0.0:
        raise ValueError("--fps must be positive")
    if not 0 <= args.anchor_kv_cache_size <= 8:
        raise ValueError("--anchor-kv-cache-size must be between 0 and 8")
    if args.anchor_kv_cache_size and args.context_noise:
        raise ValueError("anchor KV reuse requires --context-noise 0")
    if not 0.0 <= args.startup_buffer_seconds <= 10.0:
        raise ValueError("--startup-buffer-seconds must be between 0 and 10")
    if not 0 <= args.prompt_cache_size <= 64 or not 0 <= args.image_cache_size <= 64:
        raise ValueError("prompt/image cache sizes must be between 0 and 64")
    if (
        args.gemma_compact_multiple <= 0
        or args.gemma_compact_multiple > 1024
        or 1024 % args.gemma_compact_multiple
    ):
        raise ValueError("--gemma-compact-multiple must be a positive divisor of 1024")
    latent_frames = 1 + (args.num_frames - 1) // 8
    first = args.num_frame_per_block_first
    regular = args.num_frame_per_block
    if first <= 0 or regular <= 0 or latent_frames < first:
        raise ValueError("causal block sizes must be positive and fit inside the latent frame count")
    if args.merge_idle_visible_blocks:
        if args.terminal_batch_decode:
            raise ValueError(
                "--merge-idle-visible-blocks and --terminal-batch-decode are mutually exclusive"
            )
        if not args.skip_terminal_context_refresh:
            raise ValueError(
                "--merge-idle-visible-blocks requires --skip-terminal-context-refresh"
            )
        if not args.skip_history_prefix_decode:
            raise ValueError(
                "--merge-idle-visible-blocks requires --skip-history-prefix-decode"
            )
        try:
            merge_schedule = [
                int(value.strip())
                for value in args.denoising_step_list.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            raise ValueError("--denoising-step-list must contain integers") from exc
        if merge_schedule != [1000, 909, 736, 387, 0]:
            raise ValueError(
                "--merge-idle-visible-blocks requires the strict four-forward "
                "1000,909,736,387,0 schedule"
            )
        if (
            args.continuation_mode != "anchor_history"
            or args.idle_num_frames != 49
            or args.fps != 24.0
            or first != 4
            or regular != 3
        ):
            raise ValueError(
                "--merge-idle-visible-blocks requires anchor_history, 24 FPS, "
                "idle target 49, and 4+3 causal geometry"
            )
    if args.merge_user_visible_pairs:
        if not args.skip_terminal_context_refresh:
            raise ValueError(
                "--merge-user-visible-pairs requires --skip-terminal-context-refresh"
            )
        if not args.skip_history_prefix_decode:
            raise ValueError(
                "--merge-user-visible-pairs requires --skip-history-prefix-decode"
            )
        try:
            user_merge_schedule = [
                int(value.strip())
                for value in args.denoising_step_list.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            raise ValueError("--denoising-step-list must contain integers") from exc
        if user_merge_schedule != [1000, 909, 736, 387, 0]:
            raise ValueError(
                "--merge-user-visible-pairs requires the strict four-forward "
                "1000,909,736,387,0 schedule"
            )
        if (
            args.continuation_mode != "anchor_history"
            or args.num_frames != 121
            or args.idle_num_frames != 49
            or args.fps != 24.0
            or first != 4
            or regular != 3
        ):
            raise ValueError(
                "--merge-user-visible-pairs requires anchor_history, 24 FPS, "
                "user target 121, idle target 49, and 4+3 causal geometry"
            )
    causal_blocks = compute_streaming_av_blocks(
        latent_frames,
        num_frame_per_block=regular,
        num_frame_per_block_first=first,
        video_fps=args.fps,
    )
    total_blocks = len(causal_blocks)
    visible_continuation_blocks = continuation_block_count(args.num_frames, regular)
    idle_latent_frames = 1 + (args.idle_num_frames - 1) // 8
    idle_blocks = compute_streaming_av_blocks(
        idle_latent_frames,
        num_frame_per_block=regular,
        num_frame_per_block_first=first,
        video_fps=args.fps,
    )
    idle_continuation_blocks = continuation_block_count(args.idle_num_frames, regular)
    if total_blocks < 2:
        raise ValueError("pseudo-infinite segments require at least one overlap and one new block")
    audio_frames = int(round(args.num_frames / args.fps * 25.0))
    aligned_audio_frames = compute_streaming_aligned_audio_frames(
        latent_frames,
        num_frame_per_block=regular,
        num_frame_per_block_first=first,
        video_fps=args.fps,
    )
    if audio_frames != aligned_audio_frames:
        raise ValueError(
            "native FPS/audio causal alignment mismatch: "
            f"shape calculation gives {audio_frames} audio latents but the "
            f"{first}/{regular} block layout gives {aligned_audio_frames}"
        )
    idle_audio_frames = int(round(args.idle_num_frames / args.fps * 25.0))
    idle_aligned_audio_frames = compute_streaming_aligned_audio_frames(
        idle_latent_frames,
        num_frame_per_block=regular,
        num_frame_per_block_first=first,
        video_fps=args.fps,
    )
    if idle_audio_frames != idle_aligned_audio_frames:
        raise ValueError(
            "native FPS/idle audio causal alignment mismatch: "
            f"shape calculation gives {idle_audio_frames} audio latents but the "
            f"{first}/{regular} block layout gives {idle_aligned_audio_frames}"
        )
    if not 1 <= args.session_cache_size <= 16:
        raise ValueError("--session-cache-size must be between 1 and 16")
    if not 1 <= args.max_buffered_blocks <= 32:
        raise ValueError("--max-buffered-blocks must be between 1 and 32")
    idle_prompts = tuple(args.idle_prompt or DEFAULT_IDLE_PROMPTS)
    if not all(prompt.strip() for prompt in idle_prompts):
        raise ValueError("idle prompts cannot be empty")
    if args.prompt_cache_size < len(set(idle_prompts)):
        raise ValueError("--prompt-cache-size must fit all distinct idle prompts")

    spawn_context = mp.get_context("spawn")
    controllers: list[MGPUController] = []
    vae_queues: list[object] = []
    try:
        if args.worker_layout == "split4":
            # Each fleet gets an independent four-rank process group.  This is
            # the key isolation boundary: the rear Gemma collectives can never
            # be ordered against front DiT+VAE collectives.
            front_vae_queue = spawn_context.Queue()
            vae_queues.append(front_vae_queue)
            visible_tokens = [
                token.strip()
                for token in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
                if token.strip()
            ]
            if len(visible_tokens) != 8:
                raise RuntimeError(
                    f"split4 requires exactly eight visible device tokens; got {visible_tokens}"
                )
            gemma_controller = MGPUController(
                DistributedGemmaRunner,
                # Gemma children see only the physical back half, remapped to
                # local logical cuda:0..3. This also constrains Accelerate's
                # device_map="auto" to GPUs 4-7.
                devices=(0, 1, 2, 3),
            )
            with _temporary_cuda_visibility(visible_tokens[4:8]):
                gemma_controller.start(
                    timeout=timedelta(minutes=args.startup_timeout_minutes),
                    base_checkpoint=args.base_checkpoint,
                    gemma_path=args.gemma_path,
                    fp32=args.fp32,
                    prompt_cache_size=args.prompt_cache_size,
                    gemma_compact_multiple=args.gemma_compact_multiple,
                    idle_prompts=list(idle_prompts),
                    dialogue_model_path=args.dialogue_model_path,
                    dialogue_enabled=dialogue_enabled,
                    dialogue_max_chars=args.dialogue_max_chars,
                    dialogue_max_new_tokens=args.dialogue_max_new_tokens,
                    dialogue_history_turns=args.dialogue_history_turns,
                )
            controllers.append(gemma_controller)

            front_controller = MGPUController(
                DistributedCausalRunner,
                devices=(0, 1, 2, 3),
            )
            front_controller.start(
                timeout=timedelta(minutes=args.startup_timeout_minutes),
                base_checkpoint=args.base_checkpoint,
                generator_checkpoint=args.generator_ckpt,
                gemma_path=args.gemma_path,
                vae_queue=front_vae_queue,
                vae_epoch_barrier=spawn_context.Barrier(4),
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                idle_num_frames=args.idle_num_frames,
                fps=args.fps,
                denoising_step_list=args.denoising_step_list,
                num_inference_steps=args.num_inference_steps,
                num_frame_per_block=args.num_frame_per_block,
                num_frame_per_block_first=args.num_frame_per_block_first,
                context_noise=args.context_noise,
                skip_terminal_context_refresh=args.skip_terminal_context_refresh,
                skip_history_prefix_decode=args.skip_history_prefix_decode,
                concurrent_av_decode=args.concurrent_av_decode,
                terminal_batch_decode=args.terminal_batch_decode,
                merge_idle_visible_blocks=args.merge_idle_visible_blocks,
                merge_user_visible_pairs=args.merge_user_visible_pairs,
                prime_next_kv_layout=args.prime_next_kv_layout,
                kv_layout_pool=args.kv_layout_pool,
                anchor_kv_cache_size=args.anchor_kv_cache_size,
                num_train_timestep=args.num_train_timestep,
                use_ema=args.use_ema,
                fp32=args.fp32,
                disable_causal_mask=args.disable_causal_mask,
                enable_causal_log_rescale=args.enable_causal_log_rescale,
                sp_max_tokens=args.sp_max_tokens,
                parallel_mode=args.parallel_mode,
                a2a_num_sms=args.a2a_num_sms,
                attention_backend=args.attention_backend,
                attention_fallback=args.attention_fallback,
                generator_quantization=args.generator_quantization,
                prompt_cache_size=args.prompt_cache_size,
                image_cache_size=args.image_cache_size,
                gemma_compact_multiple=args.gemma_compact_multiple,
                preflight_overlap=False,
                idle_prompts=list(idle_prompts),
                session_cache_size=args.session_cache_size,
                continuation_mode=args.continuation_mode,
                dialogue_model_path=args.dialogue_model_path,
                dialogue_enabled=False,
                dialogue_max_chars=args.dialogue_max_chars,
                dialogue_max_new_tokens=args.dialogue_max_new_tokens,
                dialogue_history_turns=args.dialogue_history_turns,
                external_conditioning=True,
            )
            controllers.append(front_controller)
            backend = SplitGemmaConditionedStreamingBackend(
                front_controller,
                gemma_controller,
                fps=args.fps,
                seed=args.seed,
                total_blocks=total_blocks,
                continuation_blocks=visible_continuation_blocks,
                idle_continuation_blocks=idle_continuation_blocks,
                user_command_frames=args.num_frames,
                idle_command_frames=args.idle_num_frames,
                prompt_cache_size=args.prompt_cache_size,
                image_cache_size=args.image_cache_size,
                gemma_compact_multiple=args.gemma_compact_multiple,
                idle_prompts=idle_prompts,
                continuation_mode=args.continuation_mode,
                dialogue_enabled=dialogue_enabled,
                dialogue_model_name=str(dialogue_metadata["name"]),
                dialogue_max_chars=args.dialogue_max_chars,
            )
        else:
            vae_queue = spawn_context.Queue()
            vae_queues.append(vae_queue)
            # Keep VAE queue epochs aligned without issuing a second family of
            # NCCL collectives concurrently with transformer TP collectives.
            vae_epoch_barrier = spawn_context.Barrier(args.num_gpus)
            controller = MGPUController(
                DistributedCausalRunner,
                num_gpus=args.num_gpus,
            )
            controller.start(
                timeout=timedelta(minutes=args.startup_timeout_minutes),
                base_checkpoint=args.base_checkpoint,
                generator_checkpoint=args.generator_ckpt,
                gemma_path=args.gemma_path,
                vae_queue=vae_queue,
                vae_epoch_barrier=vae_epoch_barrier,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                idle_num_frames=args.idle_num_frames,
                fps=args.fps,
                denoising_step_list=args.denoising_step_list,
                num_inference_steps=args.num_inference_steps,
                num_frame_per_block=args.num_frame_per_block,
                num_frame_per_block_first=args.num_frame_per_block_first,
                context_noise=args.context_noise,
                skip_terminal_context_refresh=args.skip_terminal_context_refresh,
                skip_history_prefix_decode=args.skip_history_prefix_decode,
                concurrent_av_decode=args.concurrent_av_decode,
                terminal_batch_decode=args.terminal_batch_decode,
                merge_idle_visible_blocks=args.merge_idle_visible_blocks,
                merge_user_visible_pairs=args.merge_user_visible_pairs,
                prime_next_kv_layout=args.prime_next_kv_layout,
                kv_layout_pool=args.kv_layout_pool,
                anchor_kv_cache_size=args.anchor_kv_cache_size,
                num_train_timestep=args.num_train_timestep,
                use_ema=args.use_ema,
                fp32=args.fp32,
                disable_causal_mask=args.disable_causal_mask,
                enable_causal_log_rescale=args.enable_causal_log_rescale,
                sp_max_tokens=args.sp_max_tokens,
                parallel_mode=args.parallel_mode,
                a2a_num_sms=args.a2a_num_sms,
                attention_backend=args.attention_backend,
                attention_fallback=args.attention_fallback,
                generator_quantization=args.generator_quantization,
                prompt_cache_size=args.prompt_cache_size,
                image_cache_size=args.image_cache_size,
                gemma_compact_multiple=args.gemma_compact_multiple,
                preflight_overlap=not args.disable_preflight_overlap,
                idle_prompts=list(idle_prompts),
                session_cache_size=args.session_cache_size,
                continuation_mode=args.continuation_mode,
                dialogue_model_path=args.dialogue_model_path,
                dialogue_enabled=dialogue_enabled,
                dialogue_max_chars=args.dialogue_max_chars,
                dialogue_max_new_tokens=args.dialogue_max_new_tokens,
                dialogue_history_turns=args.dialogue_history_turns,
            )
            controllers.append(controller)
            backend = DistributedStreamingBackend(
                controller,
                fps=args.fps,
                seed=args.seed,
                total_blocks=total_blocks,
                continuation_blocks=visible_continuation_blocks,
                idle_continuation_blocks=idle_continuation_blocks,
                user_command_frames=args.num_frames,
                idle_command_frames=args.idle_num_frames,
                prompt_cache_size=args.prompt_cache_size,
                image_cache_size=args.image_cache_size,
                gemma_compact_multiple=args.gemma_compact_multiple,
                preflight_overlap=not args.disable_preflight_overlap,
                idle_prompts=idle_prompts,
                continuation_mode=args.continuation_mode,
                dialogue_enabled=dialogue_enabled,
                dialogue_model_name=str(dialogue_metadata["name"]),
                dialogue_max_chars=args.dialogue_max_chars,
            )

        print(
            "[init] native_frame_rate "
            f"fps={args.fps:g} user_frames={args.num_frames} "
            f"user_latents={latent_frames}/{audio_frames} "
            f"idle_frames={args.idle_num_frames} "
            f"idle_latents={idle_latent_frames}/{idle_audio_frames} "
            f"blocks={first}/{regular} user_blocks={total_blocks}/"
            f"{visible_continuation_blocks} idle_blocks={len(idle_blocks)}/"
            f"{idle_continuation_blocks} dialogue={int(dialogue_enabled)} "
            f"merge_idle_visible_blocks={int(args.merge_idle_visible_blocks)} "
            f"merge_user_visible_pairs={int(args.merge_user_visible_pairs)} "
            f"dialogue_model={dialogue_metadata['name']} "
            f"dialogue_max_chars={args.dialogue_max_chars} thinking=0",
            flush=True,
        )
        engine = GenerationEngine(
            backend,
            startup_buffer_seconds=args.startup_buffer_seconds,
            max_buffered_blocks=args.max_buffered_blocks,
            idle_prompts=idle_prompts,
        )
        serve(engine, args.host, args.port)
    finally:
        for active_controller in reversed(controllers):
            active_controller.shutdown(graceful_timeout=10.0)
        for active_queue in vae_queues:
            active_queue.close()


if __name__ == "__main__":
    main()
