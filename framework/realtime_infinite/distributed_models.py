from __future__ import annotations

import math
import time
import traceback
from collections import OrderedDict
from fnmatch import fnmatch
from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing import Queue

from ltx_causal.attention.inference_backends import configure_attention_backend
from ltx_causal.transformer.causal_model import CausalLTXModel, CausalLTXModelConfig
from ltx_causal.wrapper import CausalLTX2DiffusionWrapper
from ltx_core.loader.registry import DummyRegistry, StateDictRegistry
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
from ltx_core.multigpu.vae.distributed_decoder import DistributedVideoDecoder
from ltx_core.text_encoders.gemma import EMBEDDINGS_PROCESSOR_KEY_OPS, EmbeddingsProcessorConfigurator
from ltx_core.text_encoders.gemma.embeddings_processor import convert_to_additive_mask
from ltx_core.tiling import DimensionTilingConfig, TileCountConfig
from realtime_infinite.checkpoint_config import load_transformer_config
from realtime_infinite.model_loaders import load_audio_vae_parts, load_video_vae_parts
from realtime_infinite.vae_wrappers import AudioVAEWrapper, VideoVAEWrapper
from ltx_pipelines.multigpu.gemma_builders import AccelerateGemmaBuilder
from realtime_infinite.causal_inference import (
    load_checkpoint_state_dict,
    remap_state_dict_keys,
)

from .distributed_sp import (
    CausalSequenceParallel,
    broadcast_module_,
    enable_causal_sequence_parallel,
    parallel_layout,
)
from .distributed_tp import parallelize_causal_generator


def _rank0_load_error(
    error: BaseException | None,
    *,
    group: dist.ProcessGroup,
    device: torch.device,
) -> None:
    src = dist.get_global_rank(group, 0)
    payload: list[str | None] = [
        None if error is None else "".join(traceback.format_exception(error))
    ]
    dist.broadcast_object_list(payload, src=src, group=group, device=device)
    if payload[0] is not None:
        raise RuntimeError(f"rank-0 model loading failed:\n{payload[0]}")


def _compact_padded_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    padding_side: str,
    multiple: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Remove fully masked Gemma positions while preserving absolute RoPE positions.

    LTX conditions are still restored to the checkpoint's full sequence length
    before the learned connectors. Only the expensive 12B Gemma backbone sees
    the compact sequence.
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("Gemma input ids and attention mask must have matching [B,S] shapes")
    if multiple <= 0:
        raise ValueError("Gemma compact multiple must be positive")
    full_length = int(input_ids.shape[1])
    if full_length <= 0:
        raise ValueError("Gemma sequence length must be positive")

    binary_mask = attention_mask.bool()
    valid_lengths = binary_mask.sum(dim=1)
    if bool((valid_lengths <= 0).any()):
        raise ValueError("Gemma prompt produced no valid tokens")
    max_valid = int(valid_lengths.max().item())
    compact_length = min(full_length, math.ceil(max_valid / multiple) * multiple)

    positions = torch.arange(full_length, device=attention_mask.device).unsqueeze(0)
    if padding_side == "left":
        expected = positions >= (full_length - valid_lengths).unsqueeze(1)
        start = full_length - compact_length
    elif padding_side == "right":
        expected = positions < valid_lengths.unsqueeze(1)
        start = 0
    else:
        raise ValueError(f"unsupported Gemma padding side: {padding_side!r}")

    # Weighted or non-contiguous masks are unusual, but falling back to the
    # original full sequence is safer than changing their semantics.
    if not torch.equal(binary_mask, expected):
        compact_length = full_length
        start = 0

    stop = start + compact_length
    compact_ids = input_ids[:, start:stop].contiguous()
    compact_mask = attention_mask[:, start:stop].contiguous()
    position_ids = torch.arange(start, stop, dtype=torch.long, device=input_ids.device).unsqueeze(0)
    return compact_ids, compact_mask, position_ids, start, full_length


def _restore_sequence(features: torch.Tensor, *, start: int, full_length: int) -> torch.Tensor:
    """Restore compact per-token features to the original padded sequence."""
    if features.ndim != 3:
        raise ValueError(f"expected [B,S,D] features, got {tuple(features.shape)}")
    compact_length = int(features.shape[1])
    if start == 0 and compact_length == full_length:
        return features
    if start < 0 or start + compact_length > full_length:
        raise ValueError("compact feature placement exceeds the full sequence")
    restored = features.new_zeros((features.shape[0], full_length, features.shape[2]))
    restored[:, start : start + compact_length].copy_(features)
    return restored


class RealtimeDistributedGemmaEncoder(torch.nn.Module):
    """Compact Gemma inference followed by one final-conditioning broadcast.

    The official Accelerate builder still owns the Gemma model and its device
    map. Only rank 0 runs the LTX embeddings processor; workers receive the much
    smaller final video/audio contexts instead of every Gemma hidden layer.
    """

    _OUTPUT_NAMES = ("video_context", "audio_context", "attention_mask")

    def __init__(
        self,
        *,
        accelerate_wrapper: torch.nn.Module,
        embeddings_processor: torch.nn.Module | None,
        group: dist.ProcessGroup,
        device: torch.device,
        dtype: torch.dtype,
        cache_size: int,
        compact_multiple: int,
    ) -> None:
        super().__init__()
        self.accelerate_wrapper = accelerate_wrapper
        self.embeddings_processor = embeddings_processor
        self.group = group
        self.device = device
        self.dtype = dtype
        self.rank = dist.get_rank(group)
        self.src_global_rank = dist.get_global_rank(group, 0)
        self.is_source = self.rank == 0
        self.cache_size = int(cache_size)
        self.compact_multiple = int(compact_multiple)
        self._cache: OrderedDict[tuple[tuple[str, ...], str], dict[str, torch.Tensor]] = OrderedDict()
        self._cache_hit_flag = torch.zeros(1, device=device, dtype=torch.int32)
        self.last_profile: dict[str, Any] = {
            "cache_hit": False,
            "gemma_tokens": 0,
            "full_tokens": 0,
        }

    def _cache_get(self, key: tuple[tuple[str, ...], str]) -> dict[str, torch.Tensor] | None:
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    def _cache_put(self, key: tuple[tuple[str, ...], str], value: dict[str, torch.Tensor]) -> None:
        if self.cache_size <= 0:
            return
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _source_encode(
        self,
        prompts: list[str],
        padding_side: str,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        raw_encoder = getattr(self.accelerate_wrapper, "_encoder", None)
        if raw_encoder is None or self.embeddings_processor is None:
            raise RuntimeError("rank 0 Gemma encoder or embeddings processor is unavailable")

        tokenizer = raw_encoder.tokenizer.tokenizer
        actual_padding_side = str(getattr(tokenizer.padding_side, "value", tokenizer.padding_side))
        encoded = tokenizer(
            [prompt.strip() for prompt in prompts],
            padding="max_length",
            max_length=int(raw_encoder.tokenizer.max_length),
            truncation=True,
            return_tensors="pt",
        )
        input_ids, attention_mask, position_ids, start, full_length = _compact_padded_tokens(
            encoded.input_ids,
            encoded.attention_mask,
            padding_side=actual_padding_side,
            multiple=self.compact_multiple,
        )
        model_device = raw_encoder.model.device
        input_ids = input_ids.to(device=model_device, non_blocking=True)
        compact_mask = attention_mask.to(device=model_device, non_blocking=True)
        position_ids = position_ids.to(device=model_device, non_blocking=True)
        full_mask = encoded.attention_mask.to(device=self.device, non_blocking=True)

        outputs = raw_encoder.model.model(
            input_ids=input_ids,
            attention_mask=compact_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Gemma did not return hidden states")
        del outputs
        hidden_states = tuple(
            hidden.to(device=self.device, dtype=self.dtype, non_blocking=True)
            for hidden in hidden_states
        )
        compact_mask = compact_mask.to(device=self.device, non_blocking=True)

        processor = self.embeddings_processor
        video_features, audio_features = processor.feature_extractor(
            hidden_states,
            compact_mask,
            padding_side,
        )
        video_features = _restore_sequence(video_features, start=start, full_length=full_length)
        if audio_features is not None:
            audio_features = _restore_sequence(audio_features, start=start, full_length=full_length)
        additive_mask = convert_to_additive_mask(full_mask, video_features.dtype)
        video_context, audio_context, final_mask = processor.create_embeddings(
            video_features,
            audio_features,
            additive_mask,
        )
        if audio_context is None:
            raise RuntimeError("LTX-2.3 AV conditioning produced no audio context")
        result = {
            "video_context": video_context.contiguous(),
            "audio_context": audio_context.contiguous(),
            "attention_mask": final_mask.contiguous(),
        }
        return result, {
            "cache_hit": False,
            "gemma_tokens": int(input_ids.shape[1]),
            "full_tokens": full_length,
        }

    @torch.inference_mode()
    def forward(
        self,
        text_prompts: list[str],
        padding_side: str = "left",
    ) -> dict[str, torch.Tensor]:
        if not text_prompts:
            raise ValueError("at least one prompt is required")
        key = (tuple(prompt.strip() for prompt in text_prompts), padding_side)
        cached = self._cache_get(key)

        if self.cache_size > 0:
            self._cache_hit_flag.fill_(1 if cached is not None else 0)
            dist.all_reduce(self._cache_hit_flag, op=dist.ReduceOp.MIN, group=self.group)
            if int(self._cache_hit_flag.item()) == 1:
                self.last_profile = {
                    "cache_hit": True,
                    "gemma_tokens": 0,
                    "full_tokens": int(cached["attention_mask"].shape[1]),
                }
                return cached

        result: dict[str, torch.Tensor] | None = cached if self.is_source else None
        profile: dict[str, Any] = {
            "cache_hit": cached is not None,
            "gemma_tokens": 0,
            "full_tokens": 0,
        }
        error: BaseException | None = None
        if self.is_source and result is None:
            try:
                result, profile = self._source_encode(text_prompts, padding_side)
            except BaseException as exc:
                error = exc

        control: list[dict[str, Any] | None] = [None]
        if self.is_source:
            tensor_meta = None
            if result is not None:
                tensor_meta = [
                    (name, tuple(result[name].shape), str(result[name].dtype).removeprefix("torch."))
                    for name in self._OUTPUT_NAMES
                ]
            control[0] = {
                "error": None if error is None else "".join(traceback.format_exception(error)),
                "tensor_meta": tensor_meta,
                "profile": profile,
            }
        dist.broadcast_object_list(
            control,
            src=self.src_global_rank,
            group=self.group,
            device=self.device,
        )
        info = control[0]
        if info is None:
            raise RuntimeError("Gemma source rank returned no control payload")
        if info["error"] is not None:
            raise RuntimeError(f"Gemma conditioning failed:\n{info['error']}")
        if info["tensor_meta"] is None:
            raise RuntimeError("Gemma source rank returned no tensor metadata")

        if not self.is_source:
            result = {
                name: torch.empty(shape, device=self.device, dtype=getattr(torch, dtype_name))
                for name, shape, dtype_name in info["tensor_meta"]
            }
        if result is None:
            raise RuntimeError("Gemma source rank produced no conditioning tensors")
        for name in self._OUTPUT_NAMES:
            dist.broadcast(result[name], src=self.src_global_rank, group=self.group)

        self.last_profile = dict(info["profile"])
        self._cache_put(key, result)
        return result

    def warmup(self) -> None:
        result = self.forward(["warmup"])
        torch.cuda.synchronize(self.device)
        del result
        self.clear_cache()


def _load_generator_weights_rank0(
    generator: CausalLTX2DiffusionWrapper,
    *,
    base_checkpoint: str,
    generator_checkpoint: str,
    use_ema: bool,
) -> None:
    base_sd = remap_state_dict_keys(load_checkpoint_state_dict(base_checkpoint))
    missing, unexpected = generator.load_state_dict(base_sd, strict=False)
    del base_sd
    real_missing = [
        key
        for key in missing
        if "mask_builder" not in key
        and "causal_gate" not in key
        and "audio_sink_tokens" not in key
    ]
    if real_missing or unexpected:
        print(
            f"[init] base load missing={len(real_missing)} unexpected={len(unexpected)}",
            flush=True,
        )

    generator_sd = remap_state_dict_keys(
        load_checkpoint_state_dict(generator_checkpoint, prefer_ema=use_ema)
    )
    missing, unexpected = generator.load_state_dict(generator_sd, strict=False)
    del generator_sd
    real_missing = [key for key in missing if "mask_builder" not in key]
    if real_missing or unexpected:
        print(
            f"[init] generator load missing={len(real_missing)} unexpected={len(unexpected)}",
            flush=True,
        )


def _quantize_causal_transformer_fp8(model: CausalLTXModel) -> tuple[int, int, int]:
    """Convert supported DiT transformer linears to Hopper blockwise FP8.

    The compiled SM90 GEMM has static specializations for 2048/4096/8192/16384
    input and output dimensions. Gate logits are only 32-wide and stay BF16.
    Keeping embedding/output projections outside ``transformer_blocks`` in BF16
    also matches LTX's upstream blockwise quantization policy.
    """
    from ltx_kernels.blockwise.linear import BlockwiseFP8Linear

    supported_dims = {2048, 4096, 8192, 16384}
    converted_layers = 0
    converted_parameters = 0

    def convert_children(parent: torch.nn.Module, prefix: str) -> None:
        nonlocal converted_layers, converted_parameters
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, torch.nn.Linear):
                if "to_gate_logits" in full_name:
                    continue
                if (
                    child.in_features not in supported_dims
                    or child.out_features not in supported_dims
                ):
                    continue
                replacement = BlockwiseFP8Linear.from_linear(
                    child,
                    transform_weights=True,
                )
                setattr(parent, child_name, replacement)
                converted_layers += 1
                converted_parameters += child.in_features * child.out_features
                del child
                continue
            convert_children(child, full_name)

    convert_children(model.transformer_blocks, "transformer_blocks")
    if converted_layers == 0:
        raise RuntimeError("FP8 conversion found no supported transformer linear layers")
    fused_blocks = 0
    for block in model.transformer_blocks:
        enable_fused_ops = getattr(block, "enable_fp8_fused_ops", None)
        if enable_fused_ops is None:
            raise RuntimeError(
                "causal transformer block does not expose FP8 fused activation ops"
            )
        enable_fused_ops()
        fused_blocks += 1
    return converted_layers, converted_parameters, fused_blocks


# Quantization module patterns used by optional runtime backends.
_QUANTO_EXCLUDE_PATTERNS = (
    "patchify_proj",
    "audio_patchify_proj",
    "proj_out",
    "audio_proj_out",
    "*adaln*",
    "time_proj",
    "timestep_embedder*",
    "caption_projection*",
    "audio_caption_projection*",
    "*norm*",
)


def _quantize_causal_transformer_int8_quanto(
    model: CausalLTXModel,
) -> tuple[int, int]:
    """Apply the official LTX ``int8-quanto`` weight-only policy.

    LTX Trainer calls ``quantize_model(..., precision="int8-quanto")`` with
    ``quantize_activations=False``. Preserve that behavior exactly here:
    linear weights are frozen as per-output-channel QINT8 tensors while model
    activations remain BF16. The whole-model traversal keeps exclusion globs
    matched against their full causal-model paths.
    """
    try:
        from optimum.quanto import freeze, qint8, quantize
        from optimum.quanto.nn import QLinear
    except ImportError as exc:
        raise RuntimeError(
            "int8-quanto requires optimum-quanto==0.2.7 in the realtime environment"
        ) from exc

    eligible_parameters = 0
    eligible_layers = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(fnmatch(name, pattern) for pattern in _QUANTO_EXCLUDE_PATTERNS):
            continue
        eligible_layers += 1
        eligible_parameters += module.weight.numel()

    quantize(
        model,
        weights=qint8,
        activations=None,
        exclude=list(_QUANTO_EXCLUDE_PATTERNS),
    )
    freeze(model)

    converted = [module for module in model.modules() if isinstance(module, QLinear)]
    converted_parameters = sum(module.weight.numel() for module in converted)
    if len(converted) != eligible_layers or converted_parameters != eligible_parameters:
        raise RuntimeError(
            "Quanto INT8 conversion did not match the official eligibility policy: "
            f"expected {eligible_layers} layers/{eligible_parameters:,} parameters, "
            f"converted {len(converted)} layers/{converted_parameters:,} parameters"
        )
    return len(converted), converted_parameters


def build_sp_generator(
    *,
    base_checkpoint: str,
    generator_checkpoint: str,
    device: torch.device,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
    height: int,
    width: int,
    fps: float,
    num_frame_per_block: int,
    num_frame_per_block_first: int,
    disable_causal_mask: bool,
    enable_causal_log_rescale: bool,
    use_ema: bool,
    sp_max_tokens: int,
    parallel_mode: str = "sp",
    a2a_num_sms: int | None = None,
    kv_layout_pool: bool = False,
    attention_backend: str = "sdpa",
    attention_fallback: str = "error",
    generator_quantization: str = "none",
) -> CausalLTX2DiffusionWrapper:
    attention_backend = configure_attention_backend(
        attention_backend,
        device=device,
        fallback_policy=attention_fallback,
    )
    generator_quantization = str(generator_quantization).strip().lower()
    if generator_quantization not in {"none", "fp8-blockwise", "int8-quanto"}:
        raise ValueError(
            "generator_quantization must be 'none', 'fp8-blockwise', or "
            "'int8-quanto'; "
            f"got {generator_quantization!r}"
        )
    if generator_quantization != "none" and dtype != torch.bfloat16:
        raise ValueError("generator quantization requires BF16 activations")

    transformer_config = load_transformer_config(base_checkpoint)
    causal_config = CausalLTXModelConfig.from_transformer_config(
        transformer_config,
        video_fps=float(fps),
        num_frame_per_block=num_frame_per_block,
        num_frame_per_block_first=num_frame_per_block_first,
        video_frame_seqlen=(height // 32) * (width // 32),
        enable_causal_log_rescale=enable_causal_log_rescale,
    )
    # Construct 22B parameters on meta in their final dtype. Building the
    # default FP32 model independently in every worker consumes hundreds of
    # GB of host RAM and performs pointless random initialization before the
    # rank-0 checkpoint broadcast.
    previous_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = CausalLTXModel(causal_config)
    finally:
        torch.set_default_dtype(previous_default_dtype)
    model.to_empty(device=device)
    generator = CausalLTX2DiffusionWrapper(
        model=model,
        video_height=height,
        video_width=width,
        num_frame_per_block=num_frame_per_block,
        num_frame_per_block_first=num_frame_per_block_first,
        video_fps=float(fps),
        disable_causal_mask=disable_causal_mask,
    )

    error: BaseException | None = None
    if dist.get_rank(group) == 0:
        try:
            print(f"[init] loading generator checkpoints on rank 0", flush=True)
            _load_generator_weights_rank0(
                generator,
                base_checkpoint=base_checkpoint,
                generator_checkpoint=generator_checkpoint,
                use_ema=use_ema,
            )
        except BaseException as exc:  # synchronized startup failure
            error = exc
    _rank0_load_error(error, group=group, device=device)
    broadcast_module_(generator, group)
    if generator_quantization == "fp8-blockwise":
        quantize_started = time.perf_counter()
        converted_layers, converted_parameters, fused_blocks = (
            _quantize_causal_transformer_fp8(generator.model)
        )
        torch.cuda.empty_cache()
        dist.barrier(group=group)
        if dist.get_rank(group) == 0:
            print(
                "[init] generator quantization=fp8-blockwise "
                f"layers={converted_layers} parameters={converted_parameters:,} "
                f"fused_blocks={fused_blocks} "
                f"elapsed_s={time.perf_counter() - quantize_started:.3f}",
                flush=True,
            )
    elif generator_quantization == "int8-quanto":
        quantize_started = time.perf_counter()
        converted_layers, converted_parameters = (
            _quantize_causal_transformer_int8_quanto(generator.model)
        )
        torch.cuda.empty_cache()
        dist.barrier(group=group)
        if dist.get_rank(group) == 0:
            print(
                "[init] generator quantization=int8-quanto "
                "activations=bf16 "
                f"layers={converted_layers} parameters={converted_parameters:,} "
                f"elapsed_s={time.perf_counter() - quantize_started:.3f}",
                flush=True,
            )
    generator.requires_grad_(False).eval()
    if parallel_mode == "sp":
        sp_runtime = CausalSequenceParallel(
            group=group,
            num_heads=causal_config.video_heads,
            head_dim=causal_config.video_d_head,
            dtype=dtype,
            max_tokens=sp_max_tokens,
            num_sms=a2a_num_sms,
            kv_layout_pool=kv_layout_pool,
        )
        enable_causal_sequence_parallel(generator.model, sp_runtime)
        generator._realtime_sp_size = dist.get_world_size(group)
    elif parallel_mode == "tp":
        parallelize_causal_generator(generator, group=group)
    else:
        raise ValueError(f"unsupported realtime parallel mode: {parallel_mode!r}")
    if dist.get_rank(group) == 0:
        print(
            f"[init] generator parallel_mode={parallel_mode} "
            f"world_size={dist.get_world_size(group)} a2a_num_sms={a2a_num_sms} "
            f"kv_layout_pool={int(kv_layout_pool)} "
            f"attention_backend={attention_backend} "
            f"attention_fallback={attention_fallback} "
            f"quantization={generator_quantization}",
            flush=True,
        )
    return generator


def build_distributed_text_encoder(
    *,
    checkpoint_path: str,
    gemma_path: str,
    device: torch.device,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
    cache_size: int = 8,
    compact_multiple: int = 64,
) -> RealtimeDistributedGemmaEncoder:
    registry = StateDictRegistry()
    text_encoder = AccelerateGemmaBuilder(
        gemma_root_path=gemma_path,
        gemma_group=group,
        broadcast_group=group,
        registry=registry,
        src_rank=dist.get_global_rank(group, 0),
        dtype=dtype,
    ).build(device=device, dtype=dtype)

    embeddings_processor = None
    error: BaseException | None = None
    if dist.get_rank(group) == 0:
        try:
            embeddings_processor = (
                Builder(
                    model_path=checkpoint_path,
                    model_class_configurator=EmbeddingsProcessorConfigurator,
                    model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS,
                    registry=DummyRegistry(),
                )
                .build(device=device, dtype=dtype)
                .eval()
            )
        except BaseException as exc:
            error = exc
    _rank0_load_error(error, group=group, device=device)
    encoder = RealtimeDistributedGemmaEncoder(
        accelerate_wrapper=text_encoder,
        embeddings_processor=embeddings_processor,
        group=group,
        device=device,
        dtype=dtype,
        cache_size=cache_size,
        compact_multiple=compact_multiple,
    )
    return encoder.requires_grad_(False).eval()


def build_driver_image_encoder(
    *,
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
) -> VideoVAEWrapper | None:
    """Keep the native LTX VAE encoder only on the controller's driver rank."""
    if dist.get_rank(group) != 0:
        return None
    encoder, _ = load_video_vae_parts(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=dtype,
        registry=None,
        load_encoder=True,
        load_decoder=False,
    )
    return VideoVAEWrapper(encoder=encoder, decoder=None, device=device, dtype=dtype).eval()


def build_driver_audio_decoder(
    *,
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
) -> AudioVAEWrapper | None:
    """Load the native LTX Audio VAE and vocoder only on the driver rank."""
    if dist.get_rank(group) != 0:
        return None
    decoder, vocoder = load_audio_vae_parts(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=dtype,
        registry=None,
    )
    return AudioVAEWrapper(
        decoder=decoder,
        vocoder=vocoder,
        device=device,
        dtype=dtype,
    ).eval()


def build_distributed_video_decoder(
    *,
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
    queue: Queue,
    driver_global_rank: int = 0,
) -> DistributedVideoDecoder:
    _, decoder = load_video_vae_parts(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=dtype,
        registry=None,
        load_encoder=False,
        load_decoder=True,
    )
    layout = parallel_layout(dist.get_world_size(group))
    tiling = TileCountConfig(
        # Two latent cells equal the VAE's documented 64-pixel minimum
        # spatial overlap. Four doubled redundant tile decode work and let the
        # low-priority VAE stream stall the next transformer block on H200.
        height=DimensionTilingConfig(num_tiles=layout.vae_height_tiles, overlap=2),
        width=DimensionTilingConfig(num_tiles=layout.vae_width_tiles, overlap=2),
    )
    return DistributedVideoDecoder(
        decoder,
        queue=queue,
        vae_group=group,
        vae_tiling=tiling,
        driver_rank=dist.get_group_rank(group, driver_global_rank),
    ).eval()
