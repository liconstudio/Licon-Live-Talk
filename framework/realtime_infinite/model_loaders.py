"""Model builders used by the Licon Live Talk inference server."""

from __future__ import annotations

import torch

from ltx_core.loader.registry import DummyRegistry, Registry
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
from ltx_core.model.audio_vae import (
    AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
    VOCODER_COMFY_KEYS_FILTER,
    AudioDecoderConfigurator,
    VocoderConfigurator,
)
from ltx_core.model.transformer import (
    LTXV_MODEL_COMFY_RENAMING_MAP,
    LTXModelConfigurator,
    X0Model,
)
from ltx_core.model.video_vae import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    VAE_ENCODER_COMFY_KEYS_FILTER,
    VideoDecoderConfigurator,
    VideoEncoderConfigurator,
)
from ltx_core.text_encoders.gemma import (
    EMBEDDINGS_PROCESSOR_KEY_OPS,
    GEMMA_LLM_KEY_OPS,
    GEMMA_MODEL_OPS,
    EmbeddingsProcessorConfigurator,
    GemmaTextEncoderConfigurator,
    module_ops_from_gemma_root,
)
from ltx_core.utils import find_matching_file


def _registry(registry: Registry | None) -> Registry:
    return registry if registry is not None else DummyRegistry()


def _build_device(registry: Registry, device: torch.device) -> torch.device:
    # With a real weight registry, build on CPU then move to the target device.
    if isinstance(registry, DummyRegistry):
        return device
    return torch.device("cpu")


def load_x0_transformer(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    registry: Registry | None = None,
) -> X0Model:
    """Build the LTX transformer wrapped as ``X0Model``."""
    reg = _registry(registry)
    builder = Builder(
        model_path=checkpoint_path,
        model_class_configurator=LTXModelConfigurator,
        model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
        registry=reg,
    )
    build_device = _build_device(reg, device)
    return X0Model(builder.build(device=build_device, dtype=dtype)).to(device=device, dtype=dtype).eval()


def load_gemma_text_stack(
    checkpoint_path: str,
    gemma_root_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    registry: Registry | None = None,
):
    """Build Gemma LLM + embeddings processor (LTX-2.3 two-stage text path)."""
    reg = _registry(registry)
    build_device = _build_device(reg, device)

    module_ops = module_ops_from_gemma_root(gemma_root_path)
    model_folder = find_matching_file(gemma_root_path, "model*.safetensors").parent
    weight_paths = [str(p) for p in model_folder.rglob("*.safetensors")]

    text_encoder = (
        Builder(
            model_path=tuple(weight_paths),
            model_class_configurator=GemmaTextEncoderConfigurator,
            model_sd_ops=GEMMA_LLM_KEY_OPS,
            registry=reg,
            module_ops=(GEMMA_MODEL_OPS, *module_ops),
        )
        .build(device=build_device, dtype=dtype)
        .to(device=device, dtype=dtype)
        .eval()
    )

    embeddings_processor = (
        Builder(
            model_path=checkpoint_path,
            model_class_configurator=EmbeddingsProcessorConfigurator,
            model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS,
            registry=reg,
        )
        .build(device=build_device, dtype=dtype)
        .to(device=device, dtype=dtype)
        .eval()
    )
    return text_encoder, embeddings_processor


def load_video_vae_parts(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    registry: Registry | None = None,
    *,
    load_encoder: bool = True,
    load_decoder: bool = True,
):
    """Build video VAE encoder and/or decoder."""
    reg = _registry(registry)
    build_device = _build_device(reg, device)
    encoder = None
    decoder = None

    if load_encoder:
        encoder = (
            Builder(
                model_path=checkpoint_path,
                model_class_configurator=VideoEncoderConfigurator,
                model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
                registry=reg,
            )
            .build(device=build_device, dtype=dtype)
            .to(device=device, dtype=dtype)
            .eval()
        )
    if load_decoder:
        decoder = (
            Builder(
                model_path=checkpoint_path,
                model_class_configurator=VideoDecoderConfigurator,
                model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
                registry=reg,
            )
            .build(device=build_device, dtype=dtype)
            .to(device=device, dtype=dtype)
            .eval()
        )
    return encoder, decoder


def load_audio_vae_parts(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    registry: Registry | None = None,
):
    """Build audio decoder + vocoder."""
    reg = _registry(registry)
    build_device = _build_device(reg, device)

    audio_decoder = (
        Builder(
            model_path=checkpoint_path,
            model_class_configurator=AudioDecoderConfigurator,
            model_sd_ops=AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
            registry=reg,
        )
        .build(device=build_device, dtype=dtype)
        .to(device=device, dtype=dtype)
        .eval()
    )
    vocoder = (
        Builder(
            model_path=checkpoint_path,
            model_class_configurator=VocoderConfigurator,
            model_sd_ops=VOCODER_COMFY_KEYS_FILTER,
            registry=reg,
        )
        .build(device=build_device, dtype=dtype)
        .to(device=device, dtype=dtype)
        .eval()
    )
    return audio_decoder, vocoder
