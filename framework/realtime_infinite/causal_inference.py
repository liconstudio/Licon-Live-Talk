"""Shared utilities for the causal Licon Live Talk inference path."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ltx_core.components.schedulers import LTX2Scheduler


def load_checkpoint_state_dict(path: str, prefer_ema: bool = False) -> dict[str, torch.Tensor]:
    checkpoint_path = Path(path)
    if checkpoint_path.is_dir():
        index_files = sorted(checkpoint_path.glob("*.safetensors.index.json"))
        if index_files:
            return load_checkpoint_state_dict(str(index_files[0]), prefer_ema=prefer_ema)
        shard_files = sorted(checkpoint_path.glob("*.safetensors"))
        if shard_files:
            return load_safetensors_shards(shard_files)
        raise FileNotFoundError(f"No safetensors checkpoint shards found in {checkpoint_path}")

    if path.endswith(".safetensors.index.json"):
        with checkpoint_path.open("r", encoding="utf-8") as handle:
            index = json.load(handle)
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        return load_safetensors_shards([checkpoint_path.parent / name for name in shard_names])

    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if prefer_ema and isinstance(checkpoint, dict) and "generator_ema" in checkpoint:
        return checkpoint["generator_ema"]
    for key in ("generator", "model", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    return checkpoint


def load_safetensors_shards(paths: list[Path]) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state_dict: dict[str, torch.Tensor] = {}
    for path in paths:
        state_dict.update(load_file(str(path)))
    return state_dict


def remap_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if any("_fsdp_wrapped_module." in key for key in state_dict):
        state_dict = {
            key.replace("_fsdp_wrapped_module.", ""): value
            for key, value in state_dict.items()
        }

    non_transformer_prefixes = (
        "vae.", "audio_vae.", "vocoder.", "model.vae.",
        "model.audio_vae.", "model.vocoder.",
    )
    connector_prefixes = (
        "model.audio_embeddings_connector.",
        "model.video_embeddings_connector.",
    )
    if any(key.startswith("model.diffusion_model.") for key in state_dict):
        remapped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if not key.startswith("model.diffusion_model."):
                continue
            new_key = "model." + key[len("model.diffusion_model."):]
            if not any(new_key.startswith(prefix) for prefix in connector_prefixes):
                remapped[new_key] = value
        return remapped

    first_key = next(iter(state_dict))
    if first_key.startswith("model.velocity_model."):
        return {
            "model." + key[len("model.velocity_model."):]: value
            for key, value in state_dict.items()
            if key.startswith("model.velocity_model.")
        }
    if first_key.startswith("model."):
        return {
            key: value for key, value in state_dict.items()
            if not any(key.startswith(prefix) for prefix in non_transformer_prefixes)
        }
    return {
        "model." + key: value for key, value in state_dict.items()
        if not any(key.startswith(prefix) for prefix in non_transformer_prefixes)
    }


def add_noise(original: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    if sigma.dim() == 1:
        sigma = sigma.reshape(-1, *[1] * (original.dim() - 1))
    elif sigma.dim() == 2:
        sigma = sigma.reshape(*sigma.shape, *[1] * (original.dim() - 2))
    sigma = sigma.to(dtype=original.dtype)
    return ((1 - sigma) * original + sigma * noise).to(dtype=original.dtype)


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def denoising_sigmas(
    denoising_step_list: list[int],
    num_inference_steps: int,
    device: torch.device,
) -> torch.Tensor:
    full_sigmas = LTX2Scheduler().execute(steps=num_inference_steps)
    selected = []
    for timestep in denoising_step_list:
        target_sigma = float(timestep) / 1000.0
        idx = (full_sigmas - target_sigma).abs().argmin().item()
        selected.append(full_sigmas[idx])
    return torch.stack(selected).to(device)


def compute_latent_shapes(
    num_frames: int,
    height: int,
    width: int,
    fps: float = 24.0,
    batch_size: int = 1,
) -> tuple[list[int], list[int]]:
    if (num_frames - 1) % 8 != 0:
        raise ValueError(f"num_frames must be 1 + 8*k, got {num_frames}")
    latent_frames = 1 + (num_frames - 1) // 8
    latent_h = height // 32
    latent_w = width // 32
    audio_frames = round((float(num_frames) / float(fps)) * 25.0)
    return (
        [batch_size, latent_frames, 128, latent_h, latent_w],
        [batch_size, audio_frames, 128],
    )
