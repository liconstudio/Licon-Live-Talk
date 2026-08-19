"""Pluggable inference-only attention backends for causal LTX.

The causal model always calls attention with ``[B, N, H, D]`` tensors.  This
module owns library-specific layout conversion and capability checks so the
model, sequence-parallel runtime, and server do not need to know which external
kernel is active.
"""

from __future__ import annotations

import importlib
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import torch


AttentionKernel = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float | None], torch.Tensor
]


@dataclass(frozen=True)
class AttentionBackend:
    name: str
    package_name: str | None
    load: Callable[[torch.device | None], AttentionKernel | None]
    unsupported_input: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, float | None], str | None
    ]


def _common_input_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None,
) -> str | None:
    del scale
    if q.device.type != "cuda":
        return f"requires CUDA tensors, got {q.device}"
    if q.dtype not in {torch.float16, torch.bfloat16}:
        return f"requires fp16/bf16 tensors, got {q.dtype}"
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return f"requires matching Q/K/V dtypes, got {q.dtype}/{k.dtype}/{v.dtype}"
    if q.device != k.device or q.device != v.device:
        return f"requires Q/K/V on one device, got {q.device}/{k.device}/{v.device}"
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return f"requires [B,N,H,D] tensors, got {q.shape}/{k.shape}/{v.shape}"
    if k.shape != v.shape:
        return f"requires matching K/V shapes, got {k.shape}/{v.shape}"
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        return f"incompatible Q/K shapes {q.shape}/{k.shape}"
    if q.shape[2] % k.shape[2]:
        return f"Q heads={q.shape[2]} must divide by KV heads={k.shape[2]}"
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return "head dimension must be contiguous"
    return None


def _load_sdpa(device: torch.device | None) -> None:
    del device
    return None


def _load_fa3(device: torch.device | None) -> AttentionKernel:
    del device
    try:
        module = importlib.import_module("flash_attn_interface")
        flash_attn_func = module.flash_attn_func
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "FA3 backend requires the Hopper flash-attention package exposing "
            "flash_attn_interface.flash_attn_func"
        ) from exc

    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float | None,
    ) -> torch.Tensor:
        result = flash_attn_func(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=False,
        )
        # The pinned FA3 beta returns ``(out, softmax_lse)`` while some newer
        # interfaces return only ``out``. Hide that package-version detail from
        # the causal model.
        if isinstance(result, tuple):
            if not result or not isinstance(result[0], torch.Tensor):
                raise RuntimeError("FA3 returned an unexpected tuple payload")
            return result[0]
        if not isinstance(result, torch.Tensor):
            raise RuntimeError(f"FA3 returned unexpected type {type(result)!r}")
        return result

    return forward


def _load_sage2(device: torch.device | None) -> AttentionKernel:
    del device
    try:
        module = importlib.import_module("sageattention")
        sageattn = module.sageattn_qk_int8_pv_fp16_cuda
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Sage2 backend requires sageattention>=2.2 with the FP16-PV CUDA kernel"
        ) from exc

    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float | None,
    ) -> torch.Tensor:
        # Do not use sageattention.sageattn auto-dispatch here. The pinned
        # build's SM90 FP8-PV kernel produced severe numerical error for the
        # LTX [B,N,H,128] shapes, while this INT8-QK/FP16-PV path passed the
        # SDPA comparison for both equal and growing KV lengths.
        return sageattn(
            q,
            k,
            v,
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            pv_accum_dtype="fp32",
            smooth_k=True,
            smooth_v=False,
        )

    return forward


_BACKENDS: dict[str, AttentionBackend] = {}


def register_attention_backend(backend: AttentionBackend) -> None:
    if backend.name in _BACKENDS:
        raise ValueError(f"attention backend {backend.name!r} is already registered")
    _BACKENDS[backend.name] = backend


register_attention_backend(
    AttentionBackend("sdpa", None, _load_sdpa, _common_input_reason)
)
register_attention_backend(
    AttentionBackend("fa3", "flash_attn_interface", _load_fa3, _common_input_reason)
)
register_attention_backend(
    AttentionBackend("sage2", "sageattention", _load_sage2, _common_input_reason)
)

_ALIASES = {"sage": "sage2", "flash": "fa3"}
_active_backend = _BACKENDS["sdpa"]
_active_kernel: AttentionKernel | None = None
_fallback_policy = "error"
_stats: Counter[str] = Counter()
_logged_active = False
_logged_fallback_reasons: set[str] = set()


def attention_backend_names() -> tuple[str, ...]:
    return tuple(_BACKENDS)


def configure_attention_backend(
    name: str,
    *,
    device: torch.device | None = None,
    fallback_policy: str = "error",
) -> str:
    """Load and select one backend for the current worker process."""
    global _active_backend, _active_kernel, _fallback_policy
    global _logged_active, _stats, _logged_fallback_reasons

    normalized = _ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if normalized not in _BACKENDS:
        expected = ", ".join(attention_backend_names())
        raise ValueError(f"unknown attention backend {name!r}; expected {expected}")
    fallback_policy = str(fallback_policy).strip().lower()
    if fallback_policy not in {"error", "sdpa"}:
        raise ValueError("attention fallback policy must be 'error' or 'sdpa'")

    backend = _BACKENDS[normalized]
    kernel = backend.load(device)
    _active_backend = backend
    _active_kernel = kernel
    _fallback_policy = fallback_policy
    _logged_active = False
    _logged_fallback_reasons = set()
    _stats = Counter()
    return normalized


def get_attention_backend() -> str:
    return _active_backend.name


def get_attention_backend_stats() -> dict[str, object]:
    return {
        "backend": _active_backend.name,
        "fallback_policy": _fallback_policy,
        **dict(_stats),
    }


def run_attention_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None,
) -> torch.Tensor | None:
    """Run the selected external kernel, or return ``None`` for SDPA fallback."""
    global _logged_active

    if _active_backend.name == "sdpa":
        return None
    # IPC outputs are normally contiguous, but preserve the backend contract
    # for any future SP/TP implementation that returns a strided head axis.
    q = q if q.stride(-1) == 1 else q.contiguous()
    k = k if k.stride(-1) == 1 else k.contiguous()
    v = v if v.stride(-1) == 1 else v.contiguous()
    reason = _active_backend.unsupported_input(q, k, v, scale)
    if reason is not None:
        return _handle_fallback(reason)
    if _active_kernel is None:
        raise RuntimeError(f"attention backend {_active_backend.name!r} has no kernel")

    if not _logged_active:
        print(
            f"[attention] active backend={_active_backend.name} "
            f"q={tuple(q.shape)} k={tuple(k.shape)} dtype={q.dtype}",
            flush=True,
        )
        _logged_active = True
    try:
        out = _active_kernel(q, k, v, scale)
    except Exception as exc:
        if _fallback_policy == "error":
            raise RuntimeError(
                f"attention backend {_active_backend.name} failed at runtime"
            ) from exc
        return _handle_fallback(f"runtime error: {type(exc).__name__}: {exc}")
    _stats["accelerated_calls"] += 1
    return out


def note_mask_fallback() -> None:
    """Record the intentional explicit-mask route used by text cross-attention."""
    if _active_backend.name == "sdpa":
        return
    _stats["masked_sdpa_calls"] += 1
    reason = "explicit attention mask"
    if reason not in _logged_fallback_reasons:
        print(
            f"[attention] backend={_active_backend.name} uses SDPA for {reason}",
            flush=True,
        )
        _logged_fallback_reasons.add(reason)


def _handle_fallback(reason: str) -> None:
    if _fallback_policy == "error":
        raise RuntimeError(
            f"attention backend {_active_backend.name} cannot handle this call: {reason}"
        )
    _stats["unmasked_sdpa_fallbacks"] += 1
    if reason not in _logged_fallback_reasons:
        print(
            f"[attention] backend={_active_backend.name} falls back to SDPA: {reason}",
            flush=True,
        )
        _logged_fallback_reasons.add(reason)
    return None
