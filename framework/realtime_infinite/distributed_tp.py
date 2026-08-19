from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


SUPPORTED_WORLD_SIZES = (4, 8)


def validate_world_size(world_size: int) -> None:
    if int(world_size) not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"realtime distributed inference requires 4 or 8 GPUs; got {world_size}"
        )


def device_mesh_from_group(group: dist.ProcessGroup, device_type: str = "cuda") -> DeviceMesh:
    return DeviceMesh.from_group(
        group,
        device_type,
        mesh_dim_names=("tp",),
    )


class TensorParallelRMSNorm(torch.nn.Module):
    """Exact RMSNorm over a head-sharded final dimension.

    Each rank stores only its local affine-weight shard.  Statistics are summed
    over the TP group.  ``normalize_pair`` fuses Q and K statistics into one
    collective even when their sequence lengths differ.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        global_dim: int,
        eps: float,
        group: dist.ProcessGroup,
    ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.global_dim = int(global_dim)
        self.eps = float(eps)
        self.group = group

    @classmethod
    def from_rms_norm(
        cls,
        norm: torch.nn.RMSNorm,
        group: dist.ProcessGroup,
    ) -> "TensorParallelRMSNorm":
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        weight = norm.weight
        if weight.numel() % world_size:
            raise ValueError(
                f"RMSNorm dimension {weight.numel()} is not divisible by TP={world_size}"
            )
        local_weight = weight.chunk(world_size, dim=0)[rank].contiguous()
        return cls(
            local_weight,
            global_dim=weight.numel(),
            eps=float(norm.eps or 1e-6),
            group=group,
        )

    def _normalize_with_stats(self, value: torch.Tensor, summed_squares: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(summed_squares / float(self.global_dim) + self.eps)
        normalized = value.float() * inv_rms
        return (normalized.to(value.dtype) * self.weight.to(value.dtype))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        stats = value.float().square().sum(dim=-1, keepdim=True)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self.group)
        return self._normalize_with_stats(value, stats)

    def normalize_pair(
        self,
        q: torch.Tensor,
        k_norm: torch.nn.Module,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(k_norm, TensorParallelRMSNorm):
            raise TypeError("tensor-parallel q_norm requires a tensor-parallel k_norm")
        q_stats = q.float().square().sum(dim=-1, keepdim=True)
        k_stats = k.float().square().sum(dim=-1, keepdim=True)
        q_numel = q_stats.numel()
        packed = torch.cat((q_stats.reshape(-1), k_stats.reshape(-1)))
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=self.group)
        q_stats = packed[:q_numel].view_as(q_stats)
        k_stats = packed[q_numel:].view_as(k_stats)
        return self._normalize_with_stats(q, q_stats), k_norm._normalize_with_stats(k, k_stats)


def _parallelize_attention(
    attention: torch.nn.Module,
    *,
    mesh: DeviceMesh,
    group: dist.ProcessGroup,
) -> None:
    world_size = dist.get_world_size(group)
    if attention.heads % world_size:
        raise ValueError(
            f"attention heads={attention.heads} is not divisible by TP={world_size}"
        )
    if attention.inner_dim % world_size:
        raise ValueError(
            f"attention inner_dim={attention.inner_dim} is not divisible by TP={world_size}"
        )

    attention._realtime_global_heads = attention.heads
    attention._realtime_tp_rank = dist.get_rank(group)
    attention._realtime_tp_size = world_size
    attention.q_norm = TensorParallelRMSNorm.from_rms_norm(attention.q_norm, group)
    attention.k_norm = TensorParallelRMSNorm.from_rms_norm(attention.k_norm, group)
    plan: dict[str, object] = {
        "to_q": ColwiseParallel(),
        "to_k": ColwiseParallel(),
        "to_v": ColwiseParallel(),
        "to_out.0": RowwiseParallel(),
    }
    if attention.to_gate_logits is not None:
        plan["to_gate_logits"] = ColwiseParallel()
    parallelize_module(attention, mesh, plan, src_data_rank=None)
    attention.heads //= world_size
    attention.inner_dim //= world_size


def _parallelize_feed_forward(module: torch.nn.Module, mesh: DeviceMesh) -> None:
    parallelize_module(
        module,
        mesh,
        {
            "net.0.proj": ColwiseParallel(),
            "net.2": RowwiseParallel(),
        },
        src_data_rank=None,
    )


def parallelize_causal_generator(
    generator: torch.nn.Module,
    *,
    group: dist.ProcessGroup,
) -> torch.nn.Module:
    """Apply inference TP to every causal attention and FFN block.

    Residual streams, AdaLN and input/output projections remain replicated;
    the dominant attention-head and FFN weights/compute are sharded.  Outputs
    are all-reduced by row-parallel projections, so the causal pipeline keeps
    its existing replicated latent/KV-control interface.
    """
    from ltx_causal.attention.causal_attention import CausalLTXAttention

    world_size = dist.get_world_size(group)
    validate_world_size(world_size)
    model = generator.model
    device_type = next(model.parameters()).device.type
    mesh = device_mesh_from_group(group, device_type=device_type)

    for block in model.transformer_blocks:
        # Inference must not execute the synchronous .item() diagnostics;
        # those introduce dozens of device synchronizations per layer.
        block._store_gate_stats = False
        block._gate_stats.clear()
        for attention in (
            block.attn1,
            block.attn2,
            block.audio_attn1,
            block.audio_attn2,
            block.audio_to_video_attn,
            block.video_to_audio_attn,
        ):
            if not isinstance(attention, CausalLTXAttention):
                raise TypeError(f"unsupported causal attention type: {type(attention).__name__}")
            _parallelize_attention(attention, mesh=mesh, group=group)
        _parallelize_feed_forward(block.ff, mesh)
        _parallelize_feed_forward(block.audio_ff, mesh)

    # The architectural config remains global so RoPE frequencies are exactly
    # those of the unsharded model. Cache allocation reads local head counts
    # from the parallelized attention modules.
    if model.config.video_heads % world_size or model.config.audio_heads % world_size:
        raise ValueError("model head counts must be divisible by TP world size")
    generator._realtime_tp_size = world_size
    return generator


def local_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


def broadcast_module_(module: torch.nn.Module, group: dist.ProcessGroup, src_group_rank: int = 0) -> None:
    """Broadcast a fully loaded module before TP sharding.

    Only the source rank needs to read the large checkpoint.  All other ranks
    construct the architecture locally, receive parameters over NVLink, and
    then discard non-owned shards when ``parallelize_module`` runs.
    """
    src = dist.get_global_rank(group, src_group_rank)
    for tensor in _unique_tensors((*module.parameters(), *module.buffers())):
        dist.broadcast(tensor.data, src=src, group=group)


def _unique_tensors(tensors: Iterable[torch.Tensor]) -> Iterable[torch.Tensor]:
    seen: set[int] = set()
    for tensor in tensors:
        identity = id(tensor)
        if identity in seen:
            continue
        seen.add(identity)
        yield tensor


@dataclass(frozen=True)
class ParallelLayout:
    world_size: int
    vae_height_tiles: int
    vae_width_tiles: int


def parallel_layout(world_size: int) -> ParallelLayout:
    validate_world_size(world_size)
    if world_size == 4:
        return ParallelLayout(4, 2, 2)
    return ParallelLayout(8, 2, 4)
