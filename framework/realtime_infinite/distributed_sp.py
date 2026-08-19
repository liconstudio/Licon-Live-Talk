from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.distributed as dist

from ltx_causal.attention.flex_attention_utils import standard_attention_forward
from ltx_core.multigpu.transformer.attention import AttentionManager


SUPPORTED_WORLD_SIZES = (4, 8)
KV_LAYOUT_POOL_LOCAL_TOKENS = (240, 420, 600, 780, 960, 1140, 1320)


def validate_world_size(world_size: int) -> None:
    if int(world_size) not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"realtime distributed inference requires 4 or 8 GPUs; got {world_size}"
        )


def kv_layout_pool_rank_counts(
    *,
    world_size: int,
    max_tokens: int,
) -> tuple[tuple[int, ...], ...]:
    """Return the deterministic startup order for fixed uniform KV layouts."""
    validate_world_size(world_size)
    layouts: list[tuple[int, ...]] = []
    for local_tokens in KV_LAYOUT_POOL_LOCAL_TOKENS:
        counts = (int(local_tokens),) * int(world_size)
        total_tokens = sum(counts)
        if total_tokens > int(max_tokens):
            raise ValueError(
                f"KV layout pool tokens={total_tokens} exceed max_tokens={max_tokens}"
            )
        layouts.append(counts)
    return tuple(layouts)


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


def _unique_tensors(tensors: Iterable[torch.Tensor]) -> Iterable[torch.Tensor]:
    seen: set[int] = set()
    for tensor in tensors:
        identity = id(tensor)
        if identity not in seen:
            seen.add(identity)
            yield tensor


def broadcast_module_(
    module: torch.nn.Module,
    group: dist.ProcessGroup,
    src_group_rank: int = 0,
) -> None:
    """Load the large checkpoint once, then replicate it over the SP group."""
    src = dist.get_global_rank(group, src_group_rank)
    for tensor in _unique_tensors((*module.parameters(), *module.buffers())):
        dist.broadcast(tensor.data, src=src, group=group)


class CausalSequenceParallel:
    """LTX-native sequence parallel adapter for incremental causal attention.

    The upstream LTX SP path assumes equal Q/K/V sequence lengths. Causal KV
    inference has a short current-block Q and a growing history K/V, so each
    underlying All2All instance is configured with its own rank-token lengths.
    Video tokens and video KV caches stay sequence-sharded; model weights and
    the audio residual stream remain replicated, matching upstream LTX SP.
    """

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        max_tokens: int,
        output_dim: int = 128,
        num_sms: int | None = None,
        kv_layout_pool: bool = False,
    ) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        validate_world_size(self.world_size)
        if num_heads % self.world_size:
            raise ValueError(
                f"video attention heads={num_heads} must divide SP={self.world_size}"
            )
        available_sms = torch.cuda.get_device_properties(self.rank).multi_processor_count
        num_sms = available_sms if num_sms is None else int(num_sms)
        if num_sms < self.world_size or num_sms > available_sms:
            raise ValueError(
                f"causal All2All num_sms must be in [{self.world_size}, {available_sms}], got {num_sms}"
            )
        self.num_sms = num_sms
        self.manager = AttentionManager(
            max_tokens=max_tokens,
            num_heads=num_heads,
            head_dim=head_dim,
            tensor_dtype=dtype,
            group=group,
            num_sms=num_sms,
        )
        from ltx_kernels import All2All

        buffer_seqlen = (max_tokens + self.world_size - 1) // self.world_size
        hidden_dim = num_heads * head_dim
        # K and V always have the same sequence/head layout. Exchange them as
        # one batch through a buffer sized for both tensors, cutting two IPC
        # kernel launches and barriers down to one in both video-self and V2A.
        self.kv_all2all = All2All(
            rank=self.rank,
            world_size=self.world_size,
            seqlen=buffer_seqlen,
            hidden_dim=2 * hidden_dim,
            num_sms=num_sms,
            tensor_dtype=dtype,
            group=group,
        )
        # Audio queries are replicated. Gather their locally computed head
        # groups with the same CUDA-IPC implementation instead of NCCL.
        self.audio_head_allgather = All2All(
            rank=self.rank,
            world_size=self.world_size,
            seqlen=num_heads,
            hidden_dim=64 * head_dim,
            num_sms=num_sms,
            tensor_dtype=dtype,
            group=group,
        )
        # Final projected video tokens are small (128 channels). Reconstruct
        # their sequence with IPC and copy out so the next context-refresh
        # forward cannot overwrite a latent block still owned by the pipeline.
        self.sequence_allgather = All2All(
            rank=self.rank,
            world_size=self.world_size,
            seqlen=max_tokens,
            hidden_dim=output_dim,
            num_sms=num_sms,
            tensor_dtype=dtype,
            group=group,
        )
        self.sequence_output_dim = int(output_dim)
        # All2All::set_rank_tokens performs host-to-device copies followed by
        # cudaDeviceSynchronize().  Token layouts are identical across all 48
        # transformer layers and all denoising passes of the same causal block,
        # so repeating it inside every attention layer creates thousands of
        # unnecessary device-wide barriers per request.
        self._rank_token_state: dict[int, tuple[int, ...]] = {}
        self.kv_layout_pool_enabled = bool(kv_layout_pool)
        self.kv_all2all_pool: dict[tuple[int, ...], Any] = {}
        self.kv_layout_pool_hits = 0
        self.kv_layout_pool_fallbacks = 0
        self.kv_layout_pool_fallback_layouts: dict[tuple[int, ...], int] = {}
        if self.kv_layout_pool_enabled:
            # Every SP rank executes this fixed-order loop during setup. Each
            # All2All therefore performs its IPC-handle exchange in the same
            # order, and its immutable rank-token metadata is uploaded once.
            for counts in kv_layout_pool_rank_counts(
                world_size=self.world_size,
                max_tokens=self.manager.max_tokens,
            ):
                local_tokens = counts[0]
                collective = All2All(
                    rank=self.rank,
                    world_size=self.world_size,
                    seqlen=local_tokens,
                    hidden_dim=2 * hidden_dim,
                    num_sms=num_sms,
                    tensor_dtype=dtype,
                    group=group,
                )
                collective.set_rank_tokens(list(counts))
                self.kv_all2all_pool[counts] = collective

    def _set_rank_tokens(self, collective, counts: list[int]) -> bool:
        state = tuple(int(count) for count in counts)
        key = id(collective)
        if self._rank_token_state.get(key) == state:
            return False
        collective.set_rank_tokens(list(state))
        self._rank_token_state[key] = state
        return True

    def prime_kv_rank_tokens(self, local_tokens: int) -> bool:
        """Publish the next equal-shard video-KV layout before block decode.

        ``kv_all2all`` is intentionally shared by video self-attention and the
        audio-query/video-KV path. Both caches use the same sharded video token
        offsets, so one update prepares both consumers. Q/head redistribution,
        audio-head gathering, and final sequence gathering own separate
        collectives and cannot overwrite this state.
        """
        if self.kv_layout_pool_enabled:
            raise RuntimeError("next-KV layout priming is incompatible with the KV layout pool")
        return self._set_rank_tokens(
            self.kv_all2all,
            self._equal_counts(int(local_tokens)),
        )

    def _kv_all2all_for_counts(self, counts: list[int]):
        state = tuple(int(count) for count in counts)
        if self.kv_layout_pool_enabled:
            collective = self.kv_all2all_pool.get(state)
            if collective is not None:
                self.kv_layout_pool_hits += 1
                return collective
            self.kv_layout_pool_fallbacks += 1
            self.kv_layout_pool_fallback_layouts[state] = (
                self.kv_layout_pool_fallback_layouts.get(state, 0) + 1
            )
        self._set_rank_tokens(self.kv_all2all, list(state))
        return self.kv_all2all

    def _send_recv_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        counts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if k.shape != v.shape:
            raise ValueError(f"K/V shapes must match for fused All2All: {k.shape} != {v.shape}")
        batch = int(k.shape[0])
        if batch != 1:
            raise ValueError(f"realtime fused K/V All2All requires batch=1; got {batch}")
        collective = self._kv_all2all_for_counts(counts)
        fused = torch.cat((k, v), dim=0).contiguous()
        exchanged = collective.send_recv_heads(fused, copy_out=False)
        return exchanged[:batch], exchanged[batch:]

    def _equal_counts(self, local_tokens: int) -> list[int]:
        total = int(local_tokens) * self.world_size
        if total > self.manager.max_tokens:
            raise ValueError(
                f"causal SP tokens={total} exceed max_tokens={self.manager.max_tokens}"
            )
        return [int(local_tokens)] * self.world_size

    def shard_sequence(self, value: torch.Tensor, dim: int = 1) -> torch.Tensor:
        length = int(value.shape[dim])
        # A one-position AdaNorm/timestep tensor is intentionally broadcast
        # across every local video token.  Replicate that singleton on all SP
        # ranks; splitting it is neither possible nor necessary.  This occurs
        # for the legal one-latent tail of 81/33-frame realtime segments.
        if length == 1:
            return value.contiguous()
        if length % self.world_size:
            raise ValueError(
                f"sequence length {length} is not divisible by SP={self.world_size}"
            )
        return value.chunk(self.world_size, dim=dim)[self.rank].contiguous()

    def shard_rope(
        self, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Causal SPLIT RoPE layout is [B, H, T, D].
        return tuple(self.shard_sequence(value, dim=2) for value in rope)  # type: ignore[return-value]

    def gather_sequence(self, local_value: torch.Tensor) -> torch.Tensor:
        batch, local_tokens = local_value.shape[:2]
        trailing_shape = local_value.shape[2:]
        flattened_dim = int(local_value[0, 0].numel())
        if flattened_dim > self.sequence_output_dim:
            raise ValueError(
                f"sequence gather width={flattened_dim} exceeds buffer width="
                f"{self.sequence_output_dim}"
            )
        counts = self._equal_counts(local_value.shape[1])
        self._set_rank_tokens(self.sequence_allgather, counts)
        flattened = local_value.reshape(batch, local_tokens, flattened_dim)
        gathered = self.sequence_allgather.allgather(
            flattened.unsqueeze(2).contiguous(),
            copy_out=True,
        )
        return gathered.squeeze(2).reshape(batch, -1, *trailing_shape)

    def video_self_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Global attention for local current Q against local historical K/V."""
        q_counts = self._equal_counts(q.shape[1])
        kv_counts = self._equal_counts(k.shape[1])
        manager = self.manager
        self._set_rank_tokens(manager.all2all_q, q_counts)
        self._set_rank_tokens(manager.all2all_heads, q_counts)

        q_all = manager.all2all_q.send_recv_heads(q, copy_out=manager.copy_out)
        k_all, v_all = self._send_recv_kv(k, v, kv_counts)
        # On H200, SDPA crosses to a slower path when a long-history query is
        # consumed directly from the CUDA-IPC buffer. A small local copy warms
        # and aligns Q; measured break-even begins near 3.6k global KV tokens.
        if k_all.shape[1] >= 3600 and not manager.copy_out:
            q_all = q_all.clone()
        out = standard_attention_forward(q_all, k_all, v_all)
        return manager.all2all_heads.gather_heads(out, copy_out=manager.copy_out)

    def audio_query_video_kv_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Replicated audio Q attends to sequence-sharded video K/V."""
        heads = int(q.shape[2])
        if heads % self.world_size:
            raise ValueError(f"cross-attention heads={heads} do not divide SP={self.world_size}")
        kv_counts = self._equal_counts(k.shape[1])
        manager = self.manager

        heads_per_rank = heads // self.world_size
        start = self.rank * heads_per_rank
        end = start + heads_per_rank
        q_local = q[:, :, start:end, :].contiguous()
        k_all, v_all = self._send_recv_kv(k, v, kv_counts)
        local_out = standard_attention_forward(q_local, k_all, v_all)

        # Treat each local head as an allgather token, preserving the audio
        # sequence/head_dim payload. Output: [B, H, S, D] -> [B, S, H, D].
        head_counts = [heads_per_rank] * self.world_size
        self._set_rank_tokens(self.audio_head_allgather, head_counts)
        gathered = self.audio_head_allgather.allgather(
            local_out.permute(0, 2, 1, 3).contiguous(),
            copy_out=False,
        )
        return gathered.permute(0, 2, 1, 3).contiguous()

def enable_causal_sequence_parallel(model: torch.nn.Module, runtime: CausalSequenceParallel) -> None:
    """Attach SP runtime to the causal model and only the two video-sharded attentions."""
    model._causal_sequence_parallel = runtime
    for block in model.transformer_blocks:
        # Training diagnostics compute many mean/std/norm values with .item().
        # Leaving them enabled in a 48-layer inference model introduces
        # hundreds of GPU->CPU synchronization points per DiT forward.
        block._store_gate_stats = False
        block._gate_stats.clear()
        block.attn1._causal_sp_runtime = runtime
        block.attn1._causal_sp_mode = "video_self"
        block.video_to_audio_attn._causal_sp_runtime = runtime
        block.video_to_audio_attn._causal_sp_mode = "audio_query_video_kv"
