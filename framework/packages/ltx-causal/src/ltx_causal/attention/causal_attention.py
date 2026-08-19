"""
CausalLTXAttention: Causal attention module with Flexattention for training.

This module implements:
- Training mode: Flexattention with BlockMask for efficient block-wise causal attention
- Weight-compatible with original LTX-2 Attention module

Key Design Decisions:
1. Same projection layer structure as original Attention (to_q, to_k, to_v, to_out)
2. Same normalization (q_norm, k_norm with RMSNorm)
3. BlockMask for causal self-attention, dense mask for cross-attention
"""

from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn

from ltx_causal.attention.flex_attention_utils import (
    FLEX_ATTENTION_AVAILABLE,
    flex_attention_forward,
    standard_attention_forward,
)
from ltx_causal.rope.causal_rope import (
    CausalRopeType,
    apply_split_rotary_emb,
)

# Import BlockMask type for annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


class CausalLTXAttention(nn.Module):
    """
    Causal attention module for LTX-2.

    This module is weight-compatible with the original LTX-2 Attention:
    - Same linear projections (to_q, to_k, to_v, to_out)
    - Same RMSNorm for Q/K normalization
    - Supports both self-attention and cross-attention

    Causal Features:
    - Uses Flexattention with BlockMask for efficient causal attention
    - Dense mask for cross-modal causal attention (A2V, V2A)

    Args:
        query_dim: Dimension of query input
        context_dim: Dimension of context input (None for self-attention)
        heads: Number of attention heads
        dim_head: Dimension per head
        norm_eps: Epsilon for RMSNorm
        rope_type: RoPE type (LTX-2.3 SPLIT only)
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        norm_eps: float = 1e-6,
        rope_type: CausalRopeType = CausalRopeType.SPLIT,
        apply_gated_attention: bool = False,
        # Kept in signature for backward-compatible construction but unused
        local_attn_size: int = -1,
        sink_size: int = 1,
    ):
        super().__init__()

        self.rope_type = rope_type
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head
        self.is_cross_attention = context_dim is not None
        context_dim = query_dim if context_dim is None else context_dim

        # === Projection Layers (Weight-Compatible with Original) ===
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=True)
        self.to_k = nn.Linear(context_dim, self.inner_dim, bias=True)
        self.to_v = nn.Linear(context_dim, self.inner_dim, bias=True)
        if apply_gated_attention:
            self.to_gate_logits = nn.Linear(query_dim, heads, bias=True)
        else:
            self.to_gate_logits = None

        # Q/K Normalization
        self.q_norm = nn.RMSNorm(self.inner_dim, eps=norm_eps)
        self.k_norm = nn.RMSNorm(self.inner_dim, eps=norm_eps)

        # Output projection
        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, query_dim, bias=True),
            nn.Identity(),
        )
        # Enabled only after every supported projection has been replaced by
        # BlockwiseFP8Linear.  Keeping this opt-in preserves the training/BF16
        # path and avoids importing CUDA-only kernels during normal module
        # construction.
        self._fp8_fused_ops = False

    def enable_fp8_fused_ops(self) -> None:
        """Enable FP8 activation hand-off for the quantized inference path."""
        from ltx_kernels.blockwise.linear import BlockwiseFP8Linear

        projections = (self.to_q, self.to_k, self.to_v, self.to_out[0])
        if not all(isinstance(layer, BlockwiseFP8Linear) for layer in projections):
            raise RuntimeError(
                "causal attention FP8 fused ops require all Q/K/V/output "
                "projections to be BlockwiseFP8Linear"
            )
        self._fp8_fused_ops = True

    def _normalize_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize Q/K, allowing an exact tensor-parallel fused reduction.

        The regular LTX Q/K RMSNorm spans the complete concatenated head
        dimension.  Once heads are tensor-sharded, independently normalizing
        each rank would change the model.  The realtime TP runtime replaces
        ``q_norm``/``k_norm`` with modules that expose ``normalize_pair``;
        that method performs one all-reduce for both statistics and preserves
        the single-GPU result.  Keeping the hook here avoids a realtime-only
        fork of the attention implementation.
        """
        normalize_pair = getattr(self.q_norm, "normalize_pair", None)
        if normalize_pair is not None:
            return normalize_pair(q, self.k_norm, k)
        return self.q_norm(q), self.k_norm(k)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pe: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        k_pe: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        # === Causal Training Parameters ===
        block_mask: Optional["BlockMask"] = None,
        cross_causal_mask: Optional[torch.Tensor] = None,
        logit_log_scale: Optional[torch.Tensor] = None,
        # === KV-cache Causal Inference / Self-Forcing Training Parameters ===
        kv_cache: Optional[Dict[str, Any]] = None,
        crossattn_cache: Optional[Dict[str, Any]] = None,
        crossattn_cache_slot: Optional[int] = None,
        kv_start: int = 0,
    ) -> torch.Tensor:
        """
        Forward pass for training with causal masks.

        Args:
            x: Query input [B, L, D]
            context: Context for cross-attention [B, L_ctx, D_ctx] (None for self-attn)
            mask: Optional attention mask (for non-causal attention, e.g. text)
            pe: RoPE frequencies for Q (cos, sin)
            k_pe: RoPE frequencies for K (if different from Q)
            block_mask: BlockMask for flexattention (causal self-attention)
            cross_causal_mask: Dense mask for cross-attention causality (A2V/V2A)
            logit_log_scale: Per-position log-ratio scale [1, L_q, 1] applied to Q
                before attention, making QK^T = (Q * scale) K^T. Acts as a
                position-dependent temperature: tokens seeing fewer KV tokens
                get scale < 1, softening their attention distribution.

        Returns:
            Attention output [B, L, D]
        """
        x_payload = x[0] if isinstance(x, tuple) else x
        B, L, _ = x_payload.shape
        context = x if context is None else context

        # ============================================================
        # Text cross-attention cache. Older checkpoints without prompt AdaLN
        # use the original one-shot cache. LTX-2.3 modulates text K/V by
        # sigma, so inference supplies one stable slot per denoising sigma.
        # ============================================================
        if crossattn_cache is not None:
            q = self.to_q(x)
            if crossattn_cache_slot is not None:
                slots = crossattn_cache.setdefault("slots", {})
                slot_cache = slots.get(crossattn_cache_slot)
                if slot_cache is None:
                    k_text = self.to_k(context)
                    q, k_text = self._normalize_qk(q, k_text)
                    v_text = self.to_v(context)
                    slot_cache = {
                        "k": k_text.detach(),
                        "v": v_text.detach(),
                        "len": k_text.shape[1],
                    }
                    slots[crossattn_cache_slot] = slot_cache
                else:
                    q = self.q_norm(q)
                ctx_len = slot_cache["len"]
                k_full = slot_cache["k"]
                v_full = slot_cache["v"]
            else:
                if not crossattn_cache.get("is_init", False):
                    k_text = self.to_k(context)
                    q, k_text = self._normalize_qk(q, k_text)
                    v_text = self.to_v(context)
                    ctx_len = k_text.shape[1]
                    crossattn_cache["k"][:, :ctx_len] = k_text.detach()
                    crossattn_cache["v"][:, :ctx_len] = v_text.detach()
                    crossattn_cache["len"] = ctx_len
                    crossattn_cache["is_init"] = True
                else:
                    q = self.q_norm(q)
                ctx_len = crossattn_cache["len"]
                # clone() to break the view-to-cache link for training safety.
                k_full = crossattn_cache["k"][:, :ctx_len].clone()
                v_full = crossattn_cache["v"][:, :ctx_len].clone()

            if logit_log_scale is not None:
                q = q * logit_log_scale

            q = q.view(B, -1, self.heads, self.dim_head)
            k_full = k_full.view(B, ctx_len, self.heads, self.dim_head)
            v_full = v_full.view(B, ctx_len, self.heads, self.dim_head)

            attn_mask = mask if mask is not None else None
            out = standard_attention_forward(q, k_full, v_full, attn_mask)
            out = out.reshape(B, -1, self.inner_dim)
            out = self._apply_head_gating(x, out)
            return self.to_out(out)

        # ============================================================
        # KV-cache causal path (self-attn or cross-modal attn).
        # On every call, we project the CURRENT block's Q/K/V, write
        # the new K/V into the ring at offset `kv_start`, and then
        # attend over `kv_cache[: end]` (no mask needed: causality is
        # enforced by the fact that future tokens are not yet written).
        # ============================================================
        if kv_cache is not None:
            q, k = self._normalize_qk(self.to_q(x), self.to_k(context))
            v = self.to_v(context)

            if pe is not None:
                q = self._apply_rope(q, pe)
                k = self._apply_rope(k, pe if k_pe is None else k_pe)

            if logit_log_scale is not None:
                q = q * logit_log_scale

            L_kv = k.shape[1]
            q = q.view(B, -1, self.heads, self.dim_head)
            k = k.view(B, L_kv, self.heads, self.dim_head)
            v = v.view(B, L_kv, self.heads, self.dim_head)

            sp_runtime = getattr(self, "_causal_sp_runtime", None)
            sp_mode = getattr(self, "_causal_sp_mode", None)
            # TetherCache: fixed budget with sink / memory / recent regions.
            if kv_cache.get("tether_enabled"):
                from ltx_causal.tethercache.ops import tether_write_and_gather

                k_full, v_full = tether_write_and_gather(
                    kv_cache=kv_cache,
                    q=q,
                    k=k,
                    v=v,
                    global_token_start=kv_start,
                )
            else:
                # Baseline: append-only full-history buffer at absolute offset.
                ctx_start = kv_start
                ctx_end = ctx_start + L_kv
                kv_cache["k"][:, ctx_start:ctx_end] = k.detach()
                kv_cache["v"][:, ctx_start:ctx_end] = v.detach()
                # Cache geometry is host metadata. Keeping it in a CUDA tensor
                # forced a device-wide GPU->CPU synchronization in every
                # attention layer and every denoising pass.
                cur_end_value = kv_cache.get("end", 0)
                if isinstance(cur_end_value, torch.Tensor):
                    # Backward compatibility for externally-created legacy
                    # caches; new caches below use an integer from the start.
                    cur_end = int(cur_end_value.item())
                else:
                    cur_end = int(cur_end_value)
                new_end = max(cur_end, ctx_end)
                kv_cache["end"] = new_end

                if torch.is_grad_enabled():
                    # Training needs the current block's K/V autograd graph;
                    # historical cache entries remain detached.
                    k_hist = kv_cache["k"][:, :ctx_start].clone()
                    v_hist = kv_cache["v"][:, :ctx_start].clone()
                    k_full = torch.cat([k_hist, k], dim=1) if ctx_start > 0 else k
                    v_full = torch.cat([v_hist, v], dim=1) if ctx_start > 0 else v
                else:
                    # In inference the cache already contains both history and
                    # the just-written current K/V. Reuse its contiguous prefix
                    # directly instead of cloning and concatenating it in every
                    # layer of every denoising pass.
                    k_full = kv_cache["k"][:, :new_end]
                    v_full = kv_cache["v"][:, :new_end]

            if sp_runtime is None:
                out = standard_attention_forward(q, k_full, v_full)
            elif sp_mode == "video_self":
                out = sp_runtime.video_self_attention(q, k_full, v_full)
            elif sp_mode == "audio_query_video_kv":
                out = sp_runtime.audio_query_video_kv_attention(q, k_full, v_full)
            else:
                raise RuntimeError(f"unknown causal sequence-parallel mode: {sp_mode!r}")
            out = out.reshape(B, -1, self.inner_dim)
            out = self._apply_head_gating(x, out)
            return self.to_out(out)

        # ============================================================
        # Original full-sequence training paths (bidirectional, or
        # causal training with explicit block_mask / cross_causal_mask).
        # ============================================================
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        # Q/K Normalization
        q, k = self._normalize_qk(q, k)

        # Apply RoPE if provided
        if pe is not None:
            q = self._apply_rope(q, pe)
            k = self._apply_rope(k, pe if k_pe is None else k_pe)

        # Apply log-ratio scaling to Q (PaLM-style Log-N Scaling)
        # This scales QK^T by a position-dependent factor, acting as a
        # per-token temperature that softens attention for early causal blocks.
        # scale = log(1 + visible) / log(1 + total), applied BEFORE reshape
        # so it broadcasts across all heads: [1, L, 1] * [B, L, inner_dim]
        if logit_log_scale is not None:
            q = q * logit_log_scale

        # Reshape for attention: [B, L, H, D]
        q = q.view(B, -1, self.heads, self.dim_head)
        k = k.view(B, -1, self.heads, self.dim_head)
        v = v.view(B, -1, self.heads, self.dim_head)

        # Apply attention — all paths use SDPA (standard_attention_forward).
        # block_mask and cross_causal_mask are both dense bool tensors.
        attn_mask = block_mask if block_mask is not None else cross_causal_mask
        if attn_mask is None:
            attn_mask = mask
        out = standard_attention_forward(q, k, v, attn_mask)

        # Reshape and project output
        out = out.reshape(B, -1, self.inner_dim)
        out = self._apply_head_gating(x, out)
        return self.to_out(out)

    def _apply_head_gating(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        if self.to_gate_logits is None:
            return attn_out
        if isinstance(x, tuple):
            from ltx_kernels.blockwise.functional import blockwise_dequantize

            gate_input = blockwise_dequantize(x)
        else:
            gate_input = x
        gate_logits = self.to_gate_logits(gate_input)
        if self._fp8_fused_ops:
            # Fuse per-head gating with the FP8 activation conversion consumed
            # directly by the quantized output projection.  Without this, the
            # output Linear launches another standalone dynamic quantizer.
            from ltx_kernels.blockwise.functional import gated_attention_triton

            return gated_attention_triton(attn_out, gate_logits, quantize=True)
        batch_size, seq_len, _ = attn_out.shape
        out = attn_out.view(batch_size, seq_len, self.heads, self.dim_head)
        gates = 2.0 * torch.sigmoid(gate_logits)
        out = out * gates.unsqueeze(-1)
        return out.view(batch_size, seq_len, self.inner_dim)

    def _apply_rope(
        self,
        x: torch.Tensor,
        freqs_cis: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Apply SPLIT RoPE to input tensor (LTX-2.3)."""
        if self.rope_type != CausalRopeType.SPLIT:
            raise ValueError(
                f"Causal attention only supports CausalRopeType.SPLIT; got {self.rope_type!r}"
            )
        cos_freqs, sin_freqs = freqs_cis
        global_heads = getattr(self, "_realtime_global_heads", self.heads)
        if cos_freqs.ndim == 4 and cos_freqs.shape[1] != self.heads:
            if cos_freqs.shape[1] != global_heads:
                raise ValueError(
                    "RoPE head axis does not match local or global attention heads: "
                    f"rope={cos_freqs.shape[1]}, local={self.heads}, global={global_heads}"
                )
            tp_rank = int(getattr(self, "_realtime_tp_rank", 0))
            start = tp_rank * self.heads
            end = start + self.heads
            cos_freqs = cos_freqs[:, start:end]
            sin_freqs = sin_freqs[:, start:end]
        return apply_split_rotary_emb(x, cos_freqs, sin_freqs)


# ============================================================================
# Factory Functions
# ============================================================================

def create_causal_attention(
    query_dim: int,
    context_dim: Optional[int] = None,
    heads: int = 32,
    dim_head: int = 128,
    **kwargs,
) -> CausalLTXAttention:
    """
    Factory function to create CausalLTXAttention with LTX-2 defaults.

    Args:
        query_dim: Query dimension
        context_dim: Context dimension (None for self-attention)
        heads: Number of attention heads
        dim_head: Dimension per head
    Returns:
        Configured CausalLTXAttention instance
    """
    return CausalLTXAttention(
        query_dim=query_dim,
        context_dim=context_dim,
        heads=heads,
        dim_head=dim_head,
        **kwargs,
    )


def create_video_self_attention(
    dim: int = 4096,
    heads: int = 32,
    dim_head: int = 128,
    **kwargs,
) -> CausalLTXAttention:
    """Create video self-attention module with LTX-2 19B dimensions."""
    return create_causal_attention(
        query_dim=dim,
        context_dim=None,
        heads=heads,
        dim_head=dim_head,
        **kwargs,
    )


def create_audio_self_attention(
    dim: int = 2048,
    heads: int = 32,
    dim_head: int = 64,
    **kwargs,
) -> CausalLTXAttention:
    """Create audio self-attention module with LTX-2 19B dimensions."""
    return create_causal_attention(
        query_dim=dim,
        context_dim=None,
        heads=heads,
        dim_head=dim_head,
        **kwargs,
    )


def create_cross_attention(
    query_dim: int,
    context_dim: int,
    heads: int = 32,
    dim_head: int = 64,
    **kwargs,
) -> CausalLTXAttention:
    """Create cross-attention module (A2V or V2A)."""
    return create_causal_attention(
        query_dim=query_dim,
        context_dim=context_dim,
        heads=heads,
        dim_head=dim_head,
        **kwargs,
    )
