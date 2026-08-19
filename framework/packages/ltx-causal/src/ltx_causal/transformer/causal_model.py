"""
CausalLTXModel: Full causal LTX-2 model for ODE causal training.

This module implements:
- Complete causal transformer with 48 layers
- Training mode: Flexattention with BlockMask for causal masking
- Weight loading from original LTX-2 checkpoints

Weight compatibility:
    All module names and state_dict keys match the original LTXModel exactly.
    The causal model adds block masks at runtime, which do not
    affect the checkpoint structure.

Based on LTX-2's LTXModel architecture (ltx_core/model/transformer/model.py).
"""

from dataclasses import dataclass, replace
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn

from ltx_causal.config import (
    CausalMaskConfig,
    VIDEO_LATENT_FPS,
    AUDIO_LATENT_FPS,
)
from ltx_causal.attention.mask_builder import (
    AVCausalMaskBuilder,
    build_all_causal_masks,
    compute_aligned_audio_frames,
    compute_av_blocks,
    compute_causal_log_scales,
)
from ltx_causal.transformer.causal_block import (
    CausalAVTransformerBlock,
    CausalTransformerArgs,
    TransformerConfig,
    rms_norm,
)
from ltx_causal.transformer.compat import (
    AdaLayerNormSingle,
    PixArtAlphaTextProjection,
    adaln_embedding_coefficient,
)
from ltx_causal.rope.causal_rope import (
    CausalRopeType,
    causal_precompute_freqs_cis,
    causal_precompute_temporal_cross_freqs_cis,
)


# ============================================================================
# Model Configuration
# ============================================================================

@dataclass
class CausalLTXModelConfig:
    """Configuration for CausalLTXModel."""

    # Model dimensions
    num_layers: int = 48
    video_dim: int = 4096
    audio_dim: int = 2048
    video_heads: int = 32
    audio_heads: int = 32
    video_d_head: int = 128
    audio_d_head: int = 64

    # Cross-attention context dimension
    cross_attention_dim: int = 4096
    audio_cross_attention_dim: int = 2048  # Also used as inner_dim for cross-modal RoPE

    # Patch embedding (LTX-2 uses patch_size=1 with nn.Linear)
    in_channels: int = 128
    out_channels: int = 128
    patch_size: Tuple[int, int, int] = (1, 1, 1)

    # Caption (text) projection — omitted for LTX-2.3 when projection lives in text encoder.
    caption_channels: int = 3840
    caption_proj_before_connector: bool = False

    # LTX-2.3 uses per-head gated attention in transformer blocks.
    apply_gated_attention: bool = False

    # LTX-2.3 enables AdaLN on text cross-attention (9-param scale_shift_table).
    cross_attention_adaln: bool = False

    # Position embedding
    pe_theta: float = 10000.0
    pe_max_pos: Tuple[int, int, int] = (20, 2048, 2048)
    audio_pe_max_pos: Tuple[int] = (20,)

    # Timestep embedding
    timestep_scale_multiplier: int = 1000
    av_ca_timestep_scale_multiplier: int = 1

    # Normalization
    norm_eps: float = 1e-6

    # Causal generation: 4-3-3-3-... layout (Block 0 = 4 video frames + 26 audio,
    # subsequent blocks = 3 video + 25 audio).
    video_fps: float = 24.0
    num_frame_per_block: int = 3
    num_frame_per_block_first: int = 4

    # RoPE — LTX-2.3 SPLIT only.
    rope_type: CausalRopeType = CausalRopeType.SPLIT

    # Token sizes
    video_frame_seqlen: int = 384  # For 512x768: (512/32)*(768/32)
    audio_frame_seqlen: int = 1

    # Log-ratio entropy-aligned rescaling for causal attention outputs.
    # When True, each token's causal attention output is scaled by
    # log(1 + visible_tokens) / log(1 + total_tokens), compensating for
    # the information deficit caused by causal masking vs bidirectional.
    # No learnable parameters — purely structural rescaling.
    enable_causal_log_rescale: bool = False

    @classmethod
    def from_transformer_config(
        cls,
        transformer_config: dict,
        **overrides,
    ) -> "CausalLTXModelConfig":
        """Build causal config from checkpoint transformer metadata."""
        video_heads = transformer_config.get("num_attention_heads", 32)
        video_head_dim = transformer_config.get("attention_head_dim", 128)
        audio_heads = transformer_config.get("audio_num_attention_heads", 32)
        audio_head_dim = transformer_config.get("audio_attention_head_dim", 64)
        rope_type_value = str(transformer_config.get("rope_type", "split")).lower()
        if rope_type_value != "split":
            raise ValueError(
                f"Causal LTX only supports rope_type='split' (LTX-2.3); got {rope_type_value!r}"
            )
        rope_type = CausalRopeType.SPLIT
        av_ca_scale = transformer_config.get("av_ca_timestep_scale_multiplier", 1)
        base_kwargs = dict(
            num_layers=transformer_config.get("num_layers", 48),
            video_dim=video_heads * video_head_dim,
            audio_dim=audio_heads * audio_head_dim,
            video_heads=video_heads,
            audio_heads=audio_heads,
            video_d_head=video_head_dim,
            audio_d_head=audio_head_dim,
            cross_attention_dim=transformer_config.get("cross_attention_dim", 4096),
            audio_cross_attention_dim=transformer_config.get("audio_cross_attention_dim", 2048),
            in_channels=transformer_config.get("in_channels", 128),
            out_channels=transformer_config.get("out_channels", 128),
            caption_channels=transformer_config.get("caption_channels", 3840),
            caption_proj_before_connector=transformer_config.get("caption_proj_before_connector", False),
            apply_gated_attention=transformer_config.get("apply_gated_attention", False),
            cross_attention_adaln=transformer_config.get("cross_attention_adaln", False),
            pe_theta=transformer_config.get("positional_embedding_theta", 10000.0),
            pe_max_pos=tuple(transformer_config.get("positional_embedding_max_pos", [20, 2048, 2048])),
            audio_pe_max_pos=tuple(transformer_config.get("audio_positional_embedding_max_pos", [20])),
            timestep_scale_multiplier=int(transformer_config.get("timestep_scale_multiplier", 1000)),
            av_ca_timestep_scale_multiplier=int(av_ca_scale),
            norm_eps=transformer_config.get("norm_eps", 1e-6),
            rope_type=rope_type,
        )
        base_kwargs.update(overrides)
        return cls(**base_kwargs)


# ============================================================================
# CausalLTXModel
# ============================================================================

class CausalLTXModel(nn.Module):
    """
    Causal LTX-2 Model for ODE causal training via masking.

    This model is weight-compatible with the original LTX-2 checkpoint.
    All module names match the original LTXModel to enable direct checkpoint loading.

    Module name mapping to original LTXModel:
        patchify_proj           → nn.Linear(128, 4096)
        audio_patchify_proj     → nn.Linear(128, 2048)
        adaln_single            → AdaLayerNormSingle(4096, coefficient=6 or 9)
        audio_adaln_single      → AdaLayerNormSingle(2048, coefficient=6 or 9)
        prompt_adaln_single     → AdaLayerNormSingle(4096, coefficient=2) when cross_attention_adaln
        audio_prompt_adaln_single → AdaLayerNormSingle(2048, coefficient=2) when cross_attention_adaln
        caption_projection      → PixArtAlphaTextProjection(3840, 4096)
        audio_caption_projection → PixArtAlphaTextProjection(3840, 2048)
        av_ca_video_scale_shift_adaln_single → AdaLayerNormSingle(4096, coefficient=4)
        av_ca_audio_scale_shift_adaln_single → AdaLayerNormSingle(2048, coefficient=4)
        av_ca_a2v_gate_adaln_single          → AdaLayerNormSingle(4096, coefficient=1)
        av_ca_v2a_gate_adaln_single          → AdaLayerNormSingle(2048, coefficient=1)
        transformer_blocks      → ModuleList of CausalAVTransformerBlock
        scale_shift_table       → Parameter([2, 4096])
        norm_out                → LayerNorm(4096, elementwise_affine=False)
        proj_out                → nn.Linear(4096, 128)
        audio_scale_shift_table → Parameter([2, 2048])
        audio_norm_out          → LayerNorm(2048, elementwise_affine=False)
        audio_proj_out          → nn.Linear(2048, 128)
    """

    def __init__(self, config: CausalLTXModelConfig):
        super().__init__()
        self.config = config
        self.cross_attention_adaln = config.cross_attention_adaln

        # Store key parameters for easy access
        self.timestep_scale_multiplier = config.timestep_scale_multiplier
        self.av_ca_timestep_scale_multiplier = config.av_ca_timestep_scale_multiplier
        adaln_coeff = adaln_embedding_coefficient(config.cross_attention_adaln)

        # === Patch Embedding (Linear, matching original) ===
        self.patchify_proj = nn.Linear(config.in_channels, config.video_dim, bias=True)
        self.audio_patchify_proj = nn.Linear(config.in_channels, config.audio_dim, bias=True)

        # === AdaLN Timestep Embedding ===
        # Main AdaLN: outputs [N, coeff*D] for per-block AdaLN + [N, D] embedded_timestep
        self.adaln_single = AdaLayerNormSingle(config.video_dim, embedding_coefficient=adaln_coeff)
        self.audio_adaln_single = AdaLayerNormSingle(config.audio_dim, embedding_coefficient=adaln_coeff)
        self.prompt_adaln_single = (
            AdaLayerNormSingle(config.video_dim, embedding_coefficient=2)
            if config.cross_attention_adaln else None
        )
        self.audio_prompt_adaln_single = (
            AdaLayerNormSingle(config.audio_dim, embedding_coefficient=2)
            if config.cross_attention_adaln else None
        )

        # === Caption (Text) Projection ===
        if config.caption_proj_before_connector:
            self.caption_projection = None
            self.audio_caption_projection = None
        else:
            self.caption_projection = PixArtAlphaTextProjection(
                in_features=config.caption_channels,
                hidden_size=config.video_dim,
            )
            self.audio_caption_projection = PixArtAlphaTextProjection(
                in_features=config.caption_channels,
                hidden_size=config.audio_dim,
            )

        # === Cross-Attention AdaLN (for A2V / V2A) ===
        # 4 additional AdaLN modules for cross-modal timestep conditioning
        self.av_ca_video_scale_shift_adaln_single = AdaLayerNormSingle(
            config.video_dim, embedding_coefficient=4,
        )
        self.av_ca_audio_scale_shift_adaln_single = AdaLayerNormSingle(
            config.audio_dim, embedding_coefficient=4,
        )
        self.av_ca_a2v_gate_adaln_single = AdaLayerNormSingle(
            config.video_dim, embedding_coefficient=1,
        )
        self.av_ca_v2a_gate_adaln_single = AdaLayerNormSingle(
            config.audio_dim, embedding_coefficient=1,
        )

        # === Transformer Blocks ===
        video_config = TransformerConfig(
            dim=config.video_dim,
            heads=config.video_heads,
            d_head=config.video_d_head,
            context_dim=config.cross_attention_dim,
            apply_gated_attention=config.apply_gated_attention,
            cross_attention_adaln=config.cross_attention_adaln,
        )

        audio_config = TransformerConfig(
            dim=config.audio_dim,
            heads=config.audio_heads,
            d_head=config.audio_d_head,
            context_dim=config.audio_cross_attention_dim,
            apply_gated_attention=config.apply_gated_attention,
            cross_attention_adaln=config.cross_attention_adaln,
        )

        # Name must be `transformer_blocks` to match original state_dict
        self.transformer_blocks = nn.ModuleList([
            CausalAVTransformerBlock(
                idx=i,
                video=video_config,
                audio=audio_config,
                rope_type=config.rope_type,
                norm_eps=config.norm_eps,
                apply_gated_attention=config.apply_gated_attention,
            )
            for i in range(config.num_layers)
        ])

        # === Output Layers (matching original names exactly) ===
        # Video output
        self.scale_shift_table = nn.Parameter(torch.empty(2, config.video_dim))
        self.norm_out = nn.LayerNorm(
            config.video_dim, elementwise_affine=False, eps=config.norm_eps
        )
        self.proj_out = nn.Linear(config.video_dim, config.out_channels)

        # Audio output
        self.audio_scale_shift_table = nn.Parameter(torch.empty(2, config.audio_dim))
        self.audio_norm_out = nn.LayerNorm(
            config.audio_dim, elementwise_affine=False, eps=config.norm_eps
        )
        self.audio_proj_out = nn.Linear(config.audio_dim, config.out_channels)

        # === Mask Builder ===
        self.mask_builder = AVCausalMaskBuilder(
            video_frame_seqlen=config.video_frame_seqlen,
            audio_frame_seqlen=config.audio_frame_seqlen,
            num_frame_per_block=config.num_frame_per_block,
            num_frame_per_block_first=config.num_frame_per_block_first,
        )

        # Gradient checkpointing
        self.gradient_checkpointing = False

    # ================================================================
    # Timestep Processing
    # ================================================================

    def _prepare_timestep(
        self,
        timestep: torch.Tensor,
        adaln: AdaLayerNormSingle,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare timestep embeddings via AdaLayerNormSingle.

        Matches TransformerArgsPreprocessor._prepare_timestep exactly.

        Args:
            timestep: [B] or [B, F] raw sigma values
            adaln: AdaLayerNormSingle module
            batch_size: Batch size
            hidden_dtype: Target dtype

        Returns:
            (timestep_6d, embedded_timestep):
                timestep_6d: [B, L, 6*D] for block AdaLN
                embedded_timestep: [B, L, D] for output layer
        """
        timestep = timestep * self.timestep_scale_multiplier
        timestep_6d, embedded_timestep = adaln(
            timestep.flatten(),
            hidden_dtype=hidden_dtype,
        )
        timestep_6d = timestep_6d.view(batch_size, -1, timestep_6d.shape[-1])
        embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.shape[-1])
        return timestep_6d, embedded_timestep

    def _prepare_prompt_timestep(
        self,
        sigma: torch.Tensor,
        prompt_adaln: AdaLayerNormSingle,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Prepare prompt AdaLN embeddings for text cross-attention (LTX-2.3)."""
        if sigma.ndim > 1:
            sigma = sigma[:, 0]
        prompt_timestep, _ = self._prepare_timestep(
            sigma, prompt_adaln, batch_size, hidden_dtype
        )
        return prompt_timestep

    def _prepare_cross_attention_timestep(
        self,
        timestep: torch.Tensor,
        cross_scale_shift_adaln: AdaLayerNormSingle,
        cross_gate_adaln: AdaLayerNormSingle,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare cross-attention timestep embeddings.

        Matches MultiModalTransformerArgsPreprocessor._prepare_cross_attention_timestep.

        Args:
            timestep: [B] or [B, F] raw sigma values
            cross_scale_shift_adaln: AdaLN for scale/shift (coefficient=4)
            cross_gate_adaln: AdaLN for gate (coefficient=1)
            batch_size: Batch size
            hidden_dtype: Target dtype

        Returns:
            (scale_shift_timestep, gate_timestep):
                scale_shift_timestep: [B, L, 4*D]
                gate_timestep: [B, L, D]
        """
        timestep_scaled = timestep * self.timestep_scale_multiplier
        av_ca_factor = self.av_ca_timestep_scale_multiplier / self.timestep_scale_multiplier

        scale_shift_timestep, _ = cross_scale_shift_adaln(
            timestep_scaled.flatten(),
            hidden_dtype=hidden_dtype,
        )
        scale_shift_timestep = scale_shift_timestep.view(
            batch_size, -1, scale_shift_timestep.shape[-1]
        )

        gate_timestep, _ = cross_gate_adaln(
            timestep_scaled.flatten() * av_ca_factor,
            hidden_dtype=hidden_dtype,
        )
        gate_timestep = gate_timestep.view(
            batch_size, -1, gate_timestep.shape[-1]
        )

        return scale_shift_timestep, gate_timestep

    def _prepare_context(
        self,
        context: torch.Tensor,
        projection: PixArtAlphaTextProjection,
        target_dim: int,
        batch_size: int,
    ) -> torch.Tensor:
        """Project and reshape text context.

        Args:
            context: [B, L_ctx, caption_channels] raw text embeddings
            projection: PixArtAlphaTextProjection module
            target_dim: Target hidden dimension
            batch_size: Batch size

        Returns:
            [B, L_ctx, target_dim] projected context
        """
        if projection is None:
            if context.shape[-1] != target_dim:
                raise ValueError(
                    f"Expected pre-projected context dim {target_dim}, got {context.shape[-1]}"
                )
            return context
        context = projection(context)
        context = context.view(batch_size, -1, target_dim)
        return context

    def _prepare_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        x_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Prepare attention mask (convert bool/int to float mask)."""
        if attention_mask is None or torch.is_floating_point(attention_mask):
            return attention_mask

        return (attention_mask - 1).to(x_dtype).reshape(
            (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
        ) * torch.finfo(x_dtype).max

    # ================================================================
    # Output Processing
    # ================================================================

    def _process_output(
        self,
        scale_shift_table: torch.Tensor,
        norm_out: nn.LayerNorm,
        proj_out: nn.Linear,
        x: torch.Tensor,
        embedded_timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Process output with timestep-conditioned modulation.

        Matches LTXModel._process_output exactly.

        Args:
            scale_shift_table: [2, D] learnable parameters
            norm_out: LayerNorm (elementwise_affine=False)
            proj_out: Linear projection to output channels
            x: [B, T, D] transformer output
            embedded_timestep: [B, L, D] from AdaLN

        Returns:
            [B, T, out_channels] projected output
        """
        scale_shift_values = (
            scale_shift_table[None, None].to(device=x.device, dtype=x.dtype)
            + embedded_timestep[:, :, None]
        )
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]

        x = norm_out(x)
        x = x * (1 + scale) + shift
        x = proj_out(x)
        return x

    # ================================================================
    # Forward Pass
    # ================================================================

    def forward(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        timesteps: torch.Tensor,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        video_context_mask: Optional[torch.Tensor] = None,
        audio_context_mask: Optional[torch.Tensor] = None,
        audio_timesteps: Optional[torch.Tensor] = None,
        masks: Optional[Dict[str, Any]] = None,
        # KV-cache path: when provided, dispatches to the incremental
        # forward_with_cache codepath. This MUST go through forward() so
        # that FSDP pre/post-forward hooks fire and unshard parameters.
        kv_caches: Optional[List[Dict[str, Any]]] = None,
        current_video_start_frame: int = 0,
        current_audio_start_frame: int = 0,
        video_text_cache_slot: Optional[int] = None,
        audio_text_cache_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        When ``kv_caches`` is provided, dispatches to the per-block KV-cache
        path (``forward_with_cache``). Otherwise runs the full-sequence path
        with optional block masks for causal training.

        Args:
            video_latent: [B, F_v, C, H, W] video latent
            audio_latent: [B, F_a, C] audio latent
            timesteps: [B] or [B, F_v] diffusion timesteps (sigma values)
            video_context: [B, L_ctx, caption_channels] video text context
            audio_context: [B, L_ctx, caption_channels] audio text context
            video_context_mask: Optional attention mask for video context
            audio_context_mask: Optional attention mask for audio context
            audio_timesteps: [B] or [B, F_a] audio timesteps (optional, defaults to video)
            masks: Pre-computed causal masks (from build_all_causal_masks)

        Returns:
            (video_velocity, audio_velocity): Velocity predictions
        """
        # === KV-cache dispatch (MUST go through forward() for FSDP) ===
        if kv_caches is not None:
            return self.forward_with_cache(
                video_latent=video_latent,
                audio_latent=audio_latent,
                timesteps=timesteps,
                video_context=video_context,
                audio_context=audio_context,
                kv_caches=kv_caches,
                current_video_start_frame=current_video_start_frame,
                current_audio_start_frame=current_audio_start_frame,
                video_context_mask=video_context_mask,
                audio_context_mask=audio_context_mask,
                audio_timesteps=audio_timesteps,
                video_text_cache_slot=video_text_cache_slot,
                audio_text_cache_slot=audio_text_cache_slot,
            )

        B = video_latent.shape[0]
        device = video_latent.device
        hidden_dtype = video_latent.dtype

        # === Patch Embedding ===
        # Video: [B, F, C, H, W] → patchify → [B, T, C] → project → [B, T, D]
        B_v, F_v, C_v, H_v, W_v = video_latent.shape
        video_flat = video_latent.permute(0, 2, 1, 3, 4)  # [B, C, F, H, W]
        video_flat = video_flat.reshape(B_v, C_v, -1).permute(0, 2, 1)  # [B, F*H*W, C]
        video_x = self.patchify_proj(video_flat)  # [B, T, D]
        video_grid_sizes = torch.tensor([F_v, H_v, W_v], device=device).unsqueeze(0)

        # Audio: [B, F_a, C] -> [B, F_a, audio_dim]
        audio_x = self.audio_patchify_proj(audio_latent)
        F_a_original = audio_x.shape[1]
        audio_grid_sizes = torch.tensor([F_a_original], device=device).unsqueeze(0)

        # === Context Projection ===
        video_ctx = self._prepare_context(
            video_context, self.caption_projection, self.config.video_dim, B
        )
        audio_ctx = self._prepare_context(
            audio_context, self.audio_caption_projection, self.config.audio_dim, B
        )

        # Prepare attention masks
        video_context_mask = self._prepare_attention_mask(video_context_mask, hidden_dtype)
        audio_context_mask = self._prepare_attention_mask(audio_context_mask, hidden_dtype)

        # === Timestep Embedding via AdaLayerNormSingle ===
        # Video timestep
        video_ts = timesteps  # [B] or [B, F_v]
        video_timestep_6d, video_embedded_ts = self._prepare_timestep(
            video_ts, self.adaln_single, B, hidden_dtype
        )

        # Audio timestep (defaults to video timestep if not provided)
        audio_ts = audio_timesteps if audio_timesteps is not None else timesteps

        audio_timestep_6d, audio_embedded_ts = self._prepare_timestep(
            audio_ts, self.audio_adaln_single, B, hidden_dtype
        )

        video_prompt_ts = None
        audio_prompt_ts = None
        if self.prompt_adaln_single is not None:
            video_prompt_ts = self._prepare_prompt_timestep(
                video_ts, self.prompt_adaln_single, B, hidden_dtype
            )
        if self.audio_prompt_adaln_single is not None:
            audio_prompt_ts = self._prepare_prompt_timestep(
                audio_ts, self.audio_prompt_adaln_single, B, hidden_dtype
            )

        # === Cross-Attention Timesteps ===
        video_cross_ss, video_cross_gate = self._prepare_cross_attention_timestep(
            video_ts,
            self.av_ca_video_scale_shift_adaln_single,
            self.av_ca_a2v_gate_adaln_single,
            B, hidden_dtype,
        )
        audio_cross_ss, audio_cross_gate = self._prepare_cross_attention_timestep(
            audio_ts,
            self.av_ca_audio_scale_shift_adaln_single,
            self.av_ca_v2a_gate_adaln_single,
            B, hidden_dtype,
        )

        # === Expand per-frame timestep embeddings to per-token ===
        # When timesteps is [B, F_v] (per-frame), AdaLN output is [B, F_v, *]
        # but transformer blocks need [B, F_v*H*W, *] (per-token).
        # When timesteps is [B] (scalar), output is [B, 1, *] which broadcasts.
        # Audio has 1 token/frame so no expansion needed.
        frame_seqlen = H_v * W_v
        video_timestep_6d = self._expand_per_frame_to_per_token(video_timestep_6d, frame_seqlen)
        video_embedded_ts = self._expand_per_frame_to_per_token(video_embedded_ts, frame_seqlen)
        video_cross_ss = self._expand_per_frame_to_per_token(video_cross_ss, frame_seqlen)
        video_cross_gate = self._expand_per_frame_to_per_token(video_cross_gate, frame_seqlen)

        # Reuse wrapper-provided masks whenever available. The wrapper already
        # builds them with the correct num_frame_per_block_first.
        if masks is None:
            num_video_frames = video_grid_sizes[0, 0].item()
            num_audio_frames = audio_grid_sizes[0, 0].item()
            mask_config = CausalMaskConfig(
                video_latent_fps=self.config.video_fps / 8.0,
                video_frame_seqlen=self.config.video_frame_seqlen,
                num_frame_per_block=self.config.num_frame_per_block,
                num_frame_per_block_first=self.config.num_frame_per_block_first,
            )
            masks = build_all_causal_masks(
                num_video_frames, num_audio_frames,
                config=mask_config,
                device=device,
            )

        # === Compute log-ratio scales for causal attention rescaling ===
        log_scales = None
        if self.config.enable_causal_log_rescale:
            blocks = compute_av_blocks(
                F_v,
                num_frame_per_block=self.config.num_frame_per_block,
                num_frame_per_block_first=self.config.num_frame_per_block_first,
                video_fps=self.config.video_fps,
            )
            log_scales = compute_causal_log_scales(
                blocks,
                video_frame_seqlen=self.config.video_frame_seqlen,
                audio_frame_seqlen=self.config.audio_frame_seqlen,
                device=device,
            )

        # === Precompute RoPE ===
        video_pe = causal_precompute_freqs_cis(
            video_grid_sizes, self.config.video_d_head * self.config.video_heads,
            theta=self.config.pe_theta, max_pos=list(self.config.pe_max_pos),
            start_frame=0, rope_type=self.config.rope_type,
            device=device, dtype=video_x.dtype, video_fps=self.config.video_fps,
        )

        audio_pe = causal_precompute_freqs_cis(
            audio_grid_sizes, self.config.audio_d_head * self.config.audio_heads,
            theta=self.config.pe_theta, max_pos=list(self.config.audio_pe_max_pos),
            start_frame=0, rope_type=self.config.rope_type,
            device=device, dtype=audio_x.dtype,
            is_audio=True,
        )

        # === Cross-attention RoPE ===
        # Match LTX-2 MultiModalTransformerArgsPreprocessor:
        #   cross_pe = precompute(modality.positions[:, 0:1, :])
        # i.e. temporal-only coords that are already per-token (no F→F*H*W expand).
        cross_pe_max_pos = max(
            self.config.pe_max_pos[0],
            self.config.audio_pe_max_pos[0],
        )
        video_cross_pe = causal_precompute_temporal_cross_freqs_cis(
            num_frames=F_v,
            tokens_per_frame=frame_seqlen,
            dim=self.config.audio_cross_attention_dim,
            theta=self.config.pe_theta,
            max_pos=[cross_pe_max_pos],
            start_frame=0,
            rope_type=self.config.rope_type,
            device=device,
            dtype=video_x.dtype,
            is_audio=False,
            num_attention_heads=self.config.audio_heads,
            video_fps=self.config.video_fps,
        )
        audio_cross_pe = causal_precompute_temporal_cross_freqs_cis(
            num_frames=F_a_original,
            tokens_per_frame=1,
            dim=self.config.audio_cross_attention_dim,
            theta=self.config.pe_theta,
            max_pos=[cross_pe_max_pos],
            start_frame=0,
            rope_type=self.config.rope_type,
            device=device,
            dtype=audio_x.dtype,
            is_audio=True,
            num_attention_heads=self.config.audio_heads,
        )

        # === Prepare Transformer Args ===
        video_args = CausalTransformerArgs(
            x=video_x,
            timesteps=video_timestep_6d,
            positional_embeddings=video_pe,
            context=video_ctx,
            context_mask=video_context_mask,
            prompt_timestep=video_prompt_ts,
            block_mask=masks.get('video_self'),
            cross_causal_mask=masks.get('a2v'),
            cross_positional_embeddings=video_cross_pe,
            cross_scale_shift_timestep=video_cross_ss,
            cross_gate_timestep=video_cross_gate,
            self_attn_log_scale=log_scales['video_self_scale'].to(hidden_dtype) if log_scales else None,
            cross_attn_log_scale=log_scales['a2v_scale'].to(hidden_dtype) if log_scales else None,
        )

        audio_args = CausalTransformerArgs(
            x=audio_x,
            timesteps=audio_timestep_6d,
            positional_embeddings=audio_pe,
            context=audio_ctx,
            context_mask=audio_context_mask,
            prompt_timestep=audio_prompt_ts,
            block_mask=masks.get('audio_self'),
            cross_causal_mask=masks.get('v2a'),
            cross_positional_embeddings=audio_cross_pe,
            cross_scale_shift_timestep=audio_cross_ss,
            cross_gate_timestep=audio_cross_gate,
            self_attn_log_scale=log_scales['audio_self_scale'].to(hidden_dtype) if log_scales else None,
            cross_attn_log_scale=log_scales['v2a_scale'].to(hidden_dtype) if log_scales else None,
        )

        # === Transformer Blocks ===
        for block in self.transformer_blocks:
            if self.gradient_checkpointing and self.training:
                video_args, audio_args = torch.utils.checkpoint.checkpoint(
                    block, video_args, audio_args,
                    use_reentrant=False,
                )
            else:
                video_args, audio_args = block(video_args, audio_args)

        # === Output Layer (with timestep conditioning) ===
        video_out = self._process_output(
            self.scale_shift_table, self.norm_out, self.proj_out,
            video_args.x, video_embedded_ts,
        )
        audio_out = self._process_output(
            self.audio_scale_shift_table, self.audio_norm_out, self.audio_proj_out,
            audio_args.x, audio_embedded_ts,
        )

        # === Unpatchify Video ===
        # [B, T, C] → [B, F, H, W, C] → [B, F, C, H, W]
        F, H, W = F_v, H_v, W_v
        C_out = self.config.out_channels
        video_out = video_out.reshape(B, F, H, W, C_out)
        video_out = video_out.permute(0, 1, 4, 2, 3)  # [B, F, C, H, W]

        return video_out, audio_out

    @staticmethod
    def _load_transformer_config_from_checkpoint(checkpoint_path: str) -> dict:
        """Read transformer metadata embedded in safetensors checkpoints."""
        if not checkpoint_path.endswith(".safetensors"):
            return {}
        import json
        from safetensors import safe_open

        with safe_open(checkpoint_path, framework="pt") as handle:
            metadata = handle.metadata() or {}
        try:
            config = json.loads(metadata.get("config", "{}"))
        except json.JSONDecodeError:
            return {}
        transformer_config = config.get("transformer", {})
        return transformer_config if isinstance(transformer_config, dict) else {}

    @classmethod
    def _resolve_config_from_checkpoint(
        cls,
        checkpoint_path: str,
        config: Optional[CausalLTXModelConfig],
    ) -> CausalLTXModelConfig:
        transformer_config = cls._load_transformer_config_from_checkpoint(checkpoint_path)
        if not transformer_config:
            return config or CausalLTXModelConfig()

        arch_config = CausalLTXModelConfig.from_transformer_config(transformer_config)
        if config is None:
            return arch_config

        return replace(
            config,
            num_layers=arch_config.num_layers,
            video_dim=arch_config.video_dim,
            audio_dim=arch_config.audio_dim,
            video_heads=arch_config.video_heads,
            audio_heads=arch_config.audio_heads,
            video_d_head=arch_config.video_d_head,
            audio_d_head=arch_config.audio_d_head,
            cross_attention_dim=arch_config.cross_attention_dim,
            audio_cross_attention_dim=arch_config.audio_cross_attention_dim,
            in_channels=arch_config.in_channels,
            out_channels=arch_config.out_channels,
            caption_channels=arch_config.caption_channels,
            caption_proj_before_connector=arch_config.caption_proj_before_connector,
            apply_gated_attention=arch_config.apply_gated_attention,
            cross_attention_adaln=arch_config.cross_attention_adaln,
            pe_theta=arch_config.pe_theta,
            pe_max_pos=arch_config.pe_max_pos,
            audio_pe_max_pos=arch_config.audio_pe_max_pos,
            timestep_scale_multiplier=arch_config.timestep_scale_multiplier,
            av_ca_timestep_scale_multiplier=arch_config.av_ca_timestep_scale_multiplier,
            norm_eps=arch_config.norm_eps,
            rope_type=arch_config.rope_type,
        )

    # ================================================================
    # Model Loading
    # ================================================================

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        config: Optional[CausalLTXModelConfig] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "CausalLTXModel":
        """
        Load model from pretrained LTX-2 checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
            config: Model configuration (uses defaults if None)
            device: Target device
            dtype: Model dtype

        Returns:
            Initialized CausalLTXModel with loaded weights
        """
        if config is None:
            config = CausalLTXModelConfig()
        config = cls._resolve_config_from_checkpoint(checkpoint_path, config)

        model = cls(config)
        model = model.to(device=device, dtype=dtype)

        # Load checkpoint
        if checkpoint_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            state_dict = load_file(checkpoint_path)
        else:
            state_dict = torch.load(checkpoint_path, map_location=device)

        # Forward-compatible: strip legacy audio_sink_tokens entry if present.
        for legacy_key in list(state_dict.keys()):
            if 'audio_sink_tokens' in legacy_key:
                state_dict.pop(legacy_key)

        # Load with strict=False to ignore mask_builder buffers.
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        expected_missing = ['mask_builder']
        real_missing = [
            key for key in missing
            if not any(pat in key for pat in expected_missing)
        ]
        if real_missing:
            raise RuntimeError(
                f"Missing keys in checkpoint: {real_missing[:10]}. "
                f"Total missing: {len(real_missing)}. "
                f"This likely means the checkpoint is incompatible with CausalLTXModel."
            )

        if unexpected:
            raise RuntimeError(
                f"Unexpected keys in checkpoint: {unexpected[:10]}. "
                f"Total unexpected: {len(unexpected)}. "
                f"This likely means the checkpoint is incompatible with CausalLTXModel."
            )

        return model

    @staticmethod
    def _expand_per_frame_to_per_token(
        per_frame: torch.Tensor,
        frame_seqlen: int,
    ) -> torch.Tensor:
        """Expand per-frame tensor to per-token by repeating each frame's value.

        When timesteps is [B, F] (per-frame), AdaLN outputs [B, F, D].
        But transformer blocks expect [B, F*H*W, D] (per-token).
        Each frame's H*W tokens share the same timestep embedding.

        When timesteps is [B] (scalar), AdaLN outputs [B, 1, D] which
        broadcasts naturally, so no expansion is needed.

        Args:
            per_frame: [B, F, D] per-frame values
            frame_seqlen: Number of tokens per frame (H*W for video, 1 for audio)

        Returns:
            [B, F*frame_seqlen, D] per-token values
        """
        if per_frame.shape[1] <= 1 or frame_seqlen <= 1:
            return per_frame
        B, F, D = per_frame.shape
        return (
            per_frame.unsqueeze(2)
            .expand(-1, -1, frame_seqlen, -1)
            .reshape(B, F * frame_seqlen, D)
        )

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory efficiency."""
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False

    # ================================================================
    # KV-cache Causal Inference / Self-Forcing Training
    # ================================================================

    def init_av_kv_caches(
        self,
        batch_size: int,
        max_video_frames: int,
        max_audio_frames: int,
        text_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        tether_config: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Allocate per-layer KV caches for causal AV generation.

        Each layer's cache contains 6 buffers:
          - video_self: video self-attention K/V (V_cache tokens)
          - audio_self: audio self-attention K/V (A_cache tokens)
          - a2v: cross-modal A2V K/V (audio K/V projected by A2V's to_k/to_v)
          - v2a: cross-modal V2A K/V (video K/V projected by V2A's to_k/to_v)
          - video_text: video-text crossattn cache (one-shot init)
          - audio_text: audio-text crossattn cache (one-shot init)

        When ``tether_config`` is set, temporal caches use a fixed
        sink/memory/recent budget instead of full-history buffers.
        """
        # Runtime attention modules are the source of truth here. Tensor
        # parallel inference keeps the architectural config global for RoPE
        # construction while each rank's attention module owns local heads.
        first_block = self.transformer_blocks[0]
        v_h, v_d = first_block.attn1.heads, first_block.attn1.dim_head
        a_h, a_d = first_block.audio_attn1.heads, first_block.audio_attn1.dim_head
        v_seq = self.config.video_frame_seqlen
        a_seq = self.config.audio_frame_seqlen
        sp_runtime = getattr(self, "_causal_sequence_parallel", None)
        if sp_runtime is not None:
            if tether_config is not None:
                raise ValueError("TetherCache is not yet compatible with causal sequence parallel inference")
            if v_seq % sp_runtime.world_size:
                raise ValueError(
                    f"video_frame_seqlen={v_seq} must divide SP={sp_runtime.world_size}"
                )
            # Video self and V2A caches contain only this rank's token shard.
            v_seq //= sp_runtime.world_size

        def _alloc_self(B, T, H, D):
            return {
                "k": torch.zeros(B, T, H, D, device=device, dtype=dtype),
                "v": torch.zeros(B, T, H, D, device=device, dtype=dtype),
                # Sequence length is control-plane metadata. A Python integer
                # avoids a GPU->CPU synchronization on every cache access.
                "end": 0,
            }

        def _alloc_text(B, T, H, D):
            return {
                "k": torch.zeros(B, T, H * D, device=device, dtype=dtype),
                "v": torch.zeros(B, T, H * D, device=device, dtype=dtype),
                "len": 0,
                "is_init": False,
            }

        if tether_config is not None:
            from ltx_causal.tethercache import (
                TetherRuntime,
                alloc_tether_slot,
            )

            def _fit_regions(k: int, s: int, m: int, r: int) -> tuple[int, int, int, int]:
                """Fit S/M/R into budget k (prefer keeping recent for chunk writes)."""
                k = max(1, int(k))
                r = min(max(1, int(r)), k)
                s = min(max(0, int(s)), max(0, k - r))
                m = k - s - r
                return k, s, m, r

            k_v, s_v, m_v, r_v = tether_config.video_geometry()
            k_a, s_a, m_a, r_a = tether_config.audio_geometry()
            k_v, s_v, m_v, r_v = _fit_regions(
                min(k_v, max_video_frames), s_v, m_v, r_v
            )
            k_a, s_a, m_a, r_a = _fit_regions(
                min(k_a, max_audio_frames), s_a, m_a, r_a
            )
            runtime = TetherRuntime()

            caches: List[Dict[str, Any]] = []
            for layer_idx in range(self.config.num_layers):
                tag = f"L{layer_idx}"
                caches.append({
                    "video_self": alloc_tether_slot(
                        batch_size, k_v, v_seq, v_h, v_d, device, dtype,
                        name=f"video_self_{tag}",
                        sink_size=s_v, memory_size=m_v, recent_size=r_v,
                        cfg=tether_config, runtime=runtime,
                    ),
                    "audio_self": alloc_tether_slot(
                        batch_size, k_a, a_seq, a_h, a_d, device, dtype,
                        name=f"audio_self_{tag}",
                        sink_size=s_a, memory_size=m_a, recent_size=r_a,
                        cfg=tether_config, runtime=runtime,
                    ),
                    "a2v": alloc_tether_slot(
                        batch_size, k_a, a_seq, a_h, a_d, device, dtype,
                        name=f"a2v_{tag}",
                        sink_size=s_a, memory_size=m_a, recent_size=r_a,
                        cfg=tether_config, runtime=runtime,
                    ),
                    "v2a": alloc_tether_slot(
                        batch_size, k_v, v_seq, a_h, a_d, device, dtype,
                        name=f"v2a_{tag}",
                        sink_size=s_v, memory_size=m_v, recent_size=r_v,
                        cfg=tether_config, runtime=runtime,
                    ),
                    "video_text": _alloc_text(batch_size, text_seq_len, v_h, v_d),
                    "audio_text": _alloc_text(batch_size, text_seq_len, a_h, a_d),
                    "tether_runtime": runtime,
                })
            return caches

        v_cache_tokens = max_video_frames * v_seq
        a_cache_tokens = max_audio_frames * a_seq

        caches = []
        for _ in range(self.config.num_layers):
            caches.append({
                "video_self": _alloc_self(batch_size, v_cache_tokens, v_h, v_d),
                "audio_self": _alloc_self(batch_size, a_cache_tokens, a_h, a_d),
                "a2v": _alloc_self(batch_size, a_cache_tokens, a_h, a_d),
                "v2a": _alloc_self(batch_size, v_cache_tokens, a_h, a_d),
                "video_text": _alloc_text(batch_size, text_seq_len, v_h, v_d),
                "audio_text": _alloc_text(batch_size, text_seq_len, a_h, a_d),
            })
        return caches

    def forward_with_cache(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        timesteps: torch.Tensor,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        kv_caches: List[Dict[str, Any]],
        current_video_start_frame: int,
        current_audio_start_frame: int,
        video_context_mask: Optional[torch.Tensor] = None,
        audio_context_mask: Optional[torch.Tensor] = None,
        audio_timesteps: Optional[torch.Tensor] = None,
        video_text_cache_slot: Optional[int] = None,
        audio_text_cache_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal autoregressive forward for ONE block, with KV caches.

        Inputs cover the CURRENT block only (block-shaped tensors):
          - video_latent: [B, F_v, C, H, W] for current block (e.g. F_v=4 or 3)
          - audio_latent: [B, F_a, C]       for current block (e.g. F_a=26 or 25)
          - timesteps:    [B] or [B, F_v]   sigma values
          - audio_timesteps: [B] or [B, F_a] (optional, defaults to timesteps)
          - kv_caches: list[num_layers] of cache dicts (allocated by init_av_kv_caches)
          - current_video_start_frame: where this video block starts in the global sequence
          - current_audio_start_frame: where this audio block starts in the global sequence

        Causality is enforced by the cache mechanism: each call writes the
        block's K/V at offsets [current_*_start_frame * frame_seqlen,
        current_*_start_frame * frame_seqlen + L_block) and reads the full
        cache up to the new end. Future tokens are simply not yet written.
        """
        B = video_latent.shape[0]
        device = video_latent.device
        hidden_dtype = video_latent.dtype

        # === Patch embed (current block only) ===
        B_v, F_v, C_v, H_v, W_v = video_latent.shape
        video_flat = video_latent.permute(0, 2, 1, 3, 4)  # [B, C, F, H, W]
        video_flat = video_flat.reshape(B_v, C_v, -1).permute(0, 2, 1)
        video_x = self.patchify_proj(video_flat)
        video_grid_sizes = torch.tensor([F_v, H_v, W_v], device=device).unsqueeze(0)

        audio_x = self.audio_patchify_proj(audio_latent)
        F_a = audio_x.shape[1]
        audio_grid_sizes = torch.tensor([F_a], device=device).unsqueeze(0)

        # === Context projection ===
        # The prompt is fixed for a realtime request. Keep these projections
        # in the request-owned KV cache instead of recomputing them five times
        # per generated block.
        request_cache = None
        if not self.training and kv_caches:
            request_cache = kv_caches[0].setdefault("_request_cache", {})
        projected_context = (
            request_cache.get("projected_context") if request_cache is not None else None
        )
        if projected_context is None:
            video_ctx = self._prepare_context(
                video_context, self.caption_projection, self.config.video_dim, B
            )
            audio_ctx = self._prepare_context(
                audio_context, self.audio_caption_projection, self.config.audio_dim, B
            )
            video_context_mask = self._prepare_attention_mask(video_context_mask, hidden_dtype)
            audio_context_mask = self._prepare_attention_mask(audio_context_mask, hidden_dtype)
            if request_cache is not None:
                request_cache["projected_context"] = (
                    video_ctx,
                    audio_ctx,
                    video_context_mask,
                    audio_context_mask,
                )
        else:
            (
                video_ctx,
                audio_ctx,
                video_context_mask,
                audio_context_mask,
            ) = projected_context

        frame_seqlen = H_v * W_v
        sp_runtime = getattr(self, "_causal_sequence_parallel", None)
        sp_size = sp_runtime.world_size if sp_runtime is not None else 1

        # === Timestep embeddings ===
        # Expanded video AdaLN tensors are tens of MB before SP sharding and
        # are identical for the same sigma slot. Cache their final sharded
        # form in the request instead of rebuilding it in all five forwards.
        conditioning_cache = (
            request_cache.setdefault("conditioning", {})
            if request_cache is not None else None
        )
        video_condition_key = (
            ("video", video_text_cache_slot, F_v, frame_seqlen, sp_size)
            if conditioning_cache is not None and video_text_cache_slot is not None
            else None
        )
        video_condition = (
            conditioning_cache.get(video_condition_key)
            if video_condition_key is not None else None
        )
        if video_condition is None:
            video_ts = timesteps
            video_timestep_6d, video_embedded_ts = self._prepare_timestep(
                video_ts, self.adaln_single, B, hidden_dtype
            )
            video_prompt_ts = (
                self._prepare_prompt_timestep(
                    video_ts, self.prompt_adaln_single, B, hidden_dtype
                )
                if self.prompt_adaln_single is not None else None
            )
            video_cross_ss, video_cross_gate = self._prepare_cross_attention_timestep(
                video_ts,
                self.av_ca_video_scale_shift_adaln_single,
                self.av_ca_a2v_gate_adaln_single,
                B, hidden_dtype,
            )
            video_timestep_6d = self._expand_per_frame_to_per_token(
                video_timestep_6d, frame_seqlen
            )
            video_embedded_ts = self._expand_per_frame_to_per_token(
                video_embedded_ts, frame_seqlen
            )
            video_cross_ss = self._expand_per_frame_to_per_token(
                video_cross_ss, frame_seqlen
            )
            video_cross_gate = self._expand_per_frame_to_per_token(
                video_cross_gate, frame_seqlen
            )
            if sp_runtime is not None:
                video_timestep_6d = sp_runtime.shard_sequence(video_timestep_6d)
                video_embedded_ts = sp_runtime.shard_sequence(video_embedded_ts)
                video_cross_ss = sp_runtime.shard_sequence(video_cross_ss)
                video_cross_gate = sp_runtime.shard_sequence(video_cross_gate)
            video_condition = (
                video_timestep_6d,
                video_embedded_ts,
                video_prompt_ts,
                video_cross_ss,
                video_cross_gate,
            )
            if video_condition_key is not None:
                conditioning_cache[video_condition_key] = video_condition
        else:
            (
                video_timestep_6d,
                video_embedded_ts,
                video_prompt_ts,
                video_cross_ss,
                video_cross_gate,
            ) = video_condition

        audio_condition_key = (
            ("audio", audio_text_cache_slot, F_a)
            if conditioning_cache is not None and audio_text_cache_slot is not None
            else None
        )
        audio_condition = (
            conditioning_cache.get(audio_condition_key)
            if audio_condition_key is not None else None
        )
        if audio_condition is None:
            audio_ts = audio_timesteps if audio_timesteps is not None else timesteps
            audio_timestep_6d, audio_embedded_ts = self._prepare_timestep(
                audio_ts, self.audio_adaln_single, B, hidden_dtype
            )
            audio_prompt_ts = (
                self._prepare_prompt_timestep(
                    audio_ts, self.audio_prompt_adaln_single, B, hidden_dtype
                )
                if self.audio_prompt_adaln_single is not None else None
            )
            audio_cross_ss, audio_cross_gate = self._prepare_cross_attention_timestep(
                audio_ts,
                self.av_ca_audio_scale_shift_adaln_single,
                self.av_ca_v2a_gate_adaln_single,
                B, hidden_dtype,
            )
            audio_condition = (
                audio_timestep_6d,
                audio_embedded_ts,
                audio_prompt_ts,
                audio_cross_ss,
                audio_cross_gate,
            )
            if audio_condition_key is not None:
                conditioning_cache[audio_condition_key] = audio_condition
        else:
            (
                audio_timestep_6d,
                audio_embedded_ts,
                audio_prompt_ts,
                audio_cross_ss,
                audio_cross_gate,
            ) = audio_condition

        # === RoPE for the current block ===
        # Position tensors depend on block geometry/start, not sigma, so all
        # five forwards of a block can share the exact same tensors.
        rope_cache = (
            request_cache.setdefault("rope", {}) if request_cache is not None else None
        )
        rope_key = (
            current_video_start_frame,
            current_audio_start_frame,
            F_v,
            F_a,
            H_v,
            W_v,
            sp_size,
        )
        rope_bundle = rope_cache.get(rope_key) if rope_cache is not None else None
        if rope_bundle is None:
            video_pe = causal_precompute_freqs_cis(
                video_grid_sizes, self.config.video_d_head * self.config.video_heads,
                theta=self.config.pe_theta, max_pos=list(self.config.pe_max_pos),
                start_frame=current_video_start_frame, rope_type=self.config.rope_type,
                device=device, dtype=video_x.dtype, video_fps=self.config.video_fps,
            )
            audio_pe = causal_precompute_freqs_cis(
                audio_grid_sizes, self.config.audio_d_head * self.config.audio_heads,
                theta=self.config.pe_theta, max_pos=list(self.config.audio_pe_max_pos),
                start_frame=current_audio_start_frame, rope_type=self.config.rope_type,
                device=device, dtype=audio_x.dtype,
                is_audio=True,
            )
            cross_pe_max_pos = max(
                self.config.pe_max_pos[0], self.config.audio_pe_max_pos[0]
            )
            video_cross_pe = causal_precompute_temporal_cross_freqs_cis(
                num_frames=F_v,
                tokens_per_frame=frame_seqlen,
                dim=self.config.audio_cross_attention_dim,
                theta=self.config.pe_theta,
                max_pos=[cross_pe_max_pos],
                start_frame=current_video_start_frame,
                rope_type=self.config.rope_type,
                device=device,
                dtype=video_x.dtype,
                is_audio=False,
                num_attention_heads=self.config.audio_heads,
                video_fps=self.config.video_fps,
            )
            audio_cross_pe = causal_precompute_temporal_cross_freqs_cis(
                num_frames=F_a,
                tokens_per_frame=1,
                dim=self.config.audio_cross_attention_dim,
                theta=self.config.pe_theta,
                max_pos=[cross_pe_max_pos],
                start_frame=current_audio_start_frame,
                rope_type=self.config.rope_type,
                device=device,
                dtype=audio_x.dtype,
                is_audio=True,
                num_attention_heads=self.config.audio_heads,
            )
            if sp_runtime is not None:
                video_pe = sp_runtime.shard_rope(video_pe)
                video_cross_pe = sp_runtime.shard_rope(video_cross_pe)
            rope_bundle = (video_pe, audio_pe, video_cross_pe, audio_cross_pe)
            if rope_cache is not None:
                rope_cache[rope_key] = rope_bundle
        else:
            video_pe, audio_pe, video_cross_pe, audio_cross_pe = rope_bundle

        # LTX-native sequence parallelism keeps the video residual sharded.
        if sp_runtime is not None:
            video_x = sp_runtime.shard_sequence(video_x)

        # === Build per-layer args with caches ===
        v_token_start = current_video_start_frame * self.config.video_frame_seqlen
        a_token_start = current_audio_start_frame * self.config.audio_frame_seqlen
        if sp_runtime is not None:
            if v_token_start % sp_runtime.world_size:
                raise ValueError(
                    f"video token start {v_token_start} must divide SP={sp_runtime.world_size}"
                )
            v_token_start //= sp_runtime.world_size

        # === Run transformer blocks with per-layer caches ===
        for layer_idx, block in enumerate(self.transformer_blocks):
            layer_caches = kv_caches[layer_idx]
            video_args = CausalTransformerArgs(
                x=video_x,
                timesteps=video_timestep_6d,
                positional_embeddings=video_pe,
                context=video_ctx,
                context_mask=video_context_mask,
                prompt_timestep=video_prompt_ts,
                cross_positional_embeddings=video_cross_pe,
                cross_scale_shift_timestep=video_cross_ss,
                cross_gate_timestep=video_cross_gate,
                kv_cache_self=layer_caches["video_self"],
                kv_cache_cross=layer_caches["a2v"],          # video's cross-modal Q reads audio K/V via A2V cache
                crossattn_cache_text=layer_caches["video_text"],
                text_cache_slot=video_text_cache_slot,
                current_token_start=v_token_start,
                cross_token_start=a_token_start,
            )
            audio_args = CausalTransformerArgs(
                x=audio_x,
                timesteps=audio_timestep_6d,
                positional_embeddings=audio_pe,
                context=audio_ctx,
                context_mask=audio_context_mask,
                prompt_timestep=audio_prompt_ts,
                cross_positional_embeddings=audio_cross_pe,
                cross_scale_shift_timestep=audio_cross_ss,
                cross_gate_timestep=audio_cross_gate,
                kv_cache_self=layer_caches["audio_self"],
                kv_cache_cross=layer_caches["v2a"],          # audio's cross-modal Q reads video K/V via V2A cache
                crossattn_cache_text=layer_caches["audio_text"],
                text_cache_slot=audio_text_cache_slot,
                current_token_start=a_token_start,
                cross_token_start=v_token_start,
            )

            # KV cache path: skip gradient checkpointing because in-place
            # cache writes are incompatible with recomputation.
            video_args, audio_args = block(video_args, audio_args)

            video_x = video_args.x
            audio_x = audio_args.x

        # === Output layer ===
        video_out = self._process_output(
            self.scale_shift_table, self.norm_out, self.proj_out,
            video_x, video_embedded_ts,
        )
        audio_out = self._process_output(
            self.audio_scale_shift_table, self.audio_norm_out, self.audio_proj_out,
            audio_x, audio_embedded_ts,
        )

        if sp_runtime is not None:
            video_out = sp_runtime.gather_sequence(video_out)

        # Unpatchify video
        video_out = video_out.reshape(B, F_v, H_v, W_v, self.config.out_channels)
        video_out = video_out.permute(0, 1, 4, 2, 3)
        return video_out, audio_out
