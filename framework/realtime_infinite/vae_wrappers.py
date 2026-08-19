"""Audio and video VAE wrappers used during live inference."""

from typing import Iterator, Optional

import torch
import torch.nn as nn

from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number


class VideoVAEWrapper(nn.Module):
    """
    Wrapper for the video VAE encoder and decoder.
    """

    def __init__(
        self,
        encoder=None,
        decoder=None,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Args:
            encoder: VideoEncoder instance (optional)
            decoder: VideoDecoder instance
            device: Target device
            dtype: Model dtype
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.dtype = dtype

    @staticmethod
    def _to_decoder_layout(latent: torch.Tensor) -> torch.Tensor:
        """Ensure latent is [B, C, F, H, W] for VideoDecoder."""
        # DMD / causal pipeline stores video as [B, F, C, H, W] where C=128.
        if latent.dim() == 5 and latent.shape[2] == 128:
            return latent.permute(0, 2, 1, 3, 4)
        return latent

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """
        Encode video to latent space.

        Args:
            video: Pixel video [B, C, F, H, W] in range [-1, 1]

        Returns:
            Latent [B, F', C_latent, H', W']
        """
        if self.encoder is None:
            raise ValueError("Encoder not initialized")

        return self.encoder(video)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to pixel space.

        Args:
            latent: Latent [B, F, C, H, W]

        Returns:
            Video [B, C, F_out, H_out, W_out] in range [-1, 1]
        """
        if self.decoder is None:
            raise ValueError("Decoder not initialized")

        return self.decoder(self._to_decoder_layout(latent))

    @torch.no_grad()
    def decode_to_pixel(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to pixel video for visualization.

        Args:
            latent: Latent [B, F, C, H, W]

        Returns:
            Video frames suitable for logging (normalized to [0, 1])
        """
        video = self.decode(latent)
        # Normalize from [-1, 1] to [0, 1]
        video = (video + 1) / 2
        video = video.clamp(0, 1)
        return video

    @torch.no_grad()
    def decode_video_chunks(
        self,
        latent: torch.Tensor,
        tiling_config: Optional[TilingConfig] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[torch.Tensor]:
        """Yield pixel-space chunks ``[F, H, W, C]`` in ``[0, 1]``.

        Uses LTX-2 ``VideoDecoder.decode_video`` with temporal/spatial tiling
        so long videos do not decode the full 3D volume in one shot.
        """
        if self.decoder is None:
            raise ValueError("Decoder not initialized")
        if tiling_config is None:
            tiling_config = TilingConfig.default()
        latent_bcfhw = self._to_decoder_layout(latent)
        yield from self.decoder.decode_video(
            latent_bcfhw, tiling_config=tiling_config, generator=generator
        )

    def video_chunks_number(
        self,
        latent: torch.Tensor,
        tiling_config: Optional[TilingConfig] = None,
    ) -> int:
        """Number of temporal chunks ``encode_video`` progress bar expects."""
        if tiling_config is None:
            tiling_config = TilingConfig.default()
        latent_bcfhw = self._to_decoder_layout(latent)
        # Pixel-frame count after VAE temporal upsample (x8 + 1).
        latent_frames = int(latent_bcfhw.shape[2])
        pixel_frames = 1 + (latent_frames - 1) * 8
        return get_video_chunks_number(pixel_frames, tiling_config)


class AudioVAEWrapper(nn.Module):
    """
    Wrapper for Audio VAE decoder and vocoder.

    Used for:
    - Decoding audio latents to mel spectrogram
    - Converting mel to waveform via vocoder
    """

    def __init__(
        self,
        decoder=None,
        vocoder=None,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Args:
            decoder: AudioDecoder instance
            vocoder: Vocoder instance
            device: Target device
            dtype: Model dtype
        """
        super().__init__()
        self.decoder = decoder
        self.vocoder = vocoder
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode audio latent to mel spectrogram.

        The DMD pipeline produces audio latents in the transformer's sequence
        format ``[B, T, C*F]`` (3D), but the ``AudioDecoder`` expects the VAE
        spatial format ``[B, C, T, F]`` (4D).  This method handles the
        conversion automatically using the decoder's ``z_channels`` and
        ``mel_bins`` attributes (set during checkpoint loading).

        Args:
            latent: Audio latent, either ``[B, T, C*F]`` (transformer) or
                    ``[B, C, T, F]`` (VAE).

        Returns:
            Mel spectrogram ``[B, out_ch, time, freq]``.
        """
        if self.decoder is None:
            raise ValueError("Decoder not initialized")

        # Reshape 3D transformer latent → 4D VAE latent when necessary.
        # The transformer stores audio as [B, T, C*F] where C=z_channels and
        # F=latent_mel_bins.  The AudioDecoder expects [B, C, T, F].
        # Note: decoder.mel_bins is the *output* spectrogram size (e.g. 64),
        # NOT the latent mel dimension.  The latent mel dim = CF // z_channels.
        if latent.dim() == 3:
            B, T, CF = latent.shape
            z_channels = getattr(self.decoder, "z_channels", None)

            if z_channels is not None:
                latent_mel = CF // z_channels  # e.g. 128 // 8 = 16
                # "b t (c f) -> b c t f"
                latent = latent.reshape(B, T, z_channels, latent_mel).permute(0, 2, 1, 3)
            else:
                raise ValueError(
                    f"Cannot reshape 3D audio latent {latent.shape} to 4D: "
                    "decoder is missing z_channels attribute."
                )

        return self.decoder(latent)

    @torch.no_grad()
    def decode_to_waveform(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode audio latent to waveform.

        Args:
            latent: Audio latent [B, F, C]

        Returns:
            Waveform [B, 1, samples]
        """
        mel = self.decode(latent)

        if self.vocoder is None:
            raise ValueError("Vocoder not initialized")

        # Cast to float32 after vocoder to match the original LTX-2 pipeline's
        # decode_audio() behavior (audio_vae.py:479). The vocoder's 240x upsampling
        # chain amplifies bfloat16 quantization errors into audible high-frequency
        # noise; float32 output prevents this.
        return self.vocoder(mel).float()


def create_vae_wrappers(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    registry=None,
) -> tuple[VideoVAEWrapper, AudioVAEWrapper]:
    """
    Factory function to create VAE wrappers from checkpoint.

    Args:
        checkpoint_path: Path to LTX-2 checkpoint
        device: Target device
        dtype: Model dtype

    Returns:
        Tuple of (VideoVAEWrapper, AudioVAEWrapper)
    """
    from realtime_infinite.model_loaders import load_audio_vae_parts, load_video_vae_parts

    video_encoder, video_decoder = load_video_vae_parts(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=dtype,
        registry=registry,
        load_encoder=True,
        load_decoder=True,
    )
    audio_decoder, vocoder = load_audio_vae_parts(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=dtype,
        registry=registry,
    )

    video_vae = VideoVAEWrapper(
        encoder=video_encoder,
        decoder=video_decoder,
        device=device,
        dtype=dtype,
    )

    audio_vae = AudioVAEWrapper(
        decoder=audio_decoder,
        vocoder=vocoder,
        device=device,
        dtype=dtype,
    )

    return video_vae, audio_vae
