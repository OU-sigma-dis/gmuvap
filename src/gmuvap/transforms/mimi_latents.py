# SPDX-License-Identifier: Apache-2.0

"""Compute the pre-quantization 12.5 Hz continuous latents of kyutai/mimi from a 16 kHz waveform.

As in the official MuVAP implementation (``tap: latent`` of ``vap-role-mimi-12hz``), return the
quantizer input after the Mimi encoder, the encoder transformer, and the downsample. Loudness is
normalized with whole-recording statistics, as in the official loader (``normalize_loudness``).
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import math
from logging import getLogger

import torch
import torch.nn.functional as F
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from transformers import MimiModel

from gmuvap.transforms.mimi_resample import (
    UPSAMPLE,
    resample_to_mimi,
    resampling_kernel,
)

logger = getLogger(__name__)

MIMI_MODEL = "kyutai/mimi"
# Revision used to extract the VoxCeleb and AMI latents.
MIMI_REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
# One Mimi 12.5 Hz frame expressed in 16 kHz samples (80 ms).
FRAME_SAMPLES = 1280
# Normalization of the official loader: -25 dBFS RMS over the whole recording, gain up to 20 dB,
# peak up to 0.99.
TARGET_RMS_DBFS = -25.0
MAX_GAIN_DB = 20.0
PEAK_LIMIT = 0.99


@jaxtyped(typechecker=beartype)
def normalize_loudness(waveform: Float[Tensor, "batch samples"]) -> Float[Tensor, "batch samples"]:
    """As in the official MuVAP loader, remove the DC of each row and equalize loudness.

    The gain is the minimum of ``-25 dBFS / RMS``, ``20 dB``, and ``0.99 / peak``. Silent rows are
    returned as is.

    Args:
        waveform: ``[batch, samples]`` where each row is the waveform of one whole recording.

    Returns:
        Normalized waveform.
    """

    centred = waveform - waveform.mean(dim=-1, keepdim=True)
    rms = centred.square().mean(dim=-1, keepdim=True).sqrt()
    peak = centred.abs().amax(dim=-1, keepdim=True)
    gain = torch.minimum(
        10 ** (TARGET_RMS_DBFS / 20) / rms.clamp_min(1e-8),
        torch.minimum(
            torch.full_like(rms, 10 ** (MAX_GAIN_DB / 20)), PEAK_LIMIT / peak.clamp_min(1e-8)
        ),
    )
    gain = torch.where((rms <= 1e-8) | (peak <= 1e-8), torch.ones_like(gain), gain)
    return centred * gain


class MimiLatentEncoder(nn.Module):
    """Convert a 16 kHz waveform into 12.5 Hz continuous latents with the frozen Mimi encoder.

    The resampler FIR looks ``half / 3`` samples (about 2 ms) ahead on one side, so, as in the
    official implementation, the input is delayed by that amount to make it causal. Frame ``k`` is
    determined by audio up to ``1280 (k + 1)`` samples at 16 kHz.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, mimi: MimiModel) -> None:
        """
        Args:
            mimi: ``MimiModel``. Only the encoder side is kept, frozen.
        """

        super().__init__()
        self.encoder = mimi.encoder.requires_grad_(False)
        self.encoder_transformer = mimi.encoder_transformer.requires_grad_(False)
        self.downsample = mimi.downsample.requires_grad_(False)
        kernel, self.half = resampling_kernel()
        self.register_buffer("kernel", kernel, persistent=False)
        self.delay = math.ceil(self.half / UPSAMPLE)
        self.eval()

    @classmethod
    @jaxtyped(typechecker=beartype)
    def from_pretrained(
        cls, model: str = MIMI_MODEL, revision: str = MIMI_REVISION
    ) -> "MimiLatentEncoder":
        """Extract the encoder side from the pretrained Mimi."""

        mimi = MimiModel.from_pretrained(model, revision=revision)
        logger.info("Loaded Mimi encoder from %s@%s", model, revision)
        return cls(mimi)

    def train(self, mode: bool = True) -> "MimiLatentEncoder":
        # Always keep the frozen encoder in eval mode.
        return super().train(False)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, waveform: Float[Tensor, "batch samples"]
    ) -> Float[Tensor, "batch frames 512"]:
        """Convert a ``[batch, samples]`` 16 kHz waveform into ``[batch, samples / 1280, 512]``
        latents.

        Raises:
            ValueError: If the number of samples is not a multiple of 1280.
        """

        samples = waveform.shape[-1]
        if samples % FRAME_SAMPLES:
            raise ValueError(f"samples must be a multiple of {FRAME_SAMPLES}, got {samples}")
        with torch.no_grad(), torch.autocast(waveform.device.type, enabled=False):
            delayed = F.pad(waveform.float(), (self.delay, 0))[..., :samples]
            # (B, S) -> (B, 1, 1.5 S) -> (B, 512, S / 640) -> (B, 512, S / 1280)
            audio = resample_to_mimi(delayed, self.kernel, self.half)[:, None]
            hidden = self.encoder(audio)
            hidden = self.encoder_transformer(rearrange(hidden, "b d t -> b t d"))[0]
            latent = self.downsample(rearrange(hidden, "b t d -> b d t"))
        logger.debug("Encoded Mimi latents %s -> %s", tuple(waveform.shape), tuple(latent.shape))
        return rearrange(latent, "b d t -> b t d")

    @jaxtyped(typechecker=beartype)
    def encode_long(
        self, waveform: Float[Tensor, " samples"], chunk_frames: int, context_frames: int
    ) -> Float[Tensor, "frames 512"]:
        """Encode a long recording ``chunk_frames`` at a time, with ``context_frames`` of context
        prepended.

        The Mimi encoder transformer looks at the past 250 frames per layer (10 s at 25 Hz), but
        with 8 stacked layers the influence reaches further back. Note: a larger ``context_frames``
        brings the result closer to encoding without chunking.

        Args:
            waveform: 16 kHz single recording. The end is padded with silence to a multiple of 1280.
            chunk_frames: Number of frames output at a time.
            context_frames: Number of frames prepended to each chunk and then discarded.

        Returns:
            ``[ceil(samples / 1280), 512]`` latents.
        """

        frames = math.ceil(waveform.shape[-1] / FRAME_SAMPLES)
        padded = F.pad(waveform, (0, frames * FRAME_SAMPLES - waveform.shape[-1]))
        outputs = []
        for start in range(0, frames, chunk_frames):
            first = max(start - context_frames, 0)
            end = min(start + chunk_frames, frames)
            segment = padded[first * FRAME_SAMPLES : end * FRAME_SAMPLES]
            outputs.append(self(segment[None])[0, start - first :])
        return torch.cat(outputs)
