# SPDX-License-Identifier: Apache-2.0

"""Windowed-sinc rational-ratio conversion of a 16 kHz waveform to 24 kHz, the Mimi input rate."""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
import torch.nn.functional as F
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor

MIMI_SAMPLE_RATE = 24_000
# Rational ratio for 16 kHz -> 24 kHz.
UPSAMPLE = 3
DOWNSAMPLE = 2
# Note: One-sided zero-crossing count and beta of the windowed sinc (Kaiser). SNR is above 100 dB
# for 1–4 kHz sine waves at 16 kHz and about 63 dB at 7 kHz (cutoff at 7.6 kHz). It is a non-causal
# filter that looks about 4 ms ahead on one side, but this is acceptable since it is preprocessing.
RESAMPLE_ZERO_CROSSINGS = 32
RESAMPLE_BETA = 8.6
RESAMPLE_ROLLOFF = 0.95


@jaxtyped(typechecker=beartype)
def resampling_kernel() -> tuple[Float[Tensor, "taps"], int]:  # noqa: F821
    """Return the low-pass FIR at 48 kHz used for the conversion to 24 kHz, and its one-sided
    length."""

    cutoff = RESAMPLE_ROLLOFF * 0.5 / UPSAMPLE
    half = int(RESAMPLE_ZERO_CROSSINGS / (2 * cutoff))
    n = torch.arange(-half, half + 1, dtype=torch.float64)
    window = torch.kaiser_window(
        2 * half + 1, periodic=False, beta=RESAMPLE_BETA, dtype=torch.float64
    )
    # Compensate for the amplitude lost by zero insertion with a factor of UPSAMPLE.
    kernel = 2 * cutoff * torch.sinc(2 * cutoff * n) * window * UPSAMPLE
    return kernel.float(), half


@jaxtyped(typechecker=beartype)
def resample_to_mimi(
    waveform: Float[Tensor, "batch samples"],
    kernel: Float[Tensor, "taps"],  # noqa: F821
    half: int,
) -> Float[Tensor, "batch resampled"]:
    """Convert a 16 kHz waveform to 24 kHz by zero insertion, low-pass filtering, and decimation.

    Args:
        waveform: 16 kHz waveform. The number of samples must be even.
        kernel: FIR from ``resampling_kernel``. Place it on the same device as ``waveform``.
        half: One-sided length of the FIR.

    Returns:
        24 kHz waveform of 1.5 times the length.
    """

    # (B, S) -> (B, S, 3) -> (B, 1, 3S)
    stuffed = F.pad(waveform[..., None], (0, UPSAMPLE - 1))
    stuffed = rearrange(stuffed, "batch samples phase -> batch 1 (samples phase)")
    # (B, 1, 3S) -> (B, 1, 1.5S) -> (B, 1.5S)
    resampled = F.conv1d(stuffed, kernel[None, None], stride=DOWNSAMPLE, padding=half)
    return resampled[:, 0]
