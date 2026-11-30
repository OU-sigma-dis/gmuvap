# SPDX-License-Identifier: Apache-2.0

"""Input contract for the Mimi features and guide shared by the speaker embedding models."""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor

# Dimensionality and frame rate (80 ms) of the continuous features restored by the kyutai/mimi
# quantizer.
MIMI_FEATURE_DIM = 512
MIMI_FRAME_RATE = 12.5
# Number of guide channels (target, non-target).
GUIDE_DIM = 2


@jaxtyped(typechecker=beartype)
def validate_guide(
    features: Float[Tensor, "batch frames feature_dim"],
    guide: Float[Tensor, "batch guide_channels guide_frames"] | None,
) -> Float[Tensor, "batch 2 frames"]:
    """Validate the target / non-target guide aligned to the feature frames.

    The guide is never implicitly padded, cropped, or resampled. Channel 0 represents target and
    channel 1 non-target speech regions, with ``[0, 0]`` meaning silence and ``[1, 1]`` meaning
    overlapping speech.

    Args:
        features: ``[batch, frames, feature_dim]`` features.
        guide: ``[batch, 2, frames]`` candidate guide that is expected to have this shape.

    Returns:
        Validated guide (the input is returned as is).

    Raises:
        ValueError: If the guide is missing, has a frame mismatch, is on a different device, is not
            float32, or is not binary.
    """

    if guide is None:
        raise ValueError("guided model requires a guide")
    expected_shape = (features.shape[0], GUIDE_DIM, features.shape[1])
    if tuple(guide.shape) != expected_shape:
        raise ValueError(f"guide shape must be {expected_shape}, got {tuple(guide.shape)}")
    if guide.dtype != torch.float32:
        raise ValueError(f"guide dtype must be torch.float32, got {guide.dtype}")
    if guide.device != features.device:
        raise ValueError(f"guide must be on {features.device}, got {guide.device}")
    if not torch.all((guide == 0.0) | (guide == 1.0)):
        raise ValueError("guide values must be binary (0 or 1)")
    return guide
