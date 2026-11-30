# SPDX-License-Identifier: Apache-2.0

"""Cumulative statistics over target regions only, without referencing future frames.

The output at time ``t`` depends only on inputs at times up to ``t``. To avoid loss of significance
in cumulative sums over long sequences, accumulation is done in float64 and then cast back to the
input dtype.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor


@jaxtyped(typechecker=beartype)
def cumulative_target_mean(
    inputs: Float[Tensor, "batch frames channels"],
    target: Float[Tensor, "batch frames"],
    past_sum: Float[Tensor, "batch channels"] | None = None,
    past_count: Float[Tensor, "batch"] | None = None,
) -> tuple[Float[Tensor, "batch frames channels"], Bool[Tensor, "batch frames"]]:
    """Compute the cumulative mean using only the target frames up to each time.

    The mean can be computed in pieces. If the sum and frame count of the past segment are kept, the
    value at each time of the following segment is
    ``(past sum + in-segment cumulative sum) / (past count + in-segment cumulative count)``.

    Args:
        inputs: ``[batch, frames, channels]`` values.
        target: ``[batch, frames]`` binary target mask.
        past_sum: ``[batch, channels]`` sum of values of target frames before this segment.
        past_count: ``[batch]`` number of target frames before this segment. Given together with
            ``past_sum``, it yields a cumulative mean continuing from before the segment.

    Returns:
        ``[batch, frames, channels]`` cumulative target mean, and a ``[batch, frames]`` validity
        mask indicating that there is at least one target frame up to that time (including the past
        count). The value at invalid times is 0.

    Raises:
        ValueError: If only one of ``past_sum`` and ``past_count`` is given.
    """

    if (past_sum is None) != (past_count is None):
        raise ValueError("past_sum and past_count must be given together")

    # (B, T) -> (B, T, 1)
    target_mask = target[..., None].double()
    counts = target_mask.cumsum(dim=1)
    sums = (inputs.double() * target_mask).cumsum(dim=1)
    if past_sum is not None:
        # (B, C) -> (B, 1, C), (B,) -> (B, 1, 1)
        sums = sums + past_sum.double()[:, None]
        counts = counts + past_count.double()[:, None, None]
    # At times when no target has appeared yet, sums is also 0, so clamp count to 1 and return 0.
    mean = (sums / counts.clamp_min(1.0)).to(inputs.dtype)
    return mean, counts[..., 0] > 0
