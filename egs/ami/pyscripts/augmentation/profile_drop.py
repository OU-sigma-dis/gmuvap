# SPDX-License-Identifier: Apache-2.0

"""Invalidate a speaker's profile from the start of the window up to some point (simulating the
start-up phase in which a profile becomes available only partway through).

The profile at invalidated times is the zero vector, and the valid mask is also cleared. This is the
same state as a speaker who has no profile yet at inference.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from jaxtyping import Bool, jaxtyped
from torch import Tensor


@jaxtyped(typechecker=beartype)
def training_profile_drops(
    present: Bool[Tensor, "batch speakers"],
    frames: int,
    prob: float,
    end_range: tuple[int, int],
    generator: torch.Generator | None = None,
) -> Bool[Tensor, "batch speakers frames"]:
    """With probability ``prob`` per window, invalidate the profiles of some speakers from the
    window start up to a random time.

    The number of affected speakers is chosen uniformly from 1 up to the number of present speakers,
    and those speakers are chosen at random from the present ones. The end of the invalidated
    interval is chosen uniformly from ``end_range`` (the loss interval), so the loss interval always
    contains times without a profile. If the end is the end of the interval, the profile is invalid
    throughout the loss interval.

    Args:
        present: ``[batch, speakers]`` speakers that are present.
        frames: Number of frames in the window.
        prob: Probability of a window having its profiles dropped.
        end_range: Range of the end of the invalidated interval (start and end of the loss interval,
            inclusive).
        generator: Random number generator.

    Returns:
        ``[batch, speakers, frames]`` times at which the profile is invalidated.
    """

    batch, speakers = present.shape
    chosen_window = torch.rand(batch, generator=generator) < prob
    # In each window, choose the number to drop uniformly from 1 to the number of present speakers,
    # and pick present speakers in ascending order of random values.
    present_count = present.sum(dim=1)
    count = (torch.rand(batch, generator=generator) * present_count).long() + 1
    order = torch.rand(batch, speakers, generator=generator).masked_fill(~present, 2.0)
    selected = order.argsort(dim=1).argsort(dim=1) < count[:, None]
    # (B, S) end of the invalidated interval. Chosen uniformly from end_range (inclusive).
    first, last = end_range
    lengths = first + (torch.rand(batch, speakers, generator=generator) * (last - first + 1)).long()
    # (B, S, 1) and (T,) -> (B, S, T)
    before = torch.arange(frames) < lengths[..., None]
    return before & (chosen_window[:, None] & selected)[..., None]
