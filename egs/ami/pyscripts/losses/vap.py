# SPDX-License-Identifier: Apache-2.0

"""Training targets of MuVAP (SVAP bins and GVAP Role-Relative Projection classes) and the loss.

As in the official implementation (``ProjectionWindow`` of Haotian-Qi/MuVAP), a bin is 1 if speech
occurs in at least half of its frames.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from einops import rearrange, repeat
from jaxtyping import Bool, Float, Int, jaxtyped
from torch import Tensor
from torch.nn import functional as F

from gmuvap.functional.projection import (
    PROJECTION_BIN_FRAMES,
    PROJECTION_FRAMES,
    ROLE_BITS,
    ROLE_FUTURE_FRAMES,
    ROLE_HISTORY_FRAMES,
)

# Number of frames after t needed to build the SVAP and GVAP labels at time t.
LOOKAHEAD_FRAMES = max(PROJECTION_FRAMES - 1, sum(ROLE_FUTURE_FRAMES))


@jaxtyped(typechecker=beartype)
def _window_counts(
    activity: Bool[Tensor, "batch speakers frames"], offsets: list[tuple[int, int]]
) -> Int[Tensor, "batch speakers frames bins"]:
    """Count speech frames in ``[t + start, t + end)`` at each ``t`` (0 outside the sequence)."""

    frames = activity.shape[-1]
    # (B, S, T) -> (B, S, 1 + T). The leading 0 represents "cumulative sum up to time -1".
    cumulative = F.pad(activity.long().cumsum(dim=-1), (1, 0))
    positions = torch.arange(frames, device=activity.device)
    counts = []
    for start, end in offsets:
        lower = (positions + start).clamp(0, frames)
        upper = (positions + end).clamp(0, frames)
        counts.append(cumulative[..., upper] - cumulative[..., lower])
    return torch.stack(counts, dim=-1)


@jaxtyped(typechecker=beartype)
def projection_bins(
    activity: Bool[Tensor, "batch speakers frames"],
) -> tuple[Bool[Tensor, "batch speakers frames 4"], Bool[Tensor, " frames"]]:
    """SVAP target: whether each speaker speaks in the 4 bins from each time.

    As in the official implementation (``ProjectionWindow`` without history bins), the bins at time
    ``t`` start at time ``t`` itself.

    Args:
        activity: ``[batch, speakers, frames]`` per-speaker speech activity.

    Returns:
        ``[batch, speakers, frames, 4]`` bin labels, and a ``[frames]`` valid mask indicating
        times whose future 2 s fits within the sequence. Labels at invalid times are
        ``False``.
    """

    offsets, start = [], 0
    for size in PROJECTION_BIN_FRAMES:
        offsets.append((start, start + size))
        start += size
    sizes = torch.tensor(PROJECTION_BIN_FRAMES, device=activity.device)
    valid = torch.arange(activity.shape[-1], device=activity.device) + PROJECTION_FRAMES
    valid = valid <= activity.shape[-1]
    # Labels at times whose future extends beyond the sequence are False. (T,) -> (T, 1)
    bins = (_window_counts(activity, offsets) * 2 >= sizes) & valid[:, None]
    return bins, valid


@jaxtyped(typechecker=beartype)
def role_relative_classes(
    activity: Bool[Tensor, "batch speakers frames"],
    present: Bool[Tensor, "batch speakers"],
) -> tuple[Int[Tensor, "batch frames"], Bool[Tensor, " frames"]]:
    """GVAP target: compute the 136 Role-Relative Projection classes.

    As in the official implementation's ``ProjectionWindow._rank_roles``, roles are decided from the
    4 bits of each speaker [past 2 bins (including ``t``), future 2 bins (from ``t + 1``)] using the
    speech amount weighted by bin length. The current holder is the speaker with the largest past
    speech amount (ties broken by future speech amount). The next holder is the runner-up in that
    ranking if its past speech amount equals the current holder's, otherwise the one among the
    remaining with the largest future speech amount (ties broken by past speech amount). If still
    tied, the smaller index is chosen. The pair of 4-bit values of the two speakers is mapped to 136
    classes, treating swapping the two as identical.

    Args:
        activity: ``[batch, speakers, frames]`` per-speaker speech activity.
        present: ``[batch, speakers]`` speakers that are present (2 or more).

    Returns:
        ``[batch, frames]`` classes, and a ``[frames]`` valid mask indicating times whose past and
        future bins fit within the sequence.
    """

    history = sum(ROLE_HISTORY_FRAMES)
    future = sum(ROLE_FUTURE_FRAMES)
    offsets = [(1 - history, 1 - ROLE_HISTORY_FRAMES[1]), (1 - ROLE_HISTORY_FRAMES[1], 1)]
    offsets += [(1, 1 + ROLE_FUTURE_FRAMES[0]), (1 + ROLE_FUTURE_FRAMES[0], 1 + future)]
    sizes = torch.tensor([*ROLE_HISTORY_FRAMES, *ROLE_FUTURE_FRAMES], device=activity.device)
    # (B, S, T, 4). From the most significant bit: older past bin, newer past bin, 2 future bins.
    bits = (_window_counts(activity, offsets) * 2 >= sizes).long()
    weights = 2 ** torch.arange(ROLE_BITS - 1, -1, -1, device=activity.device)
    patterns = (bits * weights).sum(dim=-1)
    # Speech amount weighted by bin length (in frames). Proportional to the official
    # implementation's weights in seconds. (B, S, T)
    past = (bits[..., :2] * sizes[:2]).sum(dim=-1)
    upcoming = (bits[..., 2:] * sizes[2:]).sum(dim=-1)
    # Multiply the primary key by (max of the secondary key + 1) to compare lexicographically.
    # Absent speakers are set to -1 so they are not chosen.
    absent = rearrange(~present, "b s -> b s 1")
    by_history = (past * (future + 1) + upcoming).masked_fill(absent, -1)
    by_future = (upcoming * (history + 1) + past).masked_fill(absent, -1)
    current = by_history.argmax(dim=1, keepdim=True)
    runner_up = by_history.scatter(1, current, -2).argmax(dim=1, keepdim=True)
    tied = past.gather(1, current) == past.gather(1, runner_up)
    following = by_future.scatter(1, current, -2).argmax(dim=1, keepdim=True)
    following = torch.where(tied, runner_up, following)
    # (B, S, T) -> (B, T)
    first = patterns.gather(1, current)[:, 0]
    second = patterns.gather(1, following)[:, 0]
    low, high = torch.minimum(first, second), torch.maximum(first, second)
    # Number unordered pairs (low <= high) from 0 (same numbering as the fold in the official
    # implementation).
    classes = low * 2**ROLE_BITS - low * (low - 1) // 2 + (high - low)
    frames = torch.arange(activity.shape[-1], device=activity.device)
    valid = (frames >= history - 1) & (frames + future < activity.shape[-1])
    return classes, valid


@jaxtyped(typechecker=beartype)
def muvap_loss(
    global_logits: Float[Tensor, "batch frames 136"],
    speaker_logits: Float[Tensor, "batch speakers frames 4"],
    activity_logits: Float[Tensor, "batch speakers frames"] | None,
    activity: Bool[Tensor, "batch speakers frames"],
    present: Bool[Tensor, "batch speakers"],
    start: int = 0,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""]]:
    """Compute the GVAP cross-entropy, the SVAP BCE, the current-speech BCE, and their sum.

    As in the official, GVAP is averaged over time and SVAP over (time, speaker, bin). The official
    excludes SVAP of speakers whose faces are not visible, but here speech activity labels exist for
    everyone, so all present speakers are included. Times before ``start`` (the prefix given only as
    context) and times whose label bins extend beyond the sequence are excluded. Labels are built
    from the whole sequence, so speech before ``start`` is also used in the GVAP past bins.

    Args:
        global_logits: GVAP logits from ``MuVAP.forward``.
        speaker_logits: SVAP logits from ``MuVAP.forward``.
        activity_logits: Current-speech logits from ``MuVAP.forward``. If ``None`` (no head), the
            current-speech BCE is 0 and, as in the official, training uses only GVAP and SVAP.
        activity: ``[batch, speakers, frames]`` speech activity of each speaker.
        present: ``[batch, speakers]`` speakers that are present (2 or more).
        start: First time included in the loss.

    Returns:
        Total loss, GVAP cross-entropy, SVAP BCE, and current-speech BCE (the last 3 have no
        gradient).
    """

    frames = activity.shape[-1]
    included = torch.arange(frames, device=activity.device) >= start
    classes, role_valid = role_relative_classes(activity, present)
    role_valid = role_valid & included
    gvap = global_logits.new_zeros(())
    if role_valid.any():
        # (B, T, 136) -> (B * T', 136). Only times whose past and future fit within the sequence.
        gvap = F.cross_entropy(
            global_logits[:, role_valid].float().flatten(0, 1), classes[:, role_valid].flatten()
        )
    bins, bin_valid = projection_bins(activity)
    # (B, S) & (T,) -> (B, S, T)
    mask = present[:, :, None] & (bin_valid & included)[None, None, :]
    elements = F.binary_cross_entropy_with_logits(
        speaker_logits.float(), bins.float(), reduction="none"
    ).mean(dim=-1)
    svap = (elements * mask).sum() / mask.sum().clamp_min(1)
    bce = svap.new_zeros(())
    if activity_logits is not None:
        activity_mask = repeat(present, "b s -> b s t", t=frames) & included
        bce = F.binary_cross_entropy_with_logits(
            activity_logits.float()[activity_mask], activity.float()[activity_mask]
        )
    return gvap + svap + bce, gvap.detach(), svap.detach(), bce.detach()
