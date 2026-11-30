# SPDX-License-Identifier: Apache-2.0

"""Drop speakers' faces (simulating hands covering the face, looking away, leaving the frame, and
face detection failures).

In training, each window selects one of: drop nothing, drop each speaker's face over a few short
intervals, or drop some speakers' faces at all times (simulating long dropouts or participants not
on camera). Evaluation drops a fixed fraction of the window as one contiguous interval.

The ASD embeddings at dropped times are replaced with the embedding computed with everyone's face
blanked, and treated as the face being not visible (same handling as the blank face and
``visual_mask`` of the official MuVAP).
"""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor

# Mimi frame rate (Hz).
FRAME_RATE = 12.5


@jaxtyped(typechecker=beartype)
def drop_spans(
    fractions: Float[Tensor, "batch speakers"],
    frames: int,
    generator: torch.Generator | None = None,
) -> Bool[Tensor, "batch speakers frames"]:
    """For each speaker, choose a contiguous interval of length ``fractions`` of the window at a
    random position.

    Args:
        fractions: ``[batch, speakers]`` fraction of the window to drop (0-1).
        frames: Number of frames in the window.
        generator: Random number generator for interval positions.

    Returns:
        ``[batch, speakers, frames]`` times to drop.
    """

    lengths = (fractions.clamp(0, 1) * frames).round().long()
    # (B, S) start positions chosen uniformly from [0, frames - length].
    room = frames - lengths + 1
    starts = (torch.rand(fractions.shape, generator=generator) * room).long()
    positions = torch.arange(frames)
    return (positions >= starts[..., None]) & (positions < (starts + lengths)[..., None])


@jaxtyped(typechecker=beartype)
def short_drops(
    shape: tuple[int, int],
    frames: int,
    count: tuple[int, int],
    seconds: tuple[float, float],
    generator: torch.Generator | None = None,
) -> Bool[Tensor, "batch speakers frames"]:
    """For each speaker, choose short intervals at random positions, a number of times within the
    ``count`` range.

    Args:
        shape: ``(batch, speakers)``.
        frames: Number of frames in the window.
        count: Range of the number of intervals per speaker (inclusive).
        seconds: Range of the length of one interval (uniform, at least 1 frame at 12.5 Hz).
        generator: Random number generator.

    Returns:
        ``[batch, speakers, frames]`` times to drop. Intervals may overlap.
    """

    batch, speakers = shape
    dropped = torch.zeros(batch, speakers, frames, dtype=torch.bool)
    for b in range(batch):
        for s in range(speakers):
            n = int(torch.randint(count[0], count[1] + 1, (), generator=generator))
            lengths = torch.empty(n).uniform_(*seconds, generator=generator) * FRAME_RATE
            lengths = lengths.round().long().clamp_min(1)
            starts = (torch.rand(n, generator=generator) * (frames - lengths + 1)).long()
            for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
                dropped[b, s, start : start + length] = True
    return dropped


@jaxtyped(typechecker=beartype)
def training_drops(
    present: Bool[Tensor, "batch speakers"],
    frames: int,
    short_prob: float,
    subset_prob: float,
    count: tuple[int, int],
    seconds: tuple[float, float],
    generator: torch.Generator | None = None,
) -> Bool[Tensor, "batch speakers frames"]:
    """For each window, drop some speakers' faces at all times with ``subset_prob``, or short
    intervals with ``short_prob``.

    The number of affected speakers is chosen uniformly from 1 up to the number of present speakers,
    and those speakers are chosen at random from the present ones (possibly all). The remaining
    ``1 - short_prob - subset_prob`` of windows drop nothing.

    Args:
        present: ``[batch, speakers]`` speakers that are present.
        frames: Number of frames in the window.
        short_prob: Probability of a window in which each speaker's face is dropped by
            ``short_drops``.
        subset_prob: Probability of a window in which some speakers' faces are dropped at all times.
        count: Range of the number of intervals for ``short_drops``.
        seconds: Range of the interval length for ``short_drops``.
        generator: Random number generator.

    Returns:
        ``[batch, speakers, frames]`` times to drop.
    """

    batch, speakers = present.shape
    draw = torch.rand(batch, generator=generator)[:, None, None]
    subset = draw < subset_prob
    short = (draw >= subset_prob) & (draw < subset_prob + short_prob)
    # In each window, choose the number to drop uniformly from 1 to the number of present speakers,
    # and pick present speakers in ascending order of random values.
    present_count = present.sum(dim=1)
    chosen = (torch.rand(batch, generator=generator) * present_count).long() + 1
    order = torch.rand(batch, speakers, generator=generator).masked_fill(~present, 2.0)
    rank = order.argsort(dim=1).argsort(dim=1)
    # (B, S) -> (B, S, 1)
    selected = (rank < chosen[:, None])[..., None]
    return (subset & selected) | (
        short & short_drops((batch, speakers), frames, count, seconds, generator)
    )


@jaxtyped(typechecker=beartype)
def drop_faces(
    asd: Float[Tensor, "batch speakers frames dim"],
    visible: Bool[Tensor, "batch speakers frames"],
    blank: Float[Tensor, "batch frames dim"],
    dropped: Bool[Tensor, "batch speakers frames"],
) -> tuple[Float[Tensor, "batch speakers frames dim"], Bool[Tensor, "batch speakers frames"]]:
    """Set ASD embeddings at ``dropped`` times to the blank face (face treated as not visible)."""

    # (B, T, D) -> (B, 1, T, D)
    asd = torch.where(dropped[..., None], blank[:, None].to(asd.dtype), asd)
    return asd, visible & ~dropped


@jaxtyped(typechecker=beartype)
def evaluation_drop_masks(
    lengths: list[int],
    participants: list[int],
    frames: int,
    prefix: int,
    stride: int,
    max_speakers: int,
    batch_size: int,
    fraction: float,
    starts: list[int],
    seed: int,
) -> list[Tensor]:
    """Map the intervals that evaluation drops per window onto meeting-wide times.

    Windows shifted by ``stride`` over the meeting are ordered by meeting, then position,
    ``drop_spans`` is drawn for each ``batch_size`` windows, and the value of each window's loss
    interval is placed at the meeting times. Times before the
    first window and after the last window use the value of that window.

    Args:
        lengths: Number of frames per meeting (in split evaluation order).
        participants: Number of participants per meeting.
        frames: Number of frames in the window.
        prefix: Number of leading frames not used in the loss.
        stride: Number of frames to shift the window (length of the loss interval).
        max_speakers: Number of speakers. Faces of participants who do not fit are not dropped.
        batch_size: Number of windows in an evaluation minibatch.
        fraction: Fraction of each window over which each speaker's face is dropped.
        starts: T0 per meeting. Faces before it are not dropped (assuming all faces are visible at
            the start of the dialogue).
        seed: Seed of the random number generator that draws the dropped intervals.

    Returns:
        Per-meeting ``[participants, frames]`` times to drop.
    """

    generator = torch.Generator().manual_seed(seed)
    windows = [
        (number, start)
        for number, length in enumerate(lengths)
        for start in range(0, length - frames + 1, stride)
    ]
    masks = [
        torch.zeros(count, length, dtype=torch.bool)
        for count, length in zip(participants, lengths, strict=True)
    ]
    for first in range(0, len(windows), batch_size):
        chunk = windows[first : first + batch_size]
        fractions = torch.full((len(chunk), max_speakers), fraction)
        dropped = drop_spans(fractions, frames, generator)
        for index, (number, start) in enumerate(chunk):
            mask, count = masks[number], min(participants[number], max_speakers)
            # The first window also covers its prefix, and the last window also the part after its
            # interval, with that window's values.
            begin = 0 if start == 0 else prefix
            end = frames if start + stride + frames > lengths[number] else prefix + stride
            mask[:count, start + begin : start + end] = dropped[index, :count, begin:end]
    for mask, first in zip(masks, starts, strict=True):
        mask[:, :first] = False
    return masks
