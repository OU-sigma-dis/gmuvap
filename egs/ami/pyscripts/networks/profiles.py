# SPDX-License-Identifier: Apache-2.0

"""Compute the GSE profile of each participant when a meeting is streamed from the start.

With GSE frozen, each participant's profile (the cumulative mean of the frame embeddings of the
target frames up to that time) is determined solely by the mixed audio and the meeting's speech
segments. It is computed once per meeting before training and saved; training and evaluation read
it. Since it accumulates from the start of the meeting as in inference, there is no artificial cold
start from rebuilding it at the start of each window.
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import numpy as np
import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor

from gmuvap.functional.causal_statistics import cumulative_target_mean
from gmuvap.networks import EMBEDDING_DIM, GuidedFastDiar, participant_embeddings


@jaxtyped(typechecker=beartype)
def meeting_profiles(
    gse: GuidedFastDiar,
    latents: Float[Tensor, "frames 512"],
    activity: Bool[Tensor, "participants frames"],
    chunk: int,
    context: int,
) -> np.ndarray:
    """Compute the profile of each participant at each time of the meeting, ``chunk`` frames at a
    time.

    Each participant's target is that participant's speech, and the non-target is the speech of all
    other participants. Prepending ``context`` frames to each chunk before passing it through GSE
    yields the same frame embeddings as streaming the whole meeting if the context is at least the
    receptive field. The cumulative mean carries the sum and count across chunks. The profile of a
    participant who has not yet spoken is 0.

    Args:
        gse: Frozen ``GuidedFastDiar`` (eval mode).
        latents: ``[frames, 512]`` continuous Mimi latents of the microphone mixture.
        activity: ``[participants, frames]`` speech segments of each participant.
        chunk: Number of frames passed through GSE at once.
        context: Number of context frames prepended to a chunk (at least GSE receptive field - 1).

    Returns:
        ``[participants, frames, 192]`` profiles (float16).
    """

    participants, frames = activity.shape
    total = torch.zeros(participants, EMBEDDING_DIM, dtype=torch.float64, device=latents.device)
    count = torch.zeros(participants, dtype=torch.float64, device=latents.device)
    profiles = np.zeros((participants, frames, EMBEDDING_DIM), dtype=np.float16)
    with torch.no_grad():
        for start in range(0, frames, chunk):
            first, stop = max(0, start - context), min(frames, start + chunk)
            # No participant is excluded from the speakers, so there is no speech to add to the
            # non-target.
            embeddings, guide = participant_embeddings(
                gse,
                latents[None, first:stop],
                activity[None, :, first:stop],
                torch.zeros(1, stop - first, dtype=torch.bool, device=latents.device),
            )
            # (P, T, D) and (P, T): drop the context portion.
            embeddings, target = embeddings[:, start - first :], guide[:, 0, start - first :]
            mean, _ = cumulative_target_mean(embeddings, target, total, count)
            total += (embeddings.double() * target[..., None].double()).sum(dim=1)
            count += target.double().sum(dim=1)
            profiles[:, start:stop] = mean.half().cpu().numpy()
    return profiles
