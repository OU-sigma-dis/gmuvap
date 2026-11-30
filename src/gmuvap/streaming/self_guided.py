# SPDX-License-Identifier: Apache-2.0

"""Update each speaker's profile one frame at a time, guided by gMuVAP's own current-speech
predictions (loop).

At each frame ``t``, the following steps run in order. The input at ``t`` is the profile up to
``t - 1``, so there is no circularity.

1. Run the fusion part with the profile up to ``t - 1`` to determine the current speech at ``t``.
2. Using the determined speech regions as the guide, compute the GSE frame embedding of the speaker
   talking at ``t``.
3. Add it to the accumulation to form the profile up to ``t``. This becomes the input for the next
   frame.

The fusion part and the current-speech head use ``IncrementalMuVAP`` and the GSE uses
``StreamingGSE``, which produce the same outputs without recomputing the window each time. Sequences
are independent of each other and depend only on time order, so multiple sequences with the same
number of speakers are computed together at each time step.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

from logging import getLogger

import torch
from beartype import beartype
from einops import rearrange, repeat
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor

from gmuvap.networks import EMBEDDING_DIM, GuidedFastDiar, MuVAP
from gmuvap.streaming.incremental_fusion import IncrementalMuVAP
from gmuvap.streaming.streaming_gse import StreamingGSE

logger = getLogger(__name__)

# Probability threshold for current speech. Times above it are treated as speech and used for the
# guide and profile updates.
THRESHOLD = 0.5
# Frame interval at which progress is logged.
LOG_EVERY_FRAMES = 5000


@jaxtyped(typechecker=beartype)
def conversation_stream(
    muvap: MuVAP, latents: Float[Tensor, "frames 512"], chunk: int
) -> Float[Tensor, "frames vap_dim"]:
    """Compute the VAP backbone output ``chunk`` frames at a time, with enough context for the
    layers to reach.

    Each layer of the VAP backbone reads only the most recent ``context_frames``, so the result
    matches the output of passing the whole sequence at once.

    Args:
        muvap: ``MuVAP`` with ``context_frames`` set (eval mode).
        latents: ``[frames, 512]`` continuous Mimi latents of the mixed audio.
        chunk: Number of frames to compute at a time.

    Returns:
        ``[frames, vap_dim]`` VAP backbone output.
    """

    context = muvap.reach_frames(muvap.vap)
    outputs = []
    frames = latents.shape[0]
    with torch.no_grad():
        for start in range(0, frames, chunk):
            first, stop = max(0, start - context), min(frames, start + chunk)
            _, stream = muvap.vap(latents[None, first:stop], return_embeddings=True)
            outputs.append(stream[0, start - first :])
    return torch.cat(outputs)


@jaxtyped(typechecker=beartype)
def self_guided_profiles(
    muvap: MuVAP,
    gse: GuidedFastDiar,
    latents: Float[Tensor, "batch frames 512"],
    lengths: list[int],
    asd: Float[Tensor, "batch speakers frames 512"],
    visible: Bool[Tensor, "batch speakers frames"],
    window: int,
    chunk: int,
    threshold: float = THRESHOLD,
) -> tuple[Float[Tensor, "batch speakers frames 192"], Bool[Tensor, "batch speakers frames"]]:
    """Compute the profile at each time of each sequence and the determined speech regions from
    gMuVAP's own output.

    Args:
        muvap: Trained gMuVAP ``MuVAP`` (eval mode, with a current-speech head and
            ``context_frames``). The per-speaker stream is the concatenation of the ASD embedding
            and the profile.
        gse: Frozen ``GuidedFastDiar`` (eval mode).
        latents: ``[batch, frames, 512]`` continuous Mimi latents of the mixed audio (arbitrary
            after the sequence length).
        lengths: Number of frames per sequence. For shorter sequences, times after the length are
            discarded.
        asd: ``[batch, speakers, frames, 512]`` ASD embeddings (blank face at times when no face is
            visible).
        visible: ``[batch, speakers, frames]`` times at which the face is visible.
        window: ``window`` of ``IncrementalMuVAP`` (number of frames in the training window).
        chunk: ``chunk`` of ``conversation_stream``.
        threshold: Probability threshold for current speech.

    Returns:
        ``[batch, speakers, frames, 192]`` profile (``[:, :, t]`` is the cumulative mean up to
        ``t``, 0 before speaking) and ``[batch, speakers, frames]`` determined speech regions.
    """

    batch, speakers, frames = visible.shape
    device = latents.device
    # (B, T). Whether each time falls within the sequence length.
    alive = (
        torch.arange(frames, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    )
    activity = torch.zeros(batch, speakers, frames, dtype=torch.bool, device=device)
    # profiles[:, :, t + 1] is the profile up to t. The first entry is before speaking, so it is 0;
    # the input reads this.
    profiles = torch.zeros(batch, speakers, frames + 1, EMBEDDING_DIM, device=device)
    valid = torch.zeros(batch, speakers, frames + 1, dtype=torch.bool, device=device)
    total = torch.zeros(batch, speakers, EMBEDDING_DIM, dtype=torch.float64, device=device)
    count = torch.zeros(batch, speakers, dtype=torch.float64, device=device)
    with torch.no_grad():
        # The VAP backbone output does not depend on the profile, so compute it first.
        streams_by_sequence = [
            conversation_stream(muvap, latents[index, :length], chunk)
            for index, length in enumerate(lengths)
        ]
        conversation = latents.new_zeros(batch, frames, streams_by_sequence[0].shape[-1])
        for index, stream in enumerate(streams_by_sequence):
            conversation[index, : lengths[index]] = stream
        model = IncrementalMuVAP(muvap, batch, speakers, frames, window, device)
        embedder = StreamingGSE(gse, batch * speakers, device)
        for t in range(frames):
            # Concatenate the per-speaker stream in the order: ASD embedding, profile up to one
            # frame earlier.
            streams = torch.cat([asd[:, :, t], profiles[:, :, t]], dim=-1)
            mask = visible[:, :, t] | valid[:, :, t]
            # (B, S). Probability at the current frame.
            probability = model.step(t, conversation[:, t], streams, mask).sigmoid()
            current = (probability > threshold) & alive[:, t, None]
            activity[:, :, t] = current
            # (B, S) x 2 -> (B * S, 2). Build target and non-target from the speech of all speakers
            # in the sequence.
            others = current.long().sum(dim=1, keepdim=True) - current.long() > 0
            guide = rearrange([current.float(), others.float()], "c b s -> (b s) c")
            # (B, D) -> (B * S, D) -> (B * S, 192) -> (B, S, 192)
            features = repeat(latents[:, t], "b d -> (b s) d", s=speakers)
            embeddings = rearrange(embedder.step(features, guide), "(b s) e -> b s e", b=batch)
            total += current[..., None].double() * embeddings.double()
            count += current.double()
            valid[:, :, t + 1] = count > 0
            mean = (total / count.clamp_min(1)[..., None]).float()
            profiles[:, :, t + 1] = torch.where(current[..., None], mean, profiles[:, :, t])
            if (t + 1) % LOG_EVERY_FRAMES == 0:
                logger.info("%d sequences: %d/%d frames", batch, t + 1, frames)
    return profiles[:, :, 1:], activity
