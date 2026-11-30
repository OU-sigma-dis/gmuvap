# SPDX-License-Identifier: Apache-2.0

"""Guided FASTDIAR: per-time target-speaker embeddings from Mimi continuous features and a guide.

Uses the causal frame-level speaker encoder of FASTDIAR (Torgashov & Köpüklü, 2026) as the backbone,
and cumulatively averages the per-frame target-speaker embeddings conditioned on the guide over
target intervals only.

Differences from FASTDIAR:

- The input is 512-dimensional continuous features (12.5 Hz) reconstructed from Mimi token IDs, not
  log-mel. Mimi's latent dimensions have no local structure like frequency, so the upstream 2D 3x3
  convolution stem is replaced with a per-frame fully connected layer, and its output is treated as
  a 2D map of ``[channels, freq]``.
- The guide is concatenated to the stem input at each frame. Each ReDimNet2 stage fuses all previous
  maps, so the stem output (including the guide) is directly referenced by all stages.
- No temporal pooling; all stages are computed at 80 ms intervals. The receptive field is
  ``backbone.receptive_field`` frames (about 7.8 seconds for large) rather than FASTDIAR's 2
  seconds.
- As in FASTDIAR, each frame is projected to 192 dimensions with BatchNorm and a fully connected
  layer, then averaged over only the target frames up to that time. Since the projection is linear
  at evaluation time, the cumulative average can be computed split outside ``frame_embeddings`` (sum
  over the past + sum over the current segment); training uses a past of the receptive-field length
  and a short segment, while inference can accumulate from the start of the conversation at constant
  cost per frame.
- Intended to be trained by speaker classification rather than distillation, so FASTDIAR's
  pretrained weights are not used.
- Following the suppression of non-target speaker bias by Horiguchi et al. (Interspeech 2025), the
  statistics of all BatchNorms during training are computed from only the target frames (Guided
  BatchNorm). The backbone has no layer that takes a global average over time, so there is nothing
  corresponding to guiding the global context of CAM++.
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

from collections.abc import Sequence
from logging import getLogger

import torch
from beartype import beartype
from einops import rearrange, repeat
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn

from gmuvap.blocks.guided_batch_norm import guided_batch_norm
from gmuvap.blocks.redimnet import NORM_EPS, StageConfig
from gmuvap.functional.causal_statistics import cumulative_target_mean
from gmuvap.input_contract import GUIDE_DIM, MIMI_FEATURE_DIM, validate_guide
from gmuvap.networks.causal_redimnet import CausalReDimNet

logger = getLogger(__name__)

EMBEDDING_DIM = 192


class GuidedFastDiar(nn.Module):
    """Compute the target-speaker embedding at each frame from the features and guide up to that
    time.

    ``frame_embeddings`` returns an embedding that depends only on the features and guide within the
    receptive field of frame ``t``, and ``forward`` returns its average over the target frames from
    frame ``0`` to ``t``. Because it contains BatchNorm, this dependency holds strictly only at
    evaluation time.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        channels: int,
        freq: int,
        stages: Sequence[StageConfig],
        out_channels: int | None = None,
        feature_dim: int = MIMI_FEATURE_DIM,
    ) -> None:
        """
        Args:
            channels: Number of channels of the stem output 2D map (``C`` in FASTDIAR).
            freq: Number of frequency bins of the stem output 2D map (``F`` in FASTDIAR).
            stages: Per-stage configuration of the backbone.
            out_channels: Number of channels to project the last 2D map of the backbone to.
            feature_dim: Dimension of the input features.
        """

        super().__init__()
        self.channels, self.freq = channels, freq
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.stem = nn.Linear(feature_dim + GUIDE_DIM, freq * channels)
        self.stem_norm = nn.LayerNorm(channels, NORM_EPS)
        self.backbone = CausalReDimNet(channels, freq, stages, out_channels)
        self.frame_norm = nn.BatchNorm1d(self.backbone.out_dim)
        self.projection = nn.Linear(self.backbone.out_dim, EMBEDDING_DIM)
        logger.info(
            "Initialized guided FASTDIAR: channels=%d freq=%d stages=%d out_dim=%d "
            "receptive_field=%d frames parameters=%d",
            channels,
            freq,
            len(stages),
            self.backbone.out_dim,
            self.backbone.receptive_field,
            sum(p.numel() for p in self.parameters()),
        )

    @jaxtyped(typechecker=beartype)
    def frame_embeddings(
        self,
        features: Float[Tensor, "batch frames feature_dim"],
        guide: Float[Tensor, "batch guide_channels guide_frames"] | None = None,
    ) -> Float[Tensor, "batch frames 192"]:
        """Compute each frame's target-speaker embedding from features and guide in its receptive
        field.

        Args:
            features: ``[batch, frames, feature_dim]`` features returned by ``MimiLatentEncoder``.
            guide: Required. ``[batch, 2, frames]`` binary target / non-target guide.

        Returns:
            ``[batch, frames, 192]`` per-frame embeddings. Frames where the target is not speaking
            also have values.

        Raises:
            ValueError: If the guide is missing, invalid or inconsistent.
        """

        guide = validate_guide(features, guide)
        # (B, 2, T) -> (B, T, 2)
        frame_guide = rearrange(guide, "b c t -> b t c")
        stem = self.stem(torch.cat([self.feature_norm(features), frame_guide], dim=-1))
        # (B, T, F * C) -> (B, T, F, C) -> (B, T, F * C)
        stem = rearrange(stem, "b t (f c) -> b t f c", f=self.freq)
        # BatchNorm during training uses statistics from only the target frames (Guided BatchNorm).
        target = guide[:, 0]
        hidden = self.backbone(rearrange(self.stem_norm(stem), "b t f c -> b t (f c)"), target)
        # (B, T, H) -> (B, H, T) -> (B, T, H). BatchNorm1d takes channels as the second axis.
        hidden = guided_batch_norm(self.frame_norm, rearrange(hidden, "b t h -> b h t"), target)
        hidden = rearrange(hidden, "b h t -> b t h")
        return self.projection(hidden)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        features: Float[Tensor, "batch frames feature_dim"],
        guide: Float[Tensor, "batch guide_channels guide_frames"] | None = None,
    ) -> tuple[Float[Tensor, "batch frames 192"], Bool[Tensor, "batch frames"]]:
        """Average ``frame_embeddings`` over the target frames up to each time.

        Args:
            features: ``[batch, frames, feature_dim]`` features returned by ``MimiLatentEncoder``.
            guide: Required. ``[batch, 2, frames]`` binary target / non-target guide.

        Returns:
            ``[batch, frames, 192]`` embeddings and a ``[batch, frames]`` validity mask indicating
            that there is target speech up to that time. Embeddings at invalid times are 0.

        Raises:
            ValueError: If the guide is missing, invalid or inconsistent.
        """

        frames = self.frame_embeddings(features, guide)
        return cumulative_target_mean(frames, guide[:, 0])


@jaxtyped(typechecker=beartype)
def participant_embeddings(
    gse: GuidedFastDiar,
    latents: Float[Tensor, "batch frames 512"],
    activity: Bool[Tensor, "batch speakers frames"],
    unmodeled_activity: Bool[Tensor, "batch frames"],
) -> tuple[Float[Tensor, "batch_speakers frames 192"], Float[Tensor, "batch_speakers 2 frames"]]:
    """Return per-speaker guides and their frame embeddings along a ``batch * speakers`` axis.

    For speaker k, the target is k's speech and the non-target is the speech of all other
    participants (the other speakers in ``activity`` and ``unmodeled_activity``).

    Args:
        gse: ``GuidedFastDiar`` that computes the frame embeddings.
        latents: ``[batch, frames, 512]`` Mimi continuous latents of the microphone mixture.
        activity: ``[batch, speakers, frames]`` speech intervals of each speaker.
        unmodeled_activity: ``[batch, frames]`` speech intervals of participants not among the
            speakers.

    Returns:
        ``[batch * speakers, frames, 192]`` frame embeddings and ``[batch * speakers, 2, frames]``
        target / non-target guides.
    """

    speakers = activity.shape[1]
    # The non-target of speaker k is the speech of any other speaker or of speakers not in the
    # streams.
    # (B, 1, T) - (B, S, T) -> (B, S, T)
    others = (activity.long().sum(dim=1, keepdim=True) - activity.long() > 0) | (
        unmodeled_activity[:, None]
    )
    # (B, S, T) x 2 -> (B * S, 2, T)
    guide = rearrange([activity.float(), others.float()], "c b s t -> (b s) c t")
    # (B, T, F) -> (B * S, T, F). The same mixture is fed with a different guide for each speaker.
    frame_embeddings = gse.frame_embeddings(
        repeat(latents, "b t f -> (b s) t f", s=speakers), guide
    )
    return frame_embeddings, guide
