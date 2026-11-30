# SPDX-License-Identifier: Apache-2.0
# Derived from microsoft/fastdiar (MIT, Copyright (c) 2026 Microsoft) and
# PalabraAI/redimnet2 (MIT, Copyright (c) 2026 Palabra.ai). See NOTICE.

"""Temporally causal ReDimNet2 backbone for FASTDIAR (no temporal stride)."""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

from collections.abc import Sequence
from logging import getLogger

from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn

from gmuvap.blocks.redimnet import (
    KERNEL_SIZE,
    ReDimNetStage,
    StageConfig,
    WeightedAggregation,
)

logger = getLogger(__name__)


class CausalReDimNet(nn.Module):
    """Backbone that stacks ``[batch, frames, freq * channels]`` 1D maps stage by stage.

    Stage ``i`` fuses all previous maps (the input and the outputs of stages ``0`` to ``i - 1``) to
    make a new map, and finally all maps are fused. ``freq * channels`` is constant across stages;
    each time the frequency is divided by ``s``, the channels are multiplied by ``s``. If
    ``out_channels`` is given, the channels of the final 2D map are projected with a 1x1
    convolution.

    The output at time ``t`` depends only on input times ``t - receptive_field + 1`` to ``t``
    (with BatchNorm in evaluation mode).
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        channels: int,
        freq: int,
        stages: Sequence[StageConfig],
        out_channels: int | None = None,
    ) -> None:
        """
        Args:
            channels: Number of channels of the input 2D map (``C`` upstream).
            freq: Number of frequency bins of the input 2D map (``F`` upstream).
            stages: Per-stage configuration.
            out_channels: Number of channels to project the final 2D map to. No projection if
                ``None``.
        """

        super().__init__()
        self.dim = channels * freq
        self.stages = nn.ModuleList()
        for index, stage in enumerate(stages):
            self.stages.append(ReDimNetStage(index + 1, channels, freq, self.dim, stage))
            channels, freq = channels * stage.freq_stride, freq // stage.freq_stride
        self.aggregate = WeightedAggregation(len(stages) + 1, self.dim)
        self.final_freq = freq
        self.head = nn.Identity() if out_channels is None else nn.Linear(channels, out_channels)
        self.out_dim = freq * (channels if out_channels is None else out_channels)
        # The two 3x3 convolutions in each block each extend 2 frames to the past.
        self.receptive_field = 1 + 2 * (KERNEL_SIZE - 1) * sum(s.num_blocks for s in stages)
        self._gradient_checkpointing = False

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether to recompute the forward pass in backprop per residual block during training.

        Only the input of each block is kept; intermediate values inside the block are recomputed
        during backprop.

        Note:
            Recomputation also updates the BatchNorm running statistics, so they are updated twice
            per step with the statistics of the same batch.
        """

        return self._gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = enabled
        for stage in self.stages:
            stage.gradient_checkpointing = enabled

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        inputs: Float[Tensor, "batch frames dim"],
        target: Float[Tensor, "batch frames"] | None = None,
    ) -> Float[Tensor, "batch frames out_dim"]:
        """
        Args:
            inputs: 1D map of shape ``[batch, frames, freq * channels]``.
            target: Binary target mask of shape ``[batch, frames]``. If given, the statistics of all
                BatchNorms during training are computed from only the target frames (Guided
                BatchNorm).

        Returns:
            Per-frame features of shape ``[batch, frames, out_dim]``.
        """

        maps = [inputs]
        for stage in self.stages:
            maps.append(stage(maps, target))
        # (B, T, F * C) -> (B, T, F, C) -> (B, T, F, C_out) -> (B, T, F * C_out)
        hidden = rearrange(self.aggregate(maps), "b t (f c) -> b t f c", f=self.final_freq)
        return rearrange(self.head(hidden), "b t f c -> b t (f c)")
