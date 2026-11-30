# SPDX-License-Identifier: Apache-2.0
# Derived from microsoft/fastdiar (MIT, Copyright (c) 2026 Microsoft) and
# PalabraAI/redimnet2 (MIT, Copyright (c) 2026 Palabra.ai). See NOTICE.

"""Layers that make up the causal ReDimNet2 for FASTDIAR.

ReDimNet2 shares a list of 1D maps of shape ``[batch, frames, freq * channels]``. Each stage fuses
all previous maps with a weighted sum, reshapes the result to 2D
``[batch, channels, freq, frames]``, applies 2D convolutions that decimate the frequency axis while
increasing the channels, then returns to 1D. As in FASTDIAR, the 2D convolutions zero-pad only the
past side along time, and the 1D blocks are fully connected layers that do not mix along time.

Differences from upstream:

- No temporal pooling (stride) or upsampling. The input Mimi 12.5 Hz (80 ms) frame rate is the same
  as the output interval of the FASTDIAR embeddings, so all stages are computed at that resolution.
- 1D maps are held as ``[batch, frames, freq * channels]`` (channels last); the 1x1 ``Conv1d`` is
  replaced with ``Linear`` and the channels-first LayerNorm with ``nn.LayerNorm``. The ordering
  within a 1D map is ``f * channels + c``, same as upstream.
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import math
from logging import getLogger
from typing import NamedTuple

import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from gmuvap.blocks.guided_batch_norm import guided_batch_norm

logger = getLogger(__name__)

# Kernel width of the 2D convolutions (shared by frequency and time).
KERNEL_SIZE = 3
# eps of the upstream LayerNorm and BatchNorm.
NORM_EPS = 1e-6


class StageConfig(NamedTuple):
    """Configuration of one ReDimNet2 stage (upstream ``stages_setup`` minus time stride and
    kernel)."""

    #: Stride along frequency. Divides the frequency by ``freq_stride`` and multiplies the channels
    #: by ``freq_stride``.
    freq_stride: int
    #: Number of 2D residual blocks.
    num_blocks: int
    #: Factor by which to widen the channels within the stage (fractional allowed).
    conv_exp: float
    #: Makes the intermediate dimension of the 1D block ``freq * channels / context_reduction``.
    context_reduction: int


@jaxtyped(typechecker=beartype)
def causal_depthwise_conv2d(
    inputs: Float[Tensor, "batch channels freq frames"], weight: Float[Tensor, "channels 1 k k"]
) -> Float[Tensor, "batch channels freq frames"]:
    """Depthwise convolution zero-padded symmetrically along frequency and past-only along time.

    Under ``torch.compile``, computed as a sum of products of ``k * k`` shifted inputs, which
    Inductor fuses into a single kernel (faster than the backend depthwise convolution). In eager
    mode the sum of products is slower, so the convolution is used.

    Args:
        inputs: Activations of shape ``[batch, channels, freq, frames]``.
        weight: Depthwise convolution weight of shape ``[channels, 1, k, k]`` (``k`` is odd).

    Returns:
        Activations with the same shape as the input. The output at time ``t`` depends on input
        times ``t - k + 1`` to ``t``.
    """

    size = weight.shape[-1]
    if not torch.compiler.is_compiling():
        # (B, C, F, T) -> (B, C, F, k - 1 + T) -> (B, C, F, T)
        return F.conv2d(
            F.pad(inputs, (size - 1, 0)), weight, padding=(size // 2, 0), groups=weight.shape[0]
        )
    freq, frames = inputs.shape[-2:]
    # (B, C, F, T) -> (B, C, k - 1 + F, k - 1 + T)
    padded = F.pad(inputs, (size - 1, 0, size // 2, size // 2))
    # (C, 1, k, k) -> (k, k, 1, C, 1, 1)
    taps = rearrange(weight, "c 1 i j -> i j 1 c 1 1")
    outputs = padded[..., :freq, :frames] * taps[0, 0]
    for i in range(size):
        for j in range(size):
            if i or j:
                outputs = outputs + padded[..., i : i + freq, j : j + frames] * taps[i, j]
    return outputs


class CausalResBlock2d(nn.Module):
    """Residual block of two depthwise 3x3 convolutions that reference only the past along time.

    Same structure and parameter names as upstream ``ResBasicBlock``; the output at time ``t``
    depends only on input times ``t - 4`` to ``t``.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, channels: int) -> None:
        """
        Args:
            channels: Number of input/output channels.
        """

        super().__init__()
        # conv1 and conv2 pass only their weights to ``causal_depthwise_conv2d``.
        self.conv1 = nn.Conv2d(channels, channels, KERNEL_SIZE, groups=channels, bias=False)
        self.conv1pw = nn.Conv2d(channels, channels, 1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, KERNEL_SIZE, groups=channels, bias=False)
        self.conv2pw = nn.Conv2d(channels, channels, 1)
        self.bn2 = nn.BatchNorm2d(channels)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        inputs: Float[Tensor, "batch channels freq frames"],
        target: Float[Tensor, "batch frames"] | None = None,
    ) -> Float[Tensor, "batch channels freq frames"]:
        """
        Args:
            inputs: Activations of shape ``[batch, channels, freq, frames]``.
            target: Binary target mask of shape ``[batch, frames]``. If given, BatchNorm is replaced
                with ``guided_batch_norm``.

        Returns:
            Activations with the same shape.
        """

        hidden = self.conv1pw(causal_depthwise_conv2d(inputs, self.conv1.weight))
        hidden = guided_batch_norm(self.bn1, F.relu(hidden), target)
        hidden = self.conv2pw(causal_depthwise_conv2d(hidden, self.conv2.weight))
        hidden = guided_batch_norm(self.bn2, hidden, target)
        return F.relu(hidden + inputs)


class FrameContextBlock(nn.Module):
    """Residual block of a bottleneck MLP that mixes channels independently at each frame.

    Same structure as upstream ``TimeContextBlock1d(block_type="fc")``; does not widen the temporal
    receptive field.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, dim: int, hidden_dim: int) -> None:
        """
        Args:
            dim: Number of channels of the 1D map (``freq * channels``).
            hidden_dim: Bottleneck dimension.
        """

        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim, NORM_EPS))
        self.mix = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2, NORM_EPS),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.expand = nn.Linear(hidden_dim, dim)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, inputs: Float[Tensor, "batch frames dim"]
    ) -> Float[Tensor, "batch frames dim"]:
        """
        Args:
            inputs: 1D map of shape ``[batch, frames, dim]``.

        Returns:
            1D map with the same shape.
        """

        return inputs + self.expand(self.mix(self.reduce(inputs)))


class WeightedAggregation(nn.Module):
    """Convexly combine ``num_maps`` 1D maps with per-channel softmax weights (weigth1d)."""

    @jaxtyped(typechecker=beartype)
    def __init__(self, num_maps: int, dim: int) -> None:
        """
        Args:
            num_maps: Number of maps to fuse.
            dim: Number of channels of the 1D map.
        """

        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_maps, dim))

    @jaxtyped(typechecker=beartype)
    def forward(self, maps: list[Tensor]) -> Float[Tensor, "batch frames dim"]:
        """
        Args:
            maps: ``num_maps`` 1D maps of shape ``[batch, frames, dim]``.

        Returns:
            Weighted sum of shape ``[batch, frames, dim]``.
        """

        weights = self.weight.softmax(dim=0)
        # Note: Upstream stacks all maps and then sums, but it keeps the stacked copy for backprop,
        # so each stage uses memory proportional to the number of maps. A sum of products keeps only
        # references to the existing maps.
        fused = maps[0] * weights[0]
        for index in range(1, len(maps)):
            fused = fused + maps[index] * weights[index]
        return fused


class ReDimNetStage(nn.Module):
    """ReDimNet2 stage that makes one new 1D map from all previous 1D maps.

    Applies, in order: fusion -> reshape to 2D -> frequency decimation and channel expansion -> 2D
    residual blocks -> channel projection -> reshape to 1D -> per-frame fully connected layers.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self, num_maps: int, channels: int, freq: int, dim: int, config: StageConfig
    ) -> None:
        """
        Args:
            num_maps: Number of maps this stage fuses.
            channels: Number of channels of the input 2D map.
            freq: Number of frequency bins of the input 2D map.
            dim: Number of channels of the 1D map (equal to ``freq * channels``).
            config: Stage configuration.

        Raises:
            ValueError: If ``freq`` is not divisible by ``config.freq_stride``.
        """

        super().__init__()
        if freq % config.freq_stride != 0:
            raise ValueError(f"freq {freq} is not divisible by stride {config.freq_stride}")
        self.freq = freq
        out_channels = config.freq_stride * channels
        mid_channels = int(out_channels * config.conv_exp)
        self.aggregate = WeightedAggregation(num_maps, dim)
        self.downsample = nn.Conv2d(
            channels,
            mid_channels,
            kernel_size=(config.freq_stride, 1),
            stride=(config.freq_stride, 1),
            groups=math.gcd(channels, mid_channels),
        )
        self.blocks = nn.Sequential(
            *(CausalResBlock2d(mid_channels) for _ in range(config.num_blocks))
        )
        self.project = nn.Identity()
        if config.conv_exp != 1:
            self.project = nn.Sequential(
                nn.Conv2d(mid_channels, out_channels, 1), nn.BatchNorm2d(out_channels, NORM_EPS)
            )
        self.context = FrameContextBlock(dim, dim // config.context_reduction)
        #: Whether to recompute the forward pass in backprop for each residual block during
        #: training.
        self.gradient_checkpointing = False

    @jaxtyped(typechecker=beartype)
    def forward(
        self, maps: list[Tensor], target: Float[Tensor, "batch frames"] | None = None
    ) -> Float[Tensor, "batch frames dim"]:
        """
        Args:
            maps: Previous 1D maps of shape ``[batch, frames, dim]``.
            target: Binary target mask of shape ``[batch, frames]``. If given, BatchNorm is replaced
                with ``guided_batch_norm``.

        Returns:
            New 1D map of shape ``[batch, frames, dim]``.
        """

        # (B, T, F * C) -> (B, C, F, T)
        hidden = rearrange(self.aggregate(maps), "b t (f c) -> b c f t", f=self.freq)
        hidden = self.downsample(hidden)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(block, hidden, target, use_reentrant=False)
            else:
                hidden = block(hidden, target)
        if isinstance(self.project, nn.Sequential):
            # project is (1x1 convolution, BatchNorm2d).
            hidden = guided_batch_norm(self.project[1], self.project[0](hidden), target)
        # (B, C', F', T) -> (B, T, F' * C')
        return self.context(rearrange(hidden, "b c f t -> b t (f c)"))
