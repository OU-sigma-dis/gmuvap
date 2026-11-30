# SPDX-License-Identifier: Apache-2.0

"""Compute the frame embeddings of the frozen GSE (``GuidedFastDiar``) one frame at a time with the
same computation.

In the GSE backbone, the only operations that mix along time are the causal depthwise convolutions
in the residual blocks; everything else (stem, normalization, stage fusion, fully connected layers,
eval-mode BatchNorm) is independent per frame. By storing the previous ``k - 1`` frames of input for
each convolution, the output of the last frame is obtained with the same computation without
re-passing the receptive-field window each time. The start of the sequence is zero-padded, as when
passing the window.

On GPU, one frame is fused with ``torch.compile`` (the depthwise convolution is expressed as a sum
of products of shifted inputs to form a single kernel), captured in a CUDA graph, and replayed.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.nn import functional as F

from gmuvap.networks import GuidedFastDiar


class StreamingGSE:
    """Advance ``GuidedFastDiar.frame_embeddings`` per sequence while storing the convolution
    inputs."""

    @jaxtyped(typechecker=beartype)
    def __init__(self, gse: GuidedFastDiar, rows: int, device: torch.device) -> None:
        """
        Args:
            gse: Frozen GSE (eval mode).
            rows: Number of sequences advanced together.
            device: Device to compute on.

        Raises:
            ValueError: If the GSE is not in eval mode (BatchNorm would not be independent per
                frame).
        """

        if gse.training:
            raise ValueError("streaming GSE needs an evaluation-mode GSE")
        self.gse = gse
        # Previous k - 1 frames of input for each convolution. [rows, channels, freq, k - 1]
        self.caches: list[Tensor] = []
        freq = gse.freq
        for stage in gse.backbone.stages:
            freq = freq // stage.downsample.stride[0]
            for block in stage.blocks:
                for conv in (block.conv1, block.conv2):
                    size = conv.weight.shape[-1]
                    shape = (rows, conv.weight.shape[0], freq, size - 1)
                    self.caches.append(torch.zeros(shape, device=device))
        self.graph = None
        if device.type == "cuda":
            # The shapes are fixed, so allocate the input buffers and capture one frame.
            self.features = torch.zeros(rows, gse.feature_norm.normalized_shape[0], device=device)
            self.guide = torch.zeros(rows, 2, device=device)
            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            forward = torch.compile(self._forward, dynamic=False)
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(2):
                    forward(self.features, self.guide)
            torch.cuda.current_stream(device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.graph):
                self.output = forward(self.features, self.guide)
            for cache in self.caches:
                cache.zero_()

    def _conv(self, index: int, inputs: Tensor, weight: Tensor) -> Tensor:
        # (R, C, F, 1) -> (R, C, F, k) -> (R, C, F, 1). Prepend the stored past inputs.
        # Compute one output frame as a sum of products of the shifted inputs and the weights
        # (becomes a single kernel under compile).
        window = torch.cat([self.caches[index], inputs], dim=-1)
        # Rewrite in place so that it can be captured in a CUDA graph.
        self.caches[index].copy_(window[..., 1:])
        size, freq = weight.shape[-1], inputs.shape[2]
        # (R, C, F, k) -> (R, C, k - 1 + F, k). Zero-pad symmetrically along the frequency axis.
        padded = F.pad(window, (0, 0, size // 2, size // 2))
        # (C, 1, k, k) -> (k, k, C, 1, 1)
        taps = rearrange(weight, "c 1 i j -> i j c 1 1")
        outputs = padded[:, :, :freq, :1] * taps[0, 0]
        for i in range(size):
            for j in range(size):
                if i or j:
                    outputs = outputs + padded[:, :, i : i + freq, j : j + 1] * taps[i, j]
        return outputs

    @jaxtyped(typechecker=beartype)
    def step(
        self,
        features: Float[Tensor, "rows feature_dim"],
        guide: Float[Tensor, "rows 2"],
    ) -> Float[Tensor, "rows 192"]:
        """Add the features and guide of the next frame and return the embedding of that frame.

        Args:
            features: ``[rows, feature_dim]`` features of the next frame.
            guide: ``[rows, 2]`` binary target / non-target guide of the next frame.

        Returns:
            ``[rows, 192]`` output of ``frame_embeddings`` for that frame.
        """

        if self.graph is None:
            return self._forward(features, guide)
        self.features.copy_(features)
        self.guide.copy_(guide)
        self.graph.replay()
        return self.output.clone()

    def _forward(self, features: Tensor, guide: Tensor) -> Tensor:

        gse, backbone = self.gse, self.gse.backbone
        # From here on, keep the time axis with length 1; the per-frame parts use the GSE modules
        # as they are.
        # (R, D) -> (R, 1, D)
        stem = gse.stem(torch.cat([gse.feature_norm(features), guide], dim=-1))[:, None]
        # (R, 1, F * C) -> (R, 1, F, C) -> (R, 1, F * C)
        stem = gse.stem_norm(rearrange(stem, "b t (f c) -> b t f c", f=gse.freq))
        maps = [rearrange(stem, "b t f c -> b t (f c)")]
        index = 0
        for stage in backbone.stages:
            # (R, 1, F * C) -> (R, C, F, 1)
            hidden = rearrange(stage.aggregate(maps), "b t (f c) -> b c f t", f=stage.freq)
            hidden = stage.downsample(hidden)
            for block in stage.blocks:
                inner = block.conv1pw(self._conv(index, hidden, block.conv1.weight))
                inner = block.bn1(F.relu(inner))
                inner = block.bn2(block.conv2pw(self._conv(index + 1, inner, block.conv2.weight)))
                hidden = F.relu(inner + hidden)
                index += 2
            hidden = stage.project(hidden)
            # (R, C', F', 1) -> (R, 1, F' * C')
            maps.append(stage.context(rearrange(hidden, "b c f t -> b t (f c)")))
        # (R, 1, F * C) -> (R, 1, F, C) -> (R, 1, F, C_out) -> (R, 1, F * C_out)
        hidden = rearrange(backbone.aggregate(maps), "b t (f c) -> b t f c", f=backbone.final_freq)
        hidden = rearrange(backbone.head(hidden), "b t f c -> b (t f c)")
        return gse.projection(gse.frame_norm(hidden))
