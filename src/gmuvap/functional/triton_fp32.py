# SPDX-License-Identifier: Apache-2.0

"""Triton GEMM that speeds up the Mimi encoder's Conv1d and Linear while staying in fp32."""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import logging
from functools import partial

import torch
import triton
import triton.language as tl
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn

logger = logging.getLogger(__name__)

# Note: autotune may pick a different configuration on each run, and if the summation order
# (= rounding) varies, the IDs change. The configuration is fixed for reproducibility.
BLOCK_TIME = 128
BLOCK_OUT = 64
BLOCK_REDUCE = 32
NUM_WARPS = 4


@triton.jit
def _conv1d_kernel(
    x,
    w,
    b,
    y,
    n_in,
    n_out,
    n_tap,
    stride,
    n_time,
    n_sample,
    BT: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
):
    # Solve as a GEMM with rows = output time, columns = output channels, reduction = (input
    # channel, kernel position).
    time = tl.program_id(0) * BT + tl.arange(0, BT)
    out = tl.program_id(1) * BO + tl.arange(0, BO)
    batch = tl.program_id(2).to(tl.int64)
    reduce = tl.arange(0, BK)
    x_batch = x + batch * n_in * n_sample
    acc = tl.zeros((BT, BO), dtype=tl.float32)
    n_reduce = n_in * n_tap
    for start in range(0, n_reduce, BK):
        index = start + reduce
        channel = index // n_tap
        tap = index % n_tap
        x_tile = tl.load(
            x_batch + channel[None, :] * n_sample + time[:, None] * stride + tap[None, :],
            mask=(time[:, None] < n_time) & (index[None, :] < n_reduce),
            other=0.0,
        )
        w_tile = tl.load(
            w + out[None, :] * n_reduce + index[:, None],
            mask=(out[None, :] < n_out) & (index[:, None] < n_reduce),
            other=0.0,
        )
        acc += tl.dot(x_tile, w_tile, input_precision="ieee")
    acc += tl.load(b + out, mask=out < n_out, other=0.0)[None, :]
    tl.store(
        y + batch * n_out * n_time + out[None, :] * n_time + time[:, None],
        acc,
        mask=(time[:, None] < n_time) & (out[None, :] < n_out),
    )


@triton.jit
def _linear_kernel(
    x,
    w,
    y,
    n_row,
    n_out,
    n_in,
    BT: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
):
    # y [n_row, n_out] = x [n_row, n_in] @ w [n_out, n_in]^T
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    out = tl.program_id(1) * BO + tl.arange(0, BO)
    reduce = tl.arange(0, BK)
    acc = tl.zeros((BT, BO), dtype=tl.float32)
    for start in range(0, n_in, BK):
        index = start + reduce
        x_tile = tl.load(
            x + row[:, None] * n_in + index[None, :],
            mask=(row[:, None] < n_row) & (index[None, :] < n_in),
            other=0.0,
        )
        w_tile = tl.load(
            w + out[None, :] * n_in + index[:, None],
            mask=(out[None, :] < n_out) & (index[:, None] < n_in),
            other=0.0,
        )
        acc += tl.dot(x_tile, w_tile, input_precision="ieee")
    tl.store(
        y + row[:, None] * n_out + out[None, :],
        acc,
        mask=(row[:, None] < n_row) & (out[None, :] < n_out),
    )


@jaxtyped(typechecker=beartype)
def conv1d(
    x: Float[Tensor, "batch in_channels samples"],
    weight: Float[Tensor, "out_channels in_channels kernel"],
    bias: Float[Tensor, "out_channels"],  # noqa: F821
    stride: int,
) -> Float[Tensor, "batch out_channels frames"]:
    """Compute an fp32 Conv1d with padding 0, dilation 1, and groups 1 using Triton.

    Products are taken in IEEE fp32; only the summation order differs from
    ``torch.nn.functional.conv1d``.

    Args:
        x: Input on the GPU.
        weight: Convolution weight.
        bias: Bias.
        stride: Stride.

    Returns:
        Output of ``(samples - kernel) // stride + 1`` frames.
    """

    batch, channels, samples = x.shape
    out_channels, _, kernel = weight.shape
    frames = (samples - kernel) // stride + 1
    x = x.contiguous()
    y = torch.empty(batch, out_channels, frames, device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(frames, BLOCK_TIME), triton.cdiv(out_channels, BLOCK_OUT), batch)
    _conv1d_kernel[grid](
        x,
        weight.contiguous(),
        bias,
        y,
        channels,
        out_channels,
        kernel,
        stride,
        frames,
        samples,
        BT=BLOCK_TIME,
        BO=BLOCK_OUT,
        BK=BLOCK_REDUCE,
        num_warps=NUM_WARPS,
    )
    return y


@jaxtyped(typechecker=beartype)
def linear(
    x: Float[Tensor, "*batch in_features"],
    weight: Float[Tensor, "out_features in_features"],
) -> Float[Tensor, "*batch out_features"]:
    """Compute an fp32 Linear without bias using Triton.

    Products are taken in IEEE fp32; only the summation order differs from
    ``torch.nn.functional.linear``.

    Args:
        x: Input on the GPU.
        weight: Weight.

    Returns:
        ``x @ weight.T``.
    """

    # (*batch, in) -> (rows, in)
    rows = rearrange(x, "... features -> (...) features").contiguous()
    y = torch.empty(rows.shape[0], weight.shape[0], device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(rows.shape[0], BLOCK_TIME), triton.cdiv(weight.shape[0], BLOCK_OUT))
    _linear_kernel[grid](
        rows,
        weight.contiguous(),
        y,
        rows.shape[0],
        weight.shape[0],
        weight.shape[1],
        BT=BLOCK_TIME,
        BO=BLOCK_OUT,
        BK=BLOCK_REDUCE,
        num_warps=NUM_WARPS,
    )
    # (rows, out) -> (*batch, out)
    return y.view(*x.shape[:-1], weight.shape[0])


@jaxtyped(typechecker=beartype)
def use_triton_layers(module: nn.Module) -> int:
    """Replace the forward of every ``nn.Conv1d`` and ``nn.Linear`` under ``module`` with the
    Triton implementation.

    Mimi's ``MimiConv1d`` does its own padding before calling ``nn.Conv1d``, so only the convolution
    body needs to be replaced.

    Args:
        module: Module used only for inference (e.g. ``MimiModel.encoder``).

    Returns:
        Number of layers replaced.

    Raises:
        ValueError: If a layer does not satisfy the assumptions of ``conv1d`` / ``linear``.
    """

    # Note: The vendor fp32 Conv1d and GEMM libraries are slow here. Also, in some ROCm
    # environments fp32 GEMM computes rows from 524288 onward incorrectly when the row count
    # exceeds 2^19, so the convolution is written directly in Triton rather than via
    # unfold + matmul.
    count = 0
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Conv1d):
            if (
                layer.padding != (0,)
                or layer.dilation != (1,)
                or layer.groups != 1
                or layer.bias is None
            ):
                raise ValueError(f"unsupported Conv1d for Triton: {name}")
            layer.forward = partial(
                conv1d, weight=layer.weight, bias=layer.bias, stride=layer.stride[0]
            )
        elif isinstance(layer, nn.Linear):
            if layer.bias is not None:
                raise ValueError(f"unsupported Linear for Triton: {name}")
            layer.forward = partial(linear, weight=layer.weight)
        else:
            continue
        count += 1
    logger.info("Replaced %d layers with the Triton implementation", count)
    return count
