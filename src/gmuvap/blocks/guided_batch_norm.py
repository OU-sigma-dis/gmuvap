# SPDX-License-Identifier: Apache-2.0

"""Guided BatchNorm, which computes statistics from only the target-interval frames during training.

Horiguchi et al., "Mitigating Non-Target Speaker Bias in Guided Speaker Embedding"
(Interspeech 2025). Normalizing with statistics over all frames lets the distribution of frames
where only non-target speakers talk leak into the normalization, so the training statistics and the
update of the running statistics use only the target-interval frames. At evaluation time, running
statistics are used as in a regular BatchNorm.
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn


@jaxtyped(typechecker=beartype)
def guided_batch_norm(
    norm: nn.BatchNorm1d | nn.BatchNorm2d,
    inputs: Float[Tensor, "batch channels *rest frames"],
    target: Float[Tensor, "batch frames"] | None,
) -> Float[Tensor, "batch channels *rest frames"]:
    """Normalize with target-interval statistics, using the parameters and running stats of
    ``norm``.

    At evaluation time, or when ``target`` is ``None``, ``norm`` is applied as is.
    If the batch has no target frames at all, normalize with the running statistics and do not
    update them.

    Args:
        norm: BatchNorm holding the weight, bias and running statistics (``momentum`` is a number).
        inputs: Activations of shape ``[batch, channels, ..., frames]``. The last axis is time.
        target: Binary target mask of shape ``[batch, frames]``.

    Returns:
        Normalized activations with the same shape as the input.
    """

    if target is None or not norm.training:
        return norm(inputs)
    values = inputs.float()
    # (B, T) -> (B, 1, ..., 1, T). Axes other than channel and time are shared across all frames.
    shape = (target.shape[0],) + (1,) * (values.dim() - 2) + (target.shape[1],)
    weights = target.float().reshape(shape).expand(values.shape[0], 1, *values.shape[2:])
    dims = [0, *range(2, values.dim())]
    count = weights.sum()
    # (C,) -> (1, C, 1, ..., 1)
    broadcast = (1, -1) + (1,) * (values.dim() - 2)
    mean = (values * weights).sum(dim=dims) / count.clamp_min(1.0)
    variance = ((values - mean.reshape(broadcast)).square() * weights).sum(dim=dims)
    variance = variance / count.clamp_min(1.0)
    has_target = count > 0
    with torch.no_grad():
        unbiased = variance * count / (count - 1.0).clamp_min(1.0)
        momentum = norm.momentum
        updated_mean = (1.0 - momentum) * norm.running_mean + momentum * mean
        updated_var = (1.0 - momentum) * norm.running_var + momentum * unbiased
        norm.running_mean.copy_(torch.where(has_target, updated_mean, norm.running_mean))
        norm.running_var.copy_(torch.where(has_target, updated_var, norm.running_var))
        norm.num_batches_tracked.add_(has_target.long())
    mean = torch.where(has_target, mean, norm.running_mean)
    variance = torch.where(has_target, variance, norm.running_var)
    normalized = (values - mean.reshape(broadcast)) / (
        variance.reshape(broadcast) + norm.eps
    ).sqrt()
    if norm.affine:
        normalized = normalized * norm.weight.reshape(broadcast) + norm.bias.reshape(broadcast)
    return normalized.to(inputs.dtype)
