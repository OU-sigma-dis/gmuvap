# SPDX-License-Identifier: Apache-2.0

"""Compute the speaker verification EER from the cosine scores of all embedding pairs."""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor
from torch.nn import functional as F

# Number of rows of the score matrix computed at once.
SCORE_CHUNK_ROWS = 1024


@jaxtyped(typechecker=beartype)
def pairwise_score_histograms(
    embeddings: Float[Tensor, "samples dim"], labels: Int[Tensor, "samples"], bins: int
) -> tuple[Float[Tensor, "{bins}"], Float[Tensor, "{bins}"]]:
    """Split the cosine scores of all pairs ``i < j`` into same-speaker and different-speaker pairs
    and make ``[-1, 1]`` histograms.

    The score matrix is computed in row blocks and only the histograms are kept, so the full
    ``[samples, samples]`` score matrix is never held in memory.

    Args:
        embeddings: ``[samples, dim]`` embeddings.
        labels: ``[samples]`` speaker labels.
        bins: Number of histogram bins.

    Returns:
        ``[bins]`` histograms of same-speaker pairs and different-speaker pairs.
    """

    normalized = F.normalize(embeddings.float(), dim=-1)
    target = normalized.new_zeros(bins)
    nontarget = normalized.new_zeros(bins)
    for start in range(0, normalized.shape[0], SCORE_CHUNK_ROWS):
        rows = slice(start, start + SCORE_CHUNK_ROWS)
        # (R, D) x (D, N) -> (R, N)
        scores = normalized[rows] @ normalized.T
        row_index = torch.arange(start, start + scores.shape[0], device=scores.device)
        column_index = torch.arange(scores.shape[1], device=scores.device)
        # (R, 1) and (1, N) -> (R, N). Keep only i < j so that each pair is counted once.
        upper = row_index[:, None] < column_index[None, :]
        same = labels[rows, None] == labels[None, :]
        index = ((scores.clamp(-1.0, 1.0) + 1.0) / 2.0 * bins).long().clamp(max=bins - 1)
        target += index[upper & same].bincount(minlength=bins).float()
        nontarget += index[upper & ~same].bincount(minlength=bins).float()
    return target, nontarget


@jaxtyped(typechecker=beartype)
def equal_error_rate(target: Float[Tensor, "bins"], nontarget: Float[Tensor, "bins"]) -> float:
    """Compute the EER from score histograms.

    Taking the lower edge of each bin as the threshold, compute the fraction of same-speaker pairs
    below the threshold (FRR) and the fraction of different-speaker pairs at or above it (FAR), and
    take their average at the threshold where the difference is smallest as the EER. Precision is
    set by the bin width.

    Args:
        target: Histogram of same-speaker pair scores.
        nontarget: Histogram of different-speaker pair scores.

    Returns:
        EER (0 to 1).

    Raises:
        ValueError: If there are no same-speaker pairs or no different-speaker pairs.
    """

    if target.sum() == 0 or nontarget.sum() == 0:
        raise ValueError("both target and non-target pairs are required")
    # With the threshold at the lower edge of bin k, FRR is the fraction of same-speaker pairs in
    # bins below k, and FAR the fraction of different-speaker pairs in bins k and above.
    false_rejection = F.pad(target.cumsum(0)[:-1], (1, 0)) / target.sum()
    false_acceptance = 1.0 - F.pad(nontarget.cumsum(0)[:-1], (1, 0)) / nontarget.sum()
    crossing = (false_rejection - false_acceptance).abs().argmin()
    return ((false_rejection[crossing] + false_acceptance[crossing]) / 2.0).item()
