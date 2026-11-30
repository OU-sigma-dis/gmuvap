# SPDX-License-Identifier: Apache-2.0

"""A cosine classifier for speaker embeddings, and the AAM-softmax loss that imposes an additive
angular margin on cosine scores.
"""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import math

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor, nn
from torch.nn import functional as F


class SpeakerClassifier(nn.Module):
    """Classifier that returns cosine scores between embeddings and per-speaker weights
    (CosineClassifier of 3D-Speaker).
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, num_speakers: int, embedding_dim: int) -> None:
        """
        Args:
            num_speakers: Number of training speakers.
            embedding_dim: Embedding dimension.

        Raises:
            ValueError: If ``num_speakers`` is not positive.
        """

        super().__init__()
        if num_speakers < 1:
            raise ValueError("num_speakers must be positive")
        self.weight = nn.Parameter(torch.empty(num_speakers, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, embeddings: Float[Tensor, "samples dim"]
    ) -> Float[Tensor, "samples speakers"]:
        """
        Args:
            embeddings: ``[samples, dim]`` speaker embeddings.

        Returns:
            ``[samples, speakers]`` cosine scores.
        """

        return F.linear(F.normalize(embeddings), F.normalize(self.weight))


@jaxtyped(typechecker=beartype)
def aam_softmax_loss(
    cosine: Float[Tensor, "samples speakers"],
    labels: Int[Tensor, "samples"],
    margin: float,
    scale: float,
) -> Float[Tensor, ""]:
    """Return the AAM-softmax cross-entropy with the cosine of the correct class replaced by
    ``cos(θ + margin)``.

    Logits are the cosine scaled by ``scale``. As in ``ArcMarginLoss`` of 3D-Speaker, where
    ``θ + margin`` exceeds ``π``, ``cos θ - margin sin(margin)`` is used to keep monotonicity.

    Args:
        cosine: ``[samples, speakers]`` cosine scores returned by ``SpeakerClassifier``.
        labels: ``[samples]`` correct speaker labels.
        margin: Angular margin [rad].
        scale: Logit scale.

    Returns:
        Loss averaged over samples.
    """

    # Note: A [samples, speakers] matrix is large, so compute the margin only on the
    # correct-class column and limit copies of the matrix to one for clamping and scaling.
    cosine = cosine.float().clamp(-1.0, 1.0)
    # (N, S) -> (N, 1)
    target = cosine.gather(1, labels[:, None])
    sine = (1.0 - target.square()).clamp_min(0.0).sqrt()
    shifted = target * math.cos(margin) - sine * math.sin(margin)
    shifted = torch.where(
        target > math.cos(math.pi - margin), shifted, target - math.sin(math.pi - margin) * margin
    )
    logits = (scale * cosine).scatter(1, labels[:, None], scale * shifted)
    return F.cross_entropy(logits, labels)
