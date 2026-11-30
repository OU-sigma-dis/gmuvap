# SPDX-License-Identifier: Apache-2.0

"""Definition of the MuVAP (Qi & Skantze, 2026) prediction-target regions and readout of the shift
probability from GVAP.

- SpeakerVAP (SVAP): whether each speaker speaks in each of the 4 regions right after the current
  time.
- GlobalVAP (GVAP): 136 Role-Relative Projection classes. The shift probability is read out from the
  class probabilities (``shift_probability``).

As in the official implementation (``ProjectionWindow`` in Haotian-Qi/MuVAP), a region is 1 if the
speaker talks in at least half of its frames. The number of frames per region at Mimi's 12.5 Hz (80
ms) follows the official 12.5 Hz settings (``vap_role_mimi_12hz.yaml`` and
``vap_speaker_mimi_12hz.yaml``).
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor

# Number of frames in the 4 SVAP regions (0.2/0.4/0.6/0.8 s rounded with Python's round to
# 0.16/0.40/0.64/0.80 s, 2.0 s in total). As in the official implementation, the regions start at
# the current time t.
PROJECTION_BIN_FRAMES = (2, 5, 8, 10)
PROJECTION_FRAMES = sum(PROJECTION_BIN_FRAMES)
# Number of frames in the 2 past and 2 future GVAP regions (1.44/0.56/0.56/1.44 s, 4.0 s in total).
ROLE_HISTORY_FRAMES = (18, 7)
ROLE_FUTURE_FRAMES = (7, 18)
ROLE_BITS = 4
# Number of unordered pairs of 4-bit values, identifying (current, next) with (next, current)
# (16 * 17 / 2).
ROLE_CLASSES = 2**ROLE_BITS * (2**ROLE_BITS + 1) // 2
# ``ProjectionWindow.default_shift_scale`` (role-relative) of the official implementation. Weight
# applied to the shift row.
SHIFT_SCALE = 2.0


@jaxtyped(typechecker=beartype)
def _final_future_bits() -> Int[Tensor, "classes 2"]:
    """Whether each class's (current holder, next holder) speaks in the last future region
    (0.56–2.0 s ahead).

    The class index follows the numbering of unordered pairs (low, high) in
    ``role_relative_classes``, and the current holder is whichever has the larger past speech amount
    (or, if equal, the larger future speech amount). The 4 bits are, from the most significant, the
    older past region, the newer past region, and the 2 future regions, so the last future region is
    the least significant bit.
    """

    sizes = (*ROLE_HISTORY_FRAMES, *ROLE_FUTURE_FRAMES)
    future = sum(ROLE_FUTURE_FRAMES)

    def key(pattern: int) -> int:
        bits = [(pattern >> shift) & 1 for shift in range(ROLE_BITS - 1, -1, -1)]
        past = sum(bit * size for bit, size in zip(bits[:2], sizes[:2], strict=True))
        upcoming = sum(bit * size for bit, size in zip(bits[2:], sizes[2:], strict=True))
        return past * (future + 1) + upcoming

    table = []
    for low in range(2**ROLE_BITS):
        for high in range(low, 2**ROLE_BITS):
            current, following = (low, high) if key(low) >= key(high) else (high, low)
            table.append([current & 1, following & 1])
    return torch.tensor(table)


@jaxtyped(typechecker=beartype)
def shift_probability(
    global_logits: Float[Tensor, "... classes"], shift_scale: float = SHIFT_SCALE
) -> Float[Tensor, "..."]:
    """Zero-shot computation of the turn-change (shift) probability from GVAP logits.

    As in the official ``ProjectionWindow.get_shift_hold``, fold the class probabilities into 2 rows
    of (current holder, next holder). Each row is the probability of speaking in the last future
    region; after normalizing so that they sum to 1, multiply the next holder's row (shift) by
    ``shift_scale`` and take the proportion. If it exceeds 0.5, shift is predicted.

    Args:
        global_logits: ``[..., 136]`` GVAP logits.
        shift_scale: Weight applied to the shift row.

    Returns:
        ``[...]`` shift probability.
    """

    probabilities = global_logits.float().softmax(dim=-1)
    # (..., 136) x (136, 2) -> (..., 2)
    rows = probabilities @ _final_future_bits().to(probabilities.device).float()
    rows = rows / rows.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    hold, shift = rows[..., 0], rows[..., 1] * shift_scale
    return shift / (hold + shift).clamp_min(1e-8)
