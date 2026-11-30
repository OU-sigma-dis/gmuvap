# SPDX-License-Identifier: Apache-2.0

"""Build the models for the 2 conditions being compared. The VAP backbone and fusion part are the
same; the per-speaker streams differ.

- ``muvap``: ASD embeddings from the frontal camera (official MuVAP). It has no current-utterance
  head.
- ``gmuvap``: concatenation of ASD embeddings and the GSE profile (proposed method). Each part is
  normalized and projected and then summed; it has the current-utterance head (which updates the
  profile in the inference loop) and the layers before it.

Both conditions place ``svap_layers`` layers before the SVAP head, and all temporal attention reads
only the most recent ``context_frames``. The VAP backbone is frozen with the weights of the official
``vap-role-mimi-12hz``.
"""

from logging import getLogger
from pathlib import Path

import torch
import yaml
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig, OmegaConf
from torch import nn

from gmuvap.blocks.redimnet import StageConfig
from gmuvap.networks import EMBEDDING_DIM, GuidedFastDiar, MuVAP

logger = getLogger(__name__)

ASD_DIM = 512
CONDITIONS = ("muvap", "gmuvap")


@jaxtyped(typechecker=beartype)
def uses_gse(condition: str) -> bool:
    """Whether the condition uses the GSE profile."""

    return condition == "gmuvap"


@jaxtyped(typechecker=beartype)
def load_gse(checkpoint_path: Path) -> GuidedFastDiar:
    """Build GuidedFastDiar from a VoxCeleb-recipe checkpoint with its saved config and weights."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    settings = checkpoint["config"]["model"]
    gse = GuidedFastDiar(
        settings["channels"],
        settings["freq"],
        [StageConfig(*stage) for stage in settings["stages"]],
        settings["out_channels"],
    )
    gse.load_state_dict(checkpoint["model"])
    logger.info("Loaded GSE from %s (step %s)", checkpoint_path, checkpoint.get("step"))
    return gse


@jaxtyped(typechecker=beartype)
def set_train_mode(model: nn.Module, frozen: list[nn.Module]) -> None:
    """Set training mode, keeping frozen modules in eval mode so BatchNorm statistics stay fixed."""

    model.train()
    for module in frozen:
        module.eval()


@jaxtyped(typechecker=beartype)
def build_model(settings: DictConfig, vap_weights: Path) -> tuple[MuVAP, list[nn.Module]]:
    """Build the ``settings.condition`` model and the frozen modules kept in eval mode even during
    training.

    Args:
        settings: ``train`` config (may be the one saved in a checkpoint).
        vap_weights: Directory of the official ``vap-role-mimi-12hz`` (``config.yaml`` and
            ``weights.pt``).

    Returns:
        ``MuVAP`` and the frozen modules.

    Raises:
        ValueError: If the condition is unknown.
    """

    condition = settings.condition
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    vap_config = yaml.safe_load((vap_weights / "config.yaml").read_text())["vap"]
    proposed = uses_gse(condition)
    muvap = MuVAP(
        vap_config,
        OmegaConf.to_container(settings.fusion),
        ASD_DIM + EMBEDDING_DIM if proposed else ASD_DIM,
        stream_dims=[ASD_DIM, EMBEDDING_DIM] if proposed else None,
        speaker_layers=settings.speaker_layers if proposed else 0,
        context_frames=settings.context_frames,
        activity_head=proposed,
        svap_layers=settings.svap_layers,
    )
    # The official release does not include the frozen Mimi and has only the VAP backbone weights.
    muvap.vap.load_state_dict(torch.load(vap_weights / "weights.pt", weights_only=True))
    logger.info("Loaded the VAP from %s", vap_weights)
    # As in the official MuVAP, the VAP backbone is frozen and only the fusion part is trained.
    muvap.vap.requires_grad_(False)
    return muvap, [muvap.vap]


@jaxtyped(typechecker=beartype)
def trained_weights(model: MuVAP) -> dict[str, torch.Tensor]:
    """Return the trained weights (excluding the frozen VAP backbone ``vap.*``).

    The VAP backbone is left as the official weights and is not saved (to avoid redistributing the
    official weights).
    """

    state = model.state_dict()
    return {name: value for name, value in state.items() if not name.startswith("vap.")}


@jaxtyped(typechecker=beartype)
def load_trained_weights(model: MuVAP, weights: dict[str, torch.Tensor]) -> None:
    """Load ``trained_weights``. The VAP backbone stays as the official weights loaded by
    ``build_model``.

    Raises:
        ValueError: If weights other than the VAP backbone are missing or extra.
    """

    weights = {name: value for name, value in weights.items() if not name.startswith("vap.")}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [name for name in missing if not name.startswith("vap.")]
    if missing or unexpected:
        raise ValueError(f"missing {missing}, unexpected {unexpected}")
