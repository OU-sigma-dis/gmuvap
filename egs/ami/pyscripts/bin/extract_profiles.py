# SPDX-License-Identifier: Apache-2.0

"""Save the GSE profile of each participant of each AMI meeting, per meeting.

Give the frozen GSE from ``gse_checkpoint`` the Mimi latents of the mixed audio and the
participants' speech segments as the guide, and compute the cumulative mean of the target frames
from the start of the meeting (``pyscripts.networks.profiles``). The output is
``profiles.root/<meeting>.npy`` (float16 ``[participants, frames, 192]``); meetings that already
exist are skipped, so an interrupted run resumes where it left off. This is the paper's oracle
profile (guided by the ground-truth speech segments), used for training and oracle evaluation.
"""

import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.datasets.meetings import load_meetings
from pyscripts.networks.conditions import load_gse
from pyscripts.networks.profiles import meeting_profiles

logger = logging.getLogger(__name__)


@jaxtyped(typechecker=beartype)
def extract(config: DictConfig) -> None:
    """Write the profiles of all meetings in ``meetings.root`` to ``profiles.root``.

    Args:
        config: Hydra-resolved config.

    Raises:
        ValueError: If ``profiles.context_frames`` is shorter than the GSE receptive field.
    """

    settings = config.profiles
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gse = load_gse(Path(config.gse_checkpoint)).to(device).eval()
    if gse.backbone.receptive_field - 1 > settings.context_frames:
        raise ValueError(
            f"context_frames {settings.context_frames} is shorter than the GSE receptive field"
        )
    shards = [
        shard
        for split in settings.splits
        for shard in sorted((Path(config.meetings.root) / "shards" / split).glob("*.tar"))
    ]
    for number, shard in enumerate(shards, start=1):
        output = Path(settings.root) / f"{shard.stem}.npy"
        if output.exists():
            continue
        meeting = load_meetings([shard], Path(config.mimi_latents.root), None)[0]
        profiles = meeting_profiles(
            gse,
            torch.from_numpy(np.array(meeting.latents)).to(device).float(),
            torch.from_numpy(np.array(meeting.activity)).to(device),
            settings.chunk_frames,
            settings.context_frames,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f"{output.name}.tmp.npy")
        np.save(temporary, profiles)
        temporary.replace(output)
        logger.info("[%d/%d] Wrote %s %s", number, len(shards), output, profiles.shape)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Save profiles with the settings in ``config.profiles``.

    Args:
        config: Hydra-resolved config.
    """

    extract(config)


if __name__ == "__main__":
    main()
