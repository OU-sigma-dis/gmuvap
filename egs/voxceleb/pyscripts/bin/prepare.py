# SPDX-License-Identifier: Apache-2.0

"""Normalize fetched VoxCeleb to 16 kHz mono 16-bit FLAC and generate manifests."""

from logging import getLogger
from pathlib import Path

import hydra
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.preparation.voxceleb import prepare_voxceleb

logger = getLogger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Prepare everything under ``config.data_root`` using the settings in ``config.prepare``.

    Args:
        config: Config resolved by Hydra.
    """

    manifest = prepare_voxceleb(
        Path(config.data_root),
        sample_rate=config.prepare.sample_rate,
        validation_fraction=config.prepare.validation_fraction,
        validation_seed=config.prepare.validation_seed,
        num_workers=config.prepare.num_workers,
    )
    logger.info("Prepared VoxCeleb manifest at %s", manifest)


if __name__ == "__main__":
    main()
