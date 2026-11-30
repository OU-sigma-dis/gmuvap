# SPDX-License-Identifier: Apache-2.0

"""Fetch the VoxCeleb1/2 audio archives and the VoxCeleb1-O trial."""

from logging import getLogger
from pathlib import Path

import hydra
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.preparation.voxceleb import download_voxceleb

logger = getLogger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Fetch VoxCeleb into ``config.data_root/raw`` using the settings in ``config.download``.

    Args:
        config: Config resolved by Hydra.
    """

    paths = download_voxceleb(
        Path(config.data_root),
        repo_id=config.download.hf_repo,
        revision=str(config.download.hf_revision),
        trial_url=config.download.trial_url,
    )
    logger.info("Downloaded %d VoxCeleb files", len(paths))


if __name__ == "__main__":
    main()
