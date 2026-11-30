# SPDX-License-Identifier: Apache-2.0

"""Write normalized VoxCeleb audio to WebDataset shards."""

from logging import getLogger
from pathlib import Path

import hydra
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.preparation.shards import write_source_shards

logger = getLogger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Write to ``config.data_root/shards`` using the settings in ``config.shards``.

    Args:
        config: Config resolved by Hydra.
    """

    data_root = Path(config.data_root)
    shards = write_source_shards(
        data_root,
        data_root / "manifests" / "voxceleb.jsonl",
        max_shard_bytes=config.shards.max_shard_bytes,
        seed=config.shards.seed,
    )
    logger.info("Wrote shards for splits: %s", ", ".join(shards))


if __name__ == "__main__":
    main()
