# SPDX-License-Identifier: Apache-2.0

"""Fetch the official MuVAP weights from the HF Hub.

When ``download.release`` is set, also fetch the paper's trained models (GSE and the 5 AMI models)
and the ASD embeddings computed from AMI frontal camera video (for the meetings in
``download.splits``). The release repo has the same layout as ``data_root``
(``experiments/<name>/best.pt``, ``asd/``), so it is placed as is.
"""

from logging import getLogger
from pathlib import Path

import hydra
from beartype import beartype
from huggingface_hub import snapshot_download
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.preparation.ami import read_split

logger = getLogger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Fetch the ``official`` (and ``release``) repos.

    Args:
        config: Hydra-resolved config.
    """

    official = config.official
    snapshot_download(
        repo_id=official.hf_repo,
        revision=str(official.hf_revision),
        local_dir=str(Path(official.root)),
        allow_patterns=["vap-role-mimi-12hz/*", "asd-mimi/*"],
    )
    logger.info("Downloaded %s@%s to %s", official.hf_repo, official.hf_revision, official.root)
    if config.download.release:
        release = config.release
        # ASD embeddings are fetched only for the meetings in download.splits.
        split_lists = Path(hydra.utils.get_original_cwd()) / "conf" / "splits"
        meetings = [
            meeting
            for split in config.download.splits
            for meeting in read_split(split_lists / f"{split}.txt")
        ]
        snapshot_download(
            repo_id=release.hf_repo,
            revision=str(release.hf_revision),
            local_dir=str(Path(config.data_root)),
            allow_patterns=["experiments/*/best.pt"] + [f"asd/{name}.*" for name in meetings],
        )
        logger.info(
            "Downloaded %s@%s to %s", release.hf_repo, release.hf_revision, config.data_root
        )


if __name__ == "__main__":
    main()
