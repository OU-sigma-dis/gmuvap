# SPDX-License-Identifier: Apache-2.0

"""Turn audio mixed deterministically from shard audio into Mimi pre-quantization continuous latents
and write them to shards.
"""

from logging import getLogger
from pathlib import Path

import hydra
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from gmuvap.functional.triton_fp32 import use_triton_layers
from gmuvap.transforms.mimi_latents import MimiLatentEncoder, normalize_loudness
from pyscripts.tokenization.mimi_latents import LatentTasks, Task, write_latent_shards

logger = getLogger(__name__)


@jaxtyped(typechecker=beartype)
def _tasks(data_root: Path, settings: DictConfig) -> tuple[list[Task], int]:
    """Return the tasks of output shards not yet created and the total number of tasks."""

    tasks: list[Task] = []
    total = 0
    for split, iterations in settings.iterations.items():
        sources = sorted((data_root / "shards" / split).glob("*.tar"))
        if not sources:
            raise FileNotFoundError(f"no shards found for split {split!r} in {data_root}")
        for iteration in range(iterations):
            for source in sources:
                output = (
                    Path(settings.output_root)
                    / "shards"
                    / split
                    / (f"{source.stem}-it{iteration}.tar")
                )
                total += 1
                if not output.exists():
                    tasks.append((source, settings.seed + iteration, output))
    return tasks, total


def _single_thread_worker(_: int) -> None:
    # Note: Since as many processes as workers run side by side, use a single compute thread per
    # worker to avoid contention.
    torch.set_num_threads(1)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Create all output shards not yet created, using the settings in ``config.mimi_latents``.

    Pass ``i`` of split ``s`` mixes each original shard with the mixing random seed ``seed + i``.
    Existing output shards are skipped, so after an interruption a rerun resumes where it left off.

    Args:
        config: Config resolved by Hydra.
    """

    settings = config.mimi_latents
    logger.info("Mimi latent settings: %s", OmegaConf.to_container(settings, resolve=True))
    tasks, total = _tasks(Path(config.data_root), settings)
    logger.info("%d of %d output shards remain", len(tasks), total)
    if not tasks:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        logger.warning("CUDA is unavailable; extracting Mimi latents on CPU")
    model = MimiLatentEncoder.from_pretrained(settings.model, settings.revision).to(device)
    if settings.triton and device.type == "cuda":
        use_triton_layers(model.encoder)
        use_triton_layers(model.encoder_transformer)
    logger.info("Loaded %s@%s on %s", settings.model, settings.revision, device)

    @torch.inference_mode()
    def encode(waveform: Tensor) -> Tensor:
        # As in the official MuVAP, equalize the volume of each mixture before encoding.
        return model(normalize_loudness(waveform))

    loader = DataLoader(
        LatentTasks(tasks, settings.buffer_size),
        batch_size=None,
        num_workers=settings.num_workers,
        worker_init_fn=_single_thread_worker,
        pin_memory=device.type == "cuda",
    )
    written = write_latent_shards(loader, encode, device, settings.batch_size)
    logger.info("Wrote %d mixtures to %s", written, settings.output_root)


if __name__ == "__main__":
    main()
