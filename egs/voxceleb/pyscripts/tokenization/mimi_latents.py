# SPDX-License-Identifier: Apache-2.0

"""Turn deterministically mixed 2–4 speaker mixtures into shards of Mimi continuous latents and
per-speaker utterance segments.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import json
import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import torch
import webdataset as wds
from beartype import beartype
from einops import rearrange
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info
from tqdm import tqdm

from pyscripts.datasets.mixtures import (
    MIXTURE_SAMPLES,
    SAMPLE_RATE,
    place_clips,
    seeded_mixing_plans,
)

logger = logging.getLogger(__name__)

# One frame of Mimi at 12.5 Hz expressed as a number of samples of the 16 kHz mixture (80 ms).
FRAME_SAMPLES = SAMPLE_RATE * 2 // 25
MIMI_FRAMES = MIXTURE_SAMPLES // FRAME_SAMPLES

# (original shard, mixing random seed, output shard)
Task = tuple[Path, int, Path]
# Worker output for one mixture. An element holding only ``done`` marks the end of an output shard.
Item = dict[str, object]
# (B, 20 s at 16 kHz) -> (B, frames, feature_dim)
Encoder = Callable[[Tensor], Tensor]


@jaxtyped(typechecker=beartype)
def frame_activity(
    activity: Bool[Tensor, "speakers samples"],
) -> Bool[Tensor, "speakers frames"]:
    """Reduce sample-level utterance segments to Mimi 80 ms frames.

    Frame ``k`` is active if there is even one sample of speech in ``[1280 k, 1280 (k + 1))`` at 16
    kHz. Mimi is causal, so the latent of frame ``k`` is determined by the audio up to the end of
    this interval.
    """

    # (speakers, samples) -> (speakers, frames, window) -> (speakers, frames)
    framed = rearrange(
        activity, "speakers (frames window) -> speakers frames window", window=FRAME_SAMPLES
    )
    return framed.any(dim=-1)


class LatentTasks(IterableDataset):
    """Distribute the mixing for each output shard to DataLoader workers and return 16 kHz mixtures.

    Each task mixes only within the original shard via ``seeded_mixing_plans``. The same
    ``(shard, seed)`` gives the same sequence of mixtures regardless of the number of workers. At
    the end of a task, ``{"output": ..., "done": True}`` is returned.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, tasks: list[Task], buffer_size: int) -> None:
        """
        Args:
            tasks: Sequence of ``(original shard, mixing random seed, output shard)``.
            buffer_size: Size of the ``mixing_plans`` buffer.
        """

        self.tasks = tasks
        self.buffer_size = buffer_size

    def __iter__(self) -> Iterator[Item]:
        worker = get_worker_info()
        tasks = self.tasks if worker is None else self.tasks[worker.id :: worker.num_workers]
        for source, seed, output in tasks:
            yield from _task_items(source, seed, output, self.buffer_size)
            yield {"output": str(output), "done": True}


@jaxtyped(typechecker=beartype)
def _task_items(source: Path, seed: int, output: Path, buffer_size: int) -> Iterator[Item]:
    samples = wds.WebDataset(
        [str(source)], shardshuffle=False, nodesplitter=None, workersplitter=None
    )
    plans = seeded_mixing_plans(iter(samples), buffer_size, seed)
    for index, (clips, starts, gains, _, noise_db, noise_seed) in enumerate(plans):
        mixture, activity = place_clips(clips, starts, gains, noise_db, noise_seed)
        yield {
            "output": str(output),
            "key": f"{output.stem}-{index:06d}",
            "waveform": mixture,
            "activity": frame_activity(activity),
            "metadata": {
                "speaker_ids": [speaker for speaker, _ in clips],
                "start_samples": starts,
                "gains_db": gains,
                "noise_db": noise_db,
                "source_shard": source.name,
                "seed": seed,
            },
        }


@jaxtyped(typechecker=beartype)
def encode_batch(
    waveforms: list[Tensor], encoder: Encoder, device: torch.device, batch_size: int
) -> Float[Tensor, "batch frames feature_dim"]:
    """Turn 16 kHz mixtures into continuous latents with ``encoder``.

    MIOpen repeats its kernel search for each new batch shape, so a partial batch is
    padded with silence up to ``batch_size`` to keep the shape, and the outputs for the padding are
    discarded.

    Args:
        waveforms: 20 s 16 kHz mixtures (at most ``batch_size``).
        encoder: Function returning ``[B, frames, feature_dim]`` from 16 kHz ``[B, samples]``.
        device: Device of ``encoder``.
        batch_size: Batch size to pad to.

    Returns:
        float16 latents on CPU ``[len(waveforms), 250, feature_dim]``.

    Raises:
        ValueError: If the number of output frames is not 250.
    """

    count = len(waveforms)
    # (B, samples)
    batch = torch.stack(waveforms + [torch.zeros(MIXTURE_SAMPLES)] * (batch_size - count))
    latents = encoder(batch.to(device, non_blocking=True))[:count].half().cpu()
    if latents.shape[1] != MIMI_FRAMES:
        raise ValueError(f"expected {MIMI_FRAMES} Mimi frames, got {latents.shape[1]}")
    logger.debug("Encoded batch: waveform=%s latents=%s", tuple(batch.shape), tuple(latents.shape))
    return latents


@jaxtyped(typechecker=beartype)
def write_latent_shards(
    items: Iterable[Item], encoder: Encoder, device: torch.device, batch_size: int
) -> int:
    """Turn elements of ``LatentTasks`` into latents in batches and write them to output shards.

    Each sample has ``latent.npy`` (float16 ``[250, feature_dim]``), ``activity.npy``
    (bool ``[speakers, 250]``, in the order of ``speaker_ids``) and ``json``. The target is not
    saved and is chosen from ``activity`` at training time. An output shard is renamed from ``.tmp``
    after it is fully written, so existing output shards are complete even after an interruption.

    Args:
        items: Sequence of ``LatentTasks`` elements (may come via a DataLoader).
        encoder: ``encoder`` of ``encode_batch``.
        device: Device of ``encoder``.
        batch_size: Number of mixtures encoded at once on the GPU.

    Returns:
        Number of mixtures written.
    """

    writers: dict[str, wds.TarWriter] = {}
    pending: list[Item] = []
    written = 0
    closed = 0

    def flush() -> None:
        nonlocal written
        if not pending:
            return
        latents = encode_batch([item["waveform"] for item in pending], encoder, device, batch_size)
        for item, item_latent in zip(pending, latents, strict=True):
            writers[item["output"]].write(
                {
                    "__key__": item["key"],
                    "latent.npy": item_latent.numpy(),
                    "activity.npy": item["activity"].numpy(),
                    "json": json.dumps(item["metadata"]).encode("utf-8"),
                }
            )
        written += len(pending)
        pending.clear()
        progress.update(len(latents))

    progress = tqdm(desc="Mimi latents", unit="mixture")
    for item in items:
        output = item["output"]
        if item.get("done"):
            # Close after writing everything, including the portions for other shards.
            flush()
            if output in writers:
                writers.pop(output).close()
                Path(output + ".tmp").rename(output)
                closed += 1
                logger.info("Wrote %s (%d shards, %d mixtures so far)", output, closed, written)
            continue
        if output not in writers:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            writers[output] = wds.TarWriter(output + ".tmp")
        pending.append(item)
        if len(pending) == batch_size:
            flush()
    flush()
    progress.close()
    if writers:
        raise RuntimeError(f"unfinished output shards: {sorted(writers)}")
    return written
