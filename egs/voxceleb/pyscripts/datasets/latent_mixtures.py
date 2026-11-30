# SPDX-License-Identifier: Apache-2.0

"""Select the target speaker from Mimi latent shards and form (latent, guide, speaker ID) tuples."""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import json
import random
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import webdataset as wds
from beartype import beartype
from jaxtyping import Bool, jaxtyped
from torch import Tensor
from torch.utils.data import IterableDataset

# (latent [frames, feature_dim], guide [2, frames], target speaker ID)
LatentMixture = tuple[Tensor, Tensor, str]


class LatentBatch(NamedTuple):
    """Minibatch of Mimi latent mixtures. All mixtures have the same number of frames."""

    #: float16 latents of shape ``[batch, frames, feature_dim]``.
    latents: Tensor
    #: float32 target / non-target guides of shape ``[batch, 2, frames]``.
    guides: Tensor
    #: Target speaker ID of each mixture.
    speaker_ids: list[str]


@jaxtyped(typechecker=beartype)
def target_guide(activity: Bool[np.ndarray, "speakers frames"], target: int) -> Tensor:
    """Build a float32 ``[2, frames]`` target / non-target guide from per-speaker utterance
    segments.

    Args:
        activity: ``activity.npy`` of the shard.
        target: Row index of the target speaker.

    Returns:
        Channel 0 is the target; channel 1 is the utterance segments of any other speaker.
    """

    others = np.delete(activity, target, axis=0).any(axis=0)
    return torch.from_numpy(np.stack([activity[target], others]).astype(np.float32))


@jaxtyped(typechecker=beartype)
def reference_speaker(gains_db: list[float]) -> int:
    """Return the row index of the speaker placed at 0 dB when mixing (the deterministic target for
    validation).

    Raises:
        ValueError: If no speaker is at 0 dB.
    """

    if 0.0 not in gains_db:
        raise ValueError(f"no 0 dB speaker in gains {gains_db}")
    return gains_db.index(0.0)


@jaxtyped(typechecker=beartype)
def _to_mixture(sample: dict[str, object], target: int) -> LatentMixture:
    latent = torch.from_numpy(sample["latent.npy"])
    speaker = sample["json"]["speaker_ids"][target]
    return latent, target_guide(sample["activity.npy"], target), speaker


def _worker_rng(seed: int) -> random.Random:
    """Random numbers determined per rank and worker (the same seed and number of workers give the
    same sequence).
    """

    return random.Random(f"{seed}-{wds.utils.pytorch_worker_seed()}")


def _shuffled(samples: Iterator[dict[str, object]], buffer_size: int, seed: int) -> Iterator:
    yield from wds.filters.shuffle(buffer_size, rng=_worker_rng(seed))(samples)


def _random_targets(samples: Iterator[dict[str, object]], seed: int) -> Iterator:
    rng = _worker_rng(seed + 1)
    for sample in samples:
        speakers = sample["activity.npy"].shape[0]
        yield _to_mixture(sample, rng.randrange(speakers))


def _reference_targets(samples: Iterator[dict[str, object]]) -> Iterator:
    for sample in samples:
        yield _to_mixture(sample, reference_speaker(sample["json"]["gains_db"]))


@jaxtyped(typechecker=beartype)
def train_latent_dataset(shards: list[Path], *, buffer_size: int, seed: int) -> IterableDataset:
    """IterableDataset that endlessly returns training mixtures by sampling with replacement.

    Reads shards with replacement, shuffles with a buffer of ``buffer_size``, and picks the target
    uniformly from the speakers of each mixture. The target changes each time even for the same
    mixture. Randomness is determined by ``seed`` and the rank and worker indices, so the same
    settings give the same sequence (the sequence depends on the number of workers). To avoid
    unequal sample counts across ranks and workers, delimit training by number of steps.

    Args:
        shards: Shards of the same split of Mimi latents.
        buffer_size: Size of the shuffle buffer (per worker).
        seed: Random seed.

    Returns:
        Dataset returning ``(latent [frames, feature_dim], guide [2, frames], target speaker ID)``.
    """

    return wds.DataPipeline(
        wds.ResampledShards([str(path) for path in shards], seed=seed, deterministic=True),
        wds.tarfile_to_samples(),
        partial(_shuffled, buffer_size=buffer_size, seed=seed),
        wds.decode(),
        partial(_random_targets, seed=seed),
    )


@jaxtyped(typechecker=beartype)
def validation_latent_dataset(shards: list[Path]) -> IterableDataset:
    """IterableDataset that returns validation mixtures for one pass. The target is fixed to the 0
    dB speaker.

    Shards are split across ranks and workers and read for one pass only. The set of returned
    mixtures does not depend on the number of ranks or workers (the order depends on the split).

    Args:
        shards: Shards of the same split of Mimi latents.

    Returns:
        Dataset returning the same tuples as ``train_latent_dataset``.
    """

    # When the number of ranks and workers exceeds the number of shards, some workers are empty, so
    # disable empty_check.
    dataset = wds.WebDataset(
        [str(path) for path in shards],
        shardshuffle=False,
        nodesplitter=wds.split_by_node,
        empty_check=False,
    )
    return dataset.decode().compose(_reference_targets)


@jaxtyped(typechecker=beartype)
def collate_latents(mixtures: list[LatentMixture]) -> LatentBatch:
    """Collate mixtures with the same number of frames into a minibatch."""

    latents, guides, speakers = zip(*mixtures, strict=True)
    return LatentBatch(torch.stack(latents), torch.stack(guides), list(speakers))


@jaxtyped(typechecker=beartype)
def speaker_index(manifest_path: Path, split: str) -> dict[str, int]:
    """Number the speaker IDs belonging to ``split`` in the manifest from 0 in lexicographic order.

    Args:
        manifest_path: JSONL manifest generated by ``prepare``.
        split: Target split.

    Returns:
        Mapping from speaker ID to classification label.

    Raises:
        ValueError: If ``split`` has no speakers.
    """

    speakers = sorted(
        {
            record["speaker_id"]
            for record in map(json.loads, manifest_path.read_text(encoding="utf-8").splitlines())
            if record["split"] == split
        }
    )
    if not speakers:
        raise ValueError(f"no speakers found for split {split!r} in {manifest_path}")
    return {speaker: index for index, speaker in enumerate(speakers)}
