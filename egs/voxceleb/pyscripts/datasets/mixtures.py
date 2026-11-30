# SPDX-License-Identifier: Apache-2.0

"""Plan and placement of 20-second 2–4 speaker mixtures that mix WebDataset shard audio within a
buffer.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import json
import logging
import random
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path

import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int16, jaxtyped
from torch import Tensor
from torchcodec.decoders import AudioDecoder

logger = logging.getLogger(__name__)

# Sampling rate of normalized audio.
SAMPLE_RATE = 16_000
MIXTURE_SAMPLES = 20 * SAMPLE_RATE
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4
MAX_GAIN_DB = 5.0
# Note: To remove differences in the recording level of the source audio, scale each utterance to
# this RMS before applying gain.
REFERENCE_RMS = 0.05
# Note: If silence is exactly 0, the filterbank sticks to its floor value and the statistics and
# training deviate from real recordings. Add white noise with an RMS in this range [dBFS] to each
# whole mixture.
MIN_NOISE_DB = -80.0
MAX_NOISE_DB = -60.0

# Clip lengths differ, so use "_" to skip the dimension consistency check.
Clip = tuple[str, Int16[Tensor, "_samples"]]  # noqa: F821
# (clip, start sample, gain [dB], target index, noise [dBFS], noise seed)
MixingPlan = tuple[list[Clip], list[int], list[float], int, float, int]


@jaxtyped(typechecker=beartype)
def _decode_clip(sample: dict[str, object], rng: random.Random) -> Clip:
    """Turn one shard sample into a clip of the whole utterance. Utterances longer than 20 s are
    cropped randomly.
    """

    metadata = json.loads(sample["json"])
    decoder = AudioDecoder(sample["flac"])
    stream = decoder.metadata
    if (
        stream.sample_rate != SAMPLE_RATE
        or stream.num_channels != 1
        or stream.sample_format != "s16"
    ):
        raise ValueError(f"source must be 16 kHz mono 16-bit FLAC: {sample['__key__']}")
    # (1, samples) -> (samples,)
    source = decoder.get_all_samples().data[0]
    start = rng.randint(0, max(source.numel() - MIXTURE_SAMPLES, 0))
    # Note: Floats derived from s16 are representable as k / 32768, so converting back to int16 is
    # lossless. Store as int16 to keep buffer memory at half of float32.
    clip = (source[start : start + MIXTURE_SAMPLES] * 32768.0).round().to(torch.int16)
    return metadata["speaker_id"], clip


@jaxtyped(typechecker=beartype)
def sample_layout(lengths: list[int], rng: random.Random) -> tuple[list[int], list[float], int]:
    """Randomly decide the start position, gain, and target index of each source.

    The start position is chosen uniformly and independently per source from ``[0, 20 s - length]``,
    so overlap is left to chance. The target gain is 0 dB and each non-target gain is in ``[-5, 5]``
    dB.

    Args:
        lengths: Number of samples of each source. All are 20 s or shorter.
        rng: Random number generator.

    Returns:
        Start sample, gain [dB], and target index of each source.
    """

    starts = [rng.randint(0, MIXTURE_SAMPLES - length) for length in lengths]
    target_index = rng.randrange(len(lengths))
    gains = [
        0.0 if index == target_index else rng.uniform(-MAX_GAIN_DB, MAX_GAIN_DB)
        for index in range(len(lengths))
    ]
    return starts, gains, target_index


@jaxtyped(typechecker=beartype)
def place_clips(
    clips: list[Clip],
    starts: list[int],
    gains: list[float],
    noise_db: float,
    noise_seed: int,
) -> tuple[Float[Tensor, "samples"], Bool[Tensor, "speakers samples"]]:  # noqa: F821
    """Place clips in 20 s of white noise and return the mixture and per-speaker sample-level
    utterance segments.

    Each clip is scaled to ``REFERENCE_RMS`` before applying gain. The placement interval of each
    clip is taken as its oracle utterance segment (noise is not included in the segments).

    Args:
        clips: ``(speaker ID, int16 waveform)`` of different speakers.
        starts: Start sample of each clip.
        gains: Gain of each clip [dB].
        noise_db: RMS of the white noise [dBFS].
        noise_seed: Random seed of the white noise.

    Returns:
        float32 mixture ``[20 s]`` and utterance segments ``[speakers, 20 s]`` in the order of
        ``clips``.
    """

    generator = torch.Generator().manual_seed(noise_seed)
    mixture = torch.randn(MIXTURE_SAMPLES, generator=generator) * 10.0 ** (noise_db / 20.0)
    activity = torch.zeros(len(clips), MIXTURE_SAMPLES, dtype=torch.bool)
    for index, ((_, clip), start, gain_db) in enumerate(zip(clips, starts, gains, strict=True)):
        source = clip.to(torch.float32)
        rms = source.square().mean().sqrt()
        scale = REFERENCE_RMS / rms if rms > 0 else 0.0
        end = start + clip.numel()
        mixture[start:end] += source * scale * (10.0 ** (gain_db / 20.0))
        activity[index, start:end] = True
    return mixture, activity


@jaxtyped(typechecker=beartype)
def _pop_speakers(buffer: list[Clip], count: int, rng: random.Random) -> list[Clip] | None:
    """Randomly take clips of ``count`` different speakers from the buffer. Return None if not
    found.
    """

    picked: list[int] = []
    for index in rng.sample(range(len(buffer)), len(buffer)):
        if all(buffer[index][0] != buffer[other][0] for other in picked):
            picked.append(index)
            if len(picked) == count:
                break
    else:
        return None
    clips = [buffer[index] for index in picked]
    # Starting from the largest index, swap each picked clip with the last element and pop it in
    # O(1).
    for index in sorted(picked, reverse=True):
        buffer[index] = buffer[-1]
        buffer.pop()
    return clips


@jaxtyped(typechecker=beartype)
def mixing_plans(
    clips: Iterator[Clip], buffer_size: int, rng: random.Random
) -> Iterator[MixingPlan]:
    """Accumulate clips in a buffer, take 2–4 different speakers, and plan mixtures.

    The number of speakers is chosen uniformly per mixture. Each clip is used at most once. When the
    input runs out, generate until the buffer is used up, and once the chosen number of speakers can
    no longer be met, discard the rest. Random numbers are drawn from ``rng`` in the order of
    selection, placement, and noise.

    Args:
        clips: Sequence of ``(speaker ID, int16 waveform)``.
        buffer_size: Buffer size at which mixing starts. The larger it is, the more random the
            combinations.
        rng: Random number generator used for taking speakers and placement.

    Yields:
        ``MixingPlan`` passed to ``place_clips``.
    """

    # Note: The buffer is held per DataLoader worker, so memory scales with buffer_size × workers.
    buffer: list[Clip] = []

    def pop() -> list[Clip] | None:
        return _pop_speakers(buffer, rng.randint(MIN_SPEAKERS, MAX_SPEAKERS), rng)

    def plan(picked: list[Clip]) -> MixingPlan:
        layout = sample_layout([clip.numel() for _, clip in picked], rng)
        noise_db = rng.uniform(MIN_NOISE_DB, MAX_NOISE_DB)
        return picked, *layout, noise_db, rng.getrandbits(63)

    for clip in clips:
        buffer.append(clip)
        if len(buffer) >= buffer_size and (picked := pop()):
            yield plan(picked)
    while picked := pop():
        yield plan(picked)


@jaxtyped(typechecker=beartype)
def _decode_clips(samples: Iterator[dict[str, object]], rng: random.Random) -> Iterator[Clip]:
    for sample in samples:
        yield _decode_clip(sample, rng)


@jaxtyped(typechecker=beartype)
def seeded_mixing_plans(
    samples: Iterator[dict[str, object]], buffer_size: int, seed: int
) -> Iterator[MixingPlan]:
    """Plan mixtures only within a shard, using a generator initialized with ``(seed, shard name)``
    for each shard.

    If the shard contents, ``buffer_size``, and ``seed`` are the same, the same sequence of plans is
    obtained for each shard regardless of which set of shards is read.

    Args:
        samples: Sequence of samples of shards that have ``__url__``. Must be contiguous per shard.
        buffer_size: Size of the ``mixing_plans`` buffer.
        seed: Random seed of the mixing.

    Yields:
        Per-shard ``MixingPlan``.
    """

    for url, shard_samples in groupby(samples, key=lambda sample: sample["__url__"]):
        rng = random.Random(f"{seed}:{Path(url).name}")
        yield from mixing_plans(_decode_clips(shard_samples, rng), buffer_size, rng)
