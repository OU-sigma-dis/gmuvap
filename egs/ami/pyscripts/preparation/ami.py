# SPDX-License-Identifier: Apache-2.0

"""Build per-meeting shards (participants and word-level activity) from the AMI annotations.

Each meeting becomes one WebDataset shard ``<root>/shards/<split>/<meeting>.tar`` holding a single
sample keyed by the meeting ID, with ``activity.npy`` (bool ``[speakers, frames]``, 12.5 Hz) and
``json`` (``meeting``, ``split``, ``samples_16k``, ``frame_rate``, ``speakers`` and ``words``).
Speakers are ordered by their NXT agent letter (``A``, ``B``, ...).
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import json
import logging
import math
import wave
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import webdataset as wds
from beartype import beartype
from jaxtyping import Bool, jaxtyped

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_RATE = 12.5
# One Mimi frame (80 ms) in 16 kHz samples.
FRAME_SAMPLES = 1_280

Word = tuple[float, float, str]


@dataclass(frozen=True)
class Speaker:
    """One participant of a meeting.

    Attributes:
        agent: NXT agent letter (``A``-``E``), used in the word file names.
        channel: Number of the participant's headset (``Headset-<channel>.wav``).
        global_name: Participant ID, consistent across meetings.
        role: Role in scenario meetings (empty in other meetings).
    """

    agent: str
    channel: int
    global_name: str
    role: str


@jaxtyped(typechecker=beartype)
def read_split(path: Path) -> list[str]:
    """Read a split list with one meeting ID per line."""

    return [line.strip() for line in path.read_text("utf-8").splitlines() if line.strip()]


@jaxtyped(typechecker=beartype)
def read_speakers(annotations: Path) -> dict[str, list[Speaker]]:
    """Read the participants of each meeting from ``corpusResources/meetings.xml``, ordered by
    their NXT agent letter.

    Args:
        annotations: Directory of the extracted ``ami_public_manual`` annotations.

    Returns:
        Participants per meeting ID.
    """

    root = ET.parse(annotations / "corpusResources" / "meetings.xml").getroot()
    speakers = {}
    for meeting in root.iter("meeting"):
        speakers[meeting.get("observation")] = sorted(
            (
                Speaker(
                    agent=speaker.get("nxt_agent"),
                    channel=int(speaker.get("channel")),
                    global_name=speaker.get("global_name"),
                    role=speaker.get("role") or "",
                )
                for speaker in meeting.findall("speaker")
            ),
            key=lambda speaker: speaker.agent,
        )
    return speakers


@jaxtyped(typechecker=beartype)
def read_words(annotations: Path, meeting: str, agent: str) -> list[Word]:
    """Read one participant's words as ``(start [s], end [s], spelling)`` in time order.

    Punctuation (``punc="true"``) and words with a missing time or a non-positive duration are
    left out. The word times come from forced alignment of the manual transcription.

    Args:
        annotations: Directory of the extracted ``ami_public_manual`` annotations.
        meeting: Meeting ID.
        agent: NXT agent letter.

    Returns:
        Word intervals.
    """

    root = ET.parse(annotations / "words" / f"{meeting}.{agent}.words.xml").getroot()
    words = []
    skipped = 0
    for word in root.iter("w"):
        if word.get("punc"):
            continue
        start, end = word.get("starttime"), word.get("endtime")
        if start is None or end is None or float(end) <= float(start):
            skipped += 1
            continue
        words.append((float(start), float(end), word.text or ""))
    if skipped:
        logger.debug(
            "Skipped %d words without a positive duration in %s.%s", skipped, meeting, agent
        )
    return sorted(words)


@jaxtyped(typechecker=beartype)
def audio_samples(path: Path) -> int:
    """Return the number of samples per channel of a 16 kHz wav file from its header.

    Raises:
        ValueError: If the audio is not 16 kHz.
    """

    with wave.open(str(path)) as audio:
        if audio.getframerate() != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz audio: {path}")
        return audio.getnframes()


@jaxtyped(typechecker=beartype)
def word_activity(words: list[list[Word]], frames: int) -> Bool[np.ndarray, "speakers frames"]:
    """Turn each participant's word intervals into activity on 80 ms frames.

    Frame ``k`` (``[0.08 k, 0.08 (k + 1))`` s) is active when it overlaps a word interval
    ``[start, end)``.

    Args:
        words: ``(start [s], end [s], spelling)`` per participant.
        frames: Number of frames. Word intervals beyond it are cut off.

    Returns:
        Activity ``[len(words), frames]``.
    """

    activity = np.zeros((len(words), frames), dtype=bool)
    for speaker, speaker_words in enumerate(words):
        for start, end, _ in speaker_words:
            # Round away the floating-point error of converting times with two decimals to frames.
            first = math.floor(round(start * FRAME_RATE, 6))
            last = math.ceil(round(end * FRAME_RATE, 6))
            activity[speaker, first : min(last, frames)] = True
    return activity


@jaxtyped(typechecker=beartype)
def write_meeting(
    output: Path,
    meeting: str,
    split: str,
    speakers: list[Speaker],
    words: list[list[Word]],
    samples: int,
) -> None:
    """Write one meeting to a single-sample shard, renaming it from ``.tmp`` once fully written.

    Args:
        output: Path of the output shard.
        meeting: Meeting ID.
        split: Split name.
        speakers: Participants.
        words: Word intervals per participant, in the order of ``speakers``.
        samples: Length of the meeting in 16 kHz samples.
    """

    frames = math.ceil(samples / FRAME_SAMPLES)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with wds.TarWriter(str(temporary)) as writer:
        writer.write(
            {
                "__key__": meeting,
                "activity.npy": word_activity(words, frames),
                "json": json.dumps(
                    {
                        "meeting": meeting,
                        "split": split,
                        "samples_16k": samples,
                        "frame_rate": FRAME_RATE,
                        "speakers": [asdict(speaker) for speaker in speakers],
                        "words": words,
                    }
                ).encode("utf-8"),
            }
        )
    temporary.rename(output)
