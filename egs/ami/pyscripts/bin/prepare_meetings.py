# SPDX-License-Identifier: Apache-2.0

"""Build the per-meeting shards of the AMI meetings in ``meetings.splits``.

Reads the participants and word timings from the AMI annotations and the meeting length from the
Mix-Headset audio (both fetched in stage 1), and writes
``meetings.root/shards/<split>/<meeting>.tar`` (``pyscripts.preparation.ami``). Existing shards
are skipped, so an interrupted run resumes where it left off.
"""

import logging
from pathlib import Path

import hydra
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.preparation.ami import (
    audio_samples,
    read_speakers,
    read_split,
    read_words,
    write_meeting,
)

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Write the shards of all meetings in ``meetings.splits`` that do not exist yet.

    Args:
        config: Hydra-resolved config.
    """

    settings = config.meetings
    annotations = Path(settings.annotations)
    speakers = read_speakers(annotations)
    split_lists = Path(hydra.utils.get_original_cwd()) / "conf" / "splits"
    tasks = [
        (split, meeting)
        for split in settings.splits
        for meeting in read_split(split_lists / f"{split}.txt")
    ]
    for number, (split, meeting) in enumerate(tasks, start=1):
        output = Path(settings.root) / "shards" / split / f"{meeting}.tar"
        if output.exists():
            continue
        meeting_speakers = speakers[meeting]
        words = [read_words(annotations, meeting, speaker.agent) for speaker in meeting_speakers]
        audio = Path(settings.audio_root) / meeting / "audio" / f"{meeting}.Mix-Headset.wav"
        write_meeting(output, meeting, split, meeting_speakers, words, audio_samples(audio))
        logger.info("[%d/%d] Wrote %s", number, len(tasks), output)


if __name__ == "__main__":
    main()
