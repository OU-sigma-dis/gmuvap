# SPDX-License-Identifier: Apache-2.0

"""Cut training/evaluation windows with per-speaker streams laid out side by side from AMI meetings.

The mixed microphone audio is the continuous Mimi latents of Mix-Headset
(``extract_mimi_latents``), and the per-speaker video is the ASD embeddings of the front camera
(``extract_asd``). The model treats all speakers symmetrically. There are at most ``max_speakers``
speakers, and utterances of participants who do not fit are used only as non-targets of the guide.
"""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import random
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import webdataset as wds
from beartype import beartype
from jaxtyping import jaxtyped
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, get_worker_info

# Number of frames by which the input profile is delayed.
PROFILE_DELAY_FRAMES = 1


class Meeting(NamedTuple):
    """Latents, speech activity, and ASD embeddings of one meeting. Arrays are memory-mapped."""

    name: str
    #: ``[frames, 512]`` continuous Mimi latents of Mix-Headset (float16).
    latents: np.ndarray
    #: ``[speakers, frames]`` word-level speech activity.
    activity: np.ndarray
    #: ID (``global_name``) that has the same value for the same participant across meetings.
    speaker_ids: list[str]
    #: ``[streams, frames, 512]`` ASD embeddings (float16; the last stream is the blank face).
    #: ``None`` when ASD is not used.
    asd: np.ndarray | None
    #: Index of each participant's ``asd`` stream (participants without a front camera get the blank
    #: face). Empty when ASD is not used.
    asd_rows: list[int]
    #: ``[speakers, frames]`` times at which the face is visible. ``None`` when ASD is not used.
    visible: np.ndarray | None
    #: ``[speakers, frames, 192]`` GSE profiles (``extract_profiles``, float16). The mean of each
    #: participant's target frames accumulated from the start of the meeting up to that time.
    #: ``None`` when not used.
    profiles: np.ndarray | None = None
    #: First frame at which each participant's profile is valid (the number of frames if none).
    first_active: list[int] | None = None


class Window(NamedTuple):
    """One window cut with the speakers laid out side by side."""

    #: ``[frames, 512]`` Mimi latents of the mixed microphone audio (float16).
    latents: Tensor
    #: ``[max_speakers, frames]`` speech activity of the speakers.
    activity: Tensor
    #: ``[max_speakers]`` speakers that are present.
    present: Tensor
    #: ``global_name`` of each speaker (empty string for absent speakers).
    speaker_ids: list[str]
    #: ``[max_speakers, frames, 512]`` ASD embeddings (float16). ``None`` when ASD is not used.
    asd: Tensor | None
    #: ``[max_speakers, frames]`` times at which the face is visible. ``None`` when ASD is not used.
    visible: Tensor | None
    #: ``[frames, 512]`` ASD embedding of the blank face (float16). ``None`` when ASD is not used.
    blank: Tensor | None
    #: ``[max_speakers, frames, 192]`` profiles (float16). ``None`` when not used.
    profiles: Tensor | None = None
    #: ``[max_speakers, frames]`` times at which the profile is valid (the speaker has already
    #: spoken).
    profile_valid: Tensor | None = None


class WindowBatch(NamedTuple):
    """Minibatch of ``Window``s. A batch axis is prepended to each tensor."""

    latents: Tensor
    activity: Tensor
    present: Tensor
    speaker_ids: list[list[str]]
    asd: Tensor | None
    visible: Tensor | None
    blank: Tensor | None
    profiles: Tensor | None = None
    profile_valid: Tensor | None = None


@jaxtyped(typechecker=beartype)
def load_meetings(
    shards: list[Path],
    latents_root: Path,
    asd_root: Path | None,
    profiles_root: Path | None = None,
) -> list[Meeting]:
    """Read per-meeting shards and the latents (and ASD embeddings, profiles) of the same meeting.

    Args:
        shards: List of ``shards/<split>/<meeting>.tar``.
        latents_root: Directory holding the ``<split>/<meeting>.npy`` latents.
        asd_root: Directory holding the ``<meeting>.npy`` and ``<meeting>.npz`` ASD embeddings. ASD
            is not read if ``None``.
        profiles_root: Directory holding the ``<meeting>.npy`` GSE profiles. Profiles are not read
            if ``None``.

    Returns:
        List of meetings.

    Raises:
        ValueError: If the frame counts of the latents, ASD, or profiles, or the ASD participants,
            do not match the shard.
    """

    meetings = []
    for shard in shards:
        # Note: By default shards are split across DataLoader workers, so with a single shard the
        # second and later workers get nothing and fail. Every shard is read in full, one at a
        # time, so they are not split.
        reader = wds.WebDataset([str(shard)], shardshuffle=False, workersplitter=None)
        sample = next(iter(reader.decode()))
        name = sample["json"]["meeting"]
        activity = sample["activity.npy"]
        speaker_ids = [speaker["global_name"] for speaker in sample["json"]["speakers"]]
        latents = np.load(latents_root / shard.parent.name / f"{name}.npy", mmap_mode="r")
        if latents.shape[0] != activity.shape[1]:
            raise ValueError(
                f"{name}: {latents.shape[0]} latent frames, {activity.shape[1]} labels"
            )
        asd, rows, visible = None, [], None
        if asd_root is not None:
            embeddings = np.load(asd_root / f"{name}.npy", mmap_mode="r")
            info = np.load(asd_root / f"{name}.npz")
            cameras = info["speakers"].tolist()
            if not set(cameras) <= set(speaker_ids):
                raise ValueError(f"{name}: ASD speakers {cameras} not in {speaker_ids}")
            if embeddings.shape[1] != activity.shape[1]:
                raise ValueError(f"{name}: {embeddings.shape[1]} ASD frames")
            # Keep only the stream indices in the shard's participant order, as memory maps.
            # Participants without a front camera are assigned the last blank-face stream, and their
            # face is treated as not visible.
            rows = [
                cameras.index(speaker) if speaker in cameras else len(cameras)
                for speaker in speaker_ids
            ]
            visible = np.zeros((len(speaker_ids), activity.shape[1]), dtype=bool)
            for index, speaker in enumerate(speaker_ids):
                if speaker in cameras:
                    visible[index] = info["visible"][cameras.index(speaker)]
            asd = embeddings
        meeting = Meeting(name, latents, activity, speaker_ids, asd, rows, visible)
        if profiles_root is not None:
            meeting = with_profiles(meeting, np.load(profiles_root / f"{name}.npy", mmap_mode="r"))
        meetings.append(meeting)
    return meetings


@jaxtyped(typechecker=beartype)
def with_profiles(meeting: Meeting, profiles: np.ndarray) -> Meeting:
    """Attach ``[participants, frames, 192]`` profiles (0 before speaking) to a meeting.

    Raises:
        ValueError: If the profile shape does not match the speech activity.
    """

    if profiles.shape[:2] != meeting.activity.shape:
        raise ValueError(
            f"{meeting.name}: profiles {profiles.shape} for activity {meeting.activity.shape}"
        )
    frames = meeting.activity.shape[1]
    # The profile before speaking is 0. Derive the first active frame from the profile itself so
    # that the ground-truth speech activity is not leaked when the guide is estimated.
    # (P, T, 192) -> (P, T)
    nonzero = (profiles[..., :8] != 0).any(axis=-1)
    first_active = [int(row.argmax()) if row.any() else frames for row in nonzero]
    return meeting._replace(profiles=profiles, first_active=first_active)


@jaxtyped(typechecker=beartype)
def cut_window(
    meeting: Meeting, start: int, frames: int, speakers: list[int], max_speakers: int
) -> Window:
    """Cut ``[start, start + frames)`` of a meeting, laying out the participants in ``speakers`` in
    that order.

    Args:
        meeting: Meeting.
        start: First frame of the window.
        frames: Number of frames in the window.
        speakers: Indices of the participants to place as speakers (at most ``max_speakers``).
        max_speakers: Number of speakers.

    Returns:
        The cut window.

    Raises:
        ValueError: If the window extends outside the meeting or there are too many speakers.
    """

    if start < 0 or start + frames > meeting.activity.shape[1]:
        raise ValueError(f"window [{start}, {start + frames}) is outside {meeting.name}")
    if len(speakers) > max_speakers:
        raise ValueError(f"{len(speakers)} speakers exceed {max_speakers}")
    span = slice(start, start + frames)
    count = len(speakers)
    activity = np.zeros((max_speakers, frames), dtype=bool)
    activity[:count] = meeting.activity[speakers, span]
    asd = visible = blank = None
    if meeting.asd is not None:
        # Absent speakers are filled with the blank-face embedding.
        asd = np.repeat(meeting.asd[-1:, span], max_speakers, axis=0)
        asd[:count] = meeting.asd[[meeting.asd_rows[index] for index in speakers], span]
        visible = np.zeros((max_speakers, frames), dtype=bool)
        visible[:count] = meeting.visible[speakers, span]
        asd, visible = torch.from_numpy(asd), torch.from_numpy(visible)
        blank = torch.from_numpy(np.array(meeting.asd[-1, span]))
    profiles = profile_valid = None
    if meeting.profiles is not None:
        # Absent speakers are filled with 0, and their valid times are also cleared.
        profiles = np.zeros((max_speakers, frames, meeting.profiles.shape[-1]), dtype=np.float16)
        # The input at each time is the profile up to one frame earlier. It does not include the
        # utterance (guide) at that time, so inference can run as a loop that updates the profile
        # with the now-confirmed utterance and passes it to the next time.
        delayed = range(max(start - PROFILE_DELAY_FRAMES, 0), start + frames - PROFILE_DELAY_FRAMES)
        profiles[:count, frames - len(delayed) :] = meeting.profiles[
            speakers, delayed.start : delayed.stop
        ]
        first = np.full((max_speakers, 1), start + frames)
        first[:count, 0] = [
            meeting.first_active[index] + PROFILE_DELAY_FRAMES for index in speakers
        ]
        profile_valid = np.arange(start, start + frames)[None] >= first
        profiles, profile_valid = torch.from_numpy(profiles), torch.from_numpy(profile_valid)
    return Window(
        latents=torch.from_numpy(np.array(meeting.latents[span])),
        activity=torch.from_numpy(activity),
        present=torch.arange(max_speakers) < count,
        speaker_ids=[meeting.speaker_ids[index] for index in speakers]
        + [""] * (max_speakers - count),
        asd=asd,
        visible=visible,
        blank=blank,
        profiles=profiles,
        profile_valid=profile_valid,
    )


class TrainWindows(IterableDataset):
    """Endlessly yield windows with randomly chosen meeting, position, and speaker order.

    Meetings are chosen in proportion to their length, and positions uniformly within a meeting.
    Participants are randomly permuted, and the first ``max_speakers`` become the speakers. Delimit
    training by the number of steps, not epochs.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        shards: list[Path],
        latents_root: Path,
        asd_root: Path | None,
        frames: int,
        max_speakers: int,
        profiles_root: Path | None = None,
    ) -> None:
        """
        Args:
            shards: Shards of the training meetings.
            latents_root: ``latents_root`` of ``load_meetings``.
            asd_root: ``asd_root`` of ``load_meetings``.
            frames: Number of frames in the window.
            max_speakers: Number of speakers.
            profiles_root: ``profiles_root`` of ``load_meetings``.
        """

        self.shards, self.latents_root, self.asd_root = shards, latents_root, asd_root
        self.profiles_root = profiles_root
        self.frames, self.max_speakers = frames, max_speakers

    def __iter__(self) -> Iterator[Window]:
        # The RNG is seeded by the per-worker seed (decided by the DataLoader from the torch RNG),
        # or by the torch seed when no worker is used, so the same training seed gives the same
        # window sequence.
        # Note: Each worker builds a different sequence and the DataLoader takes batches in worker
        # order, so the window sequence depends on num_workers. The paper's results use
        # num_workers=4.
        worker = get_worker_info()
        rng = random.Random(torch.initial_seed() if worker is None else worker.seed)
        meetings = [
            meeting
            for meeting in load_meetings(
                self.shards, self.latents_root, self.asd_root, self.profiles_root
            )
            if meeting.activity.shape[1] >= self.frames
        ]
        weights = [meeting.activity.shape[1] - self.frames + 1 for meeting in meetings]
        while True:
            meeting = rng.choices(meetings, weights)[0]
            start = rng.randrange(meeting.activity.shape[1] - self.frames + 1)
            order = rng.sample(range(len(meeting.speaker_ids)), len(meeting.speaker_ids))
            yield cut_window(
                meeting, start, self.frames, order[: self.max_speakers], self.max_speakers
            )


def _window_starts(meeting: Meeting, frames: int, stride: int) -> range:
    """Start frames of windows shifted by ``stride`` frames over a meeting."""

    return range(0, meeting.activity.shape[1] - frames + 1, stride)


class ValidationWindows(Dataset):
    """Cut windows of each meeting shifted by ``stride`` frames, on every read.

    Speakers are the first ``max_speakers`` participants in index order. Windows are ordered by
    meeting, then position.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self, meetings: list[Meeting], frames: int, stride: int, max_speakers: int
    ) -> None:
        """
        Args:
            meetings: Evaluation meetings.
            frames: Number of frames in the window.
            stride: Number of frames to shift the window.
            max_speakers: Number of speakers.
        """

        self.meetings, self.frames, self.max_speakers = meetings, frames, max_speakers
        self.index = [
            (number, start)
            for number, meeting in enumerate(meetings)
            for start in _window_starts(meeting, frames, stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> Window:
        number, start = self.index[item]
        meeting = self.meetings[number]
        speakers = list(range(min(len(meeting.speaker_ids), self.max_speakers)))
        return cut_window(meeting, start, self.frames, speakers, self.max_speakers)


def _stack(tensors: list[Tensor | None]) -> Tensor | None:
    return None if tensors[0] is None else torch.stack(tensors)


@jaxtyped(typechecker=beartype)
def collate_windows(windows: list[Window]) -> WindowBatch:
    """Collate windows with the same number of frames into a minibatch."""

    return WindowBatch(
        latents=torch.stack([window.latents for window in windows]),
        activity=torch.stack([window.activity for window in windows]),
        present=torch.stack([window.present for window in windows]),
        speaker_ids=[window.speaker_ids for window in windows],
        asd=_stack([window.asd for window in windows]),
        visible=_stack([window.visible for window in windows]),
        blank=_stack([window.blank for window in windows]),
        profiles=_stack([window.profiles for window in windows]),
        profile_valid=_stack([window.profile_valid for window in windows]),
    )
