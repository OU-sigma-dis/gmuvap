# SPDX-License-Identifier: Apache-2.0

"""Evaluation of who speaks after a silent interval (gap), as in the official MuVAP, and a
meeting-level permutation test.

Events are extracted with the same rule as SILENT in the official
``preprocess/vap/01_create_event.py``. If one speaker keeps speaking for the 1 second before the gap
and one speaker keeps speaking for the 1 second after it, the event is hold if the two speakers are
the same and shift otherwise. The decision point is 0.1 s after the gap (for gaps of 3 s or less),
and the model predicts by seeing frames up to the decision point.

The paper uses the following 5 metrics.

- ``f1``: Macro F1 of hold/shift, with the GVAP shift probability thresholded at a value chosen on
  dev.
- ``cur``: Accuracy of identifying the speaker just before the decision point (the speaker whose
  first-bin SVAP probability, averaged over the preceding 2 s, is largest).
- ``shift``: Accuracy of predicting the next speaker (the speaker with the largest sum of SVAP
  probabilities of the last 2 bins), excluding the previous speaker, on events whose ground truth is
  shift.
- ``hold``: Accuracy of predicting the previous speaker on events whose ground truth is hold.
- ``sh``: Mean of ``shift`` and ``hold``.

Metrics that select a speaker are measured by the probability of being correct when uniformly
choosing among tied speakers.
"""

# Ruff interprets jaxtyping shape strings as forward-reference expressions.
# ruff: noqa: F722, F821

import itertools
import math
from typing import NamedTuple

import numpy as np
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor

from gmuvap.functional.projection import shift_probability

# Official durations in seconds, expressed in Mimi 12.5 Hz (80 ms) frames. 1 s window that
# determines the previous and next speakers (1.0 s is 12.5 frames, so use 12 frames).
PURITY_FRAMES = 12
# Minimum gap (the decision point is 0.1 s after the gap, so at least 0.1 s = 2 frames) and maximum
# gap (3.0 s).
MIN_GAP_FRAMES = 2
MAX_GAP_FRAMES = 37
# The official picks the previous speaker from the first SVAP bin's probability averaged over the
# 2 s up to the decision point.
PREVIOUS_FRAMES = 25
# As in MuVAP, the sum of the SVAP probabilities of the last 2 bins is the next-speaker score.
NEXT_SPEAKER_BINS = slice(2, 4)
# If the speakers' inputs are identical (e.g., no one's face is visible), scores tie within rounding
# error. argmax would give environment-dependent results, so differences within this tolerance are
# treated as ties and chosen uniformly.
TIE_TOLERANCE = 1e-5
METRICS = ("f1", "cur", "sh", "shift", "hold")
# Columns of the per-meeting sufficient statistics (``event_statistics``).
HOLD_HIT, HOLD_PREDICTED, HOLDS, SHIFT_HIT, SHIFT_PREDICTED, SHIFTS = range(6)
CURRENT, EVENTS, SHIFT_NEXT, HOLD_PREVIOUS = range(6, 10)
STATISTICS = 10


class TurnEvent(NamedTuple):
    """One hold or shift event. Speakers are indices of the meeting's participants."""

    #: Decision point. The last frame the model sees.
    frame: int
    previous: int
    following: int

    @property
    def shift(self) -> bool:
        """Shift if the speakers before and after differ."""

        return self.previous != self.following


@jaxtyped(typechecker=beartype)
def _sole_speaker(activity: Bool[Tensor, "speakers frames"], start: int, end: int) -> int | None:
    """Index of the participant who alone speaks in every frame of ``[start, end)``, else None."""

    counts = activity[:, start:end].sum(dim=1)
    speaking = counts.nonzero()[:, 0]
    if len(speaking) == 1 and counts[speaking[0]] == end - start:
        return int(speaking[0])
    return None


@jaxtyped(typechecker=beartype)
def profile_start_frame(
    activity: Bool[Tensor, "speakers frames"], max_speakers: int, frames: int
) -> int:
    """Time right after all participants who fit as speakers have each finished speaking for
    ``frames`` frames (T0 in the paper).

    Participants who fit as speakers are the first ``max_speakers`` in index order (same as
    evaluation).

    Args:
        activity: ``[speakers, frames]`` ground-truth speech activity of all participants.
        max_speakers: Number of speakers.
        frames: Number of speech frames required for each speaker.

    Returns:
        Start frame. The number of frames of the meeting if some speaker does not reach ``frames``.
    """

    # (S, T) -> (S, T). Number of speech frames of each speaker up to each time.
    spoken = activity[:max_speakers].long().cumsum(dim=1)
    if (spoken[:, -1] < frames).any():
        return activity.shape[1]
    # The frame after the latest of the times at which each speaker first reached frames.
    return int((spoken >= frames).long().argmax(dim=1).max()) + 1


@jaxtyped(typechecker=beartype)
def turn_events(activity: Bool[Tensor, "speakers frames"]) -> list[TurnEvent]:
    """Extract hold and shift events in gap order from the speech activity of all participants in a
    meeting.

    The official merges pauses of 0.1 s or less of the same speaker into one utterance. At 12.5 Hz
    this corresponds to a 1-frame (80 ms) hole, so fill it first. Participants who do not fit as
    speakers are also counted.

    Args:
        activity: ``[speakers, frames]`` speech activity of all participants.

    Returns:
        Events in gap order.
    """

    filled = activity.clone()
    # (S, T-2) Fill frames where the speaker is silent only at that frame while speaking in the
    # frames before and after.
    filled[:, 1:-1] |= ~activity[:, 1:-1] & activity[:, :-2] & activity[:, 2:]
    speaking = filled.any(dim=0).tolist()
    frames = len(speaking)
    events = []
    start = 0
    while start < frames:
        if speaking[start]:
            start += 1
            continue
        end = start
        while end < frames and not speaking[end]:
            end += 1
        length = end - start
        if (
            MIN_GAP_FRAMES <= length <= MAX_GAP_FRAMES
            and start >= PURITY_FRAMES
            and end + PURITY_FRAMES <= frames
        ):
            previous = _sole_speaker(filled, start - PURITY_FRAMES, start)
            following = _sole_speaker(filled, end, end + PURITY_FRAMES)
            if previous is not None and following is not None:
                events.append(TurnEvent(start, previous, following))
        start = end
    return events


@jaxtyped(typechecker=beartype)
def read_events(
    meeting: str,
    events: list[TurnEvent],
    global_logits: Float[Tensor, "frames 136"],
    speaker_logits: Float[Tensor, "speakers frames 4"],
    present: Bool[Tensor, " speakers"],
) -> list[dict[str, object]]:
    """Read out the shift probability and each speaker's score at the decision points of the
    meeting's events.

    Args:
        meeting: Meeting name.
        events: Events whose speakers can be expressed by slot indices.
        global_logits: ``[frames, 136]`` GVAP logits.
        speaker_logits: ``[speakers, frames, 4]`` SVAP logits.
        present: ``[speakers]`` slots that are present. Absent speakers are not answer candidates.

    Returns:
        Per-event readouts (values that can be saved to JSON). Scores of absent slots are ``-inf``.
    """

    shift = shift_probability(global_logits)
    probabilities = speaker_logits.float().sigmoid()
    following = probabilities[..., NEXT_SPEAKER_BINS].sum(dim=-1)
    first_bin = probabilities[..., 0]
    records = []
    for event in events:
        recent = first_bin[:, max(event.frame - PREVIOUS_FRAMES + 1, 0) : event.frame + 1]
        records.append(
            {
                "meeting": meeting,
                "frame": event.frame,
                "shift": event.shift,
                "previous": event.previous,
                "following": event.following,
                "shift_probability": shift[event.frame].item(),
                "previous_scores": recent.mean(dim=1).masked_fill(~present, -math.inf).tolist(),
                "next_scores": following[:, event.frame].masked_fill(~present, -math.inf).tolist(),
            }
        )
    return records


def _credit(scores: list[float], answer: int, exclude: int | None = None) -> float:
    """Probability of choosing ``answer`` uniformly among tied maxima (excluding ``exclude``)."""

    values = np.array(scores, dtype=float)
    if exclude is not None and np.isfinite(values).sum() > 1:
        values[exclude] = -np.inf
    tied = np.flatnonzero(values >= values.max() - TIE_TOLERANCE)
    return float(answer in tied) / len(tied)


def _macro_f1(labels: list[bool], predictions: list[bool]) -> float:
    """Mean of the hold and shift F1 (only classes appearing in the labels or predictions)."""

    scores = []
    for value in (False, True):
        true_positive = sum(1 for y, p in zip(labels, predictions, strict=True) if y == p == value)
        predicted = sum(1 for p in predictions if p == value)
        actual = sum(1 for y in labels if y == value)
        if predicted + actual:
            scores.append(2 * true_positive / (predicted + actual))
    return sum(scores) / len(scores)


@jaxtyped(typechecker=beartype)
def tune_threshold(records: list[dict[str, object]]) -> float:
    """Choose the shift probability threshold that maximizes macro F1 from midpoints of adjacent
    scores.

    Args:
        records: Readouts of the events (dev) used to choose the threshold. Must contain both hold
            and shift.
    """

    labels = [bool(record["shift"]) for record in records]
    scores = [float(record["shift_probability"]) for record in records]
    values = sorted(set(scores))
    candidates = [(low + high) / 2 for low, high in zip(values, values[1:], strict=False)]
    return max(candidates, key=lambda t: _macro_f1(labels, [score > t for score in scores]))


@jaxtyped(typechecker=beartype)
def event_statistics(
    records: list[dict[str, object]], threshold: float, meetings: list[str]
) -> np.ndarray:
    """Accumulate, per meeting, the sufficient statistics for the 5 metrics (columns such as
    ``HOLD_HIT``).

    Summing the rows of meetings and passing the result to ``metrics`` gives metrics over the events
    of those meetings.

    Args:
        records: Readouts from ``read_events``.
        threshold: Probability threshold above which an event is judged as shift.
        meetings: Meeting names in row order.

    Returns:
        ``[meetings, STATISTICS]`` sums.
    """

    rows = np.zeros((len(meetings), STATISTICS))
    for record in records:
        row = rows[meetings.index(record["meeting"])]
        predicted = record["shift_probability"] > threshold
        current = _credit(record["previous_scores"], record["previous"])
        if record["shift"]:
            row[SHIFT_HIT] += predicted
            row[SHIFTS] += 1
            row[SHIFT_NEXT] += _credit(
                record["next_scores"], record["following"], record["previous"]
            )
        else:
            row[HOLD_HIT] += not predicted
            row[HOLDS] += 1
            row[HOLD_PREVIOUS] += current
        row[HOLD_PREDICTED] += not predicted
        row[SHIFT_PREDICTED] += predicted
        row[CURRENT] += current
        row[EVENTS] += 1
    return rows


def metrics(statistics: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 5 metrics from a sum of ``event_statistics`` (``[..., STATISTICS]``)."""

    s = statistics
    with np.errstate(invalid="ignore", divide="ignore"):
        hold_f1 = 2 * s[..., HOLD_HIT] / (s[..., HOLD_PREDICTED] + s[..., HOLDS])
        shift_f1 = 2 * s[..., SHIFT_HIT] / (s[..., SHIFT_PREDICTED] + s[..., SHIFTS])
        shift = s[..., SHIFT_NEXT] / s[..., SHIFTS]
        hold = s[..., HOLD_PREVIOUS] / s[..., HOLDS]
        return {
            "f1": (hold_f1 + shift_f1) / 2,
            "cur": s[..., CURRENT] / s[..., EVENTS],
            "sh": (shift + hold) / 2,
            "shift": shift,
            "hold": hold,
        }


def vad_f1(statistics: np.ndarray) -> np.ndarray:
    """Compute the speech-activity F1 from sums of TP, FP, and FN in ``[..., 3]``."""

    tp, fp, fn = statistics[..., 0], statistics[..., 1], statistics[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * tp / (2 * tp + fp + fn)


def permutation_test(
    baseline: np.ndarray, compared: np.ndarray, measure: object = metrics
) -> dict[str, tuple[float, float]]:
    """Meeting-level paired permutation test (all 2^meetings swaps, two-sided).

    For every combination of whether to swap the outputs of the two models in each meeting, compute
    the difference of the metric over all meetings pooled, and take the fraction with absolute value
    at least the observed difference as the p-value. No randomness is used, so the result is
    deterministic.

    Args:
        baseline: ``[meetings, columns]`` per-meeting sufficient statistics.
        compared: Sufficient statistics of the compared model for the same meetings and events as
            ``baseline``.
        measure: Function that computes a metric dict from sums of sufficient statistics (wrapping
            ``metrics`` or ``vad_f1``).

    Returns:
        Per-metric (difference ``compared - baseline``, p-value).
    """

    observed = {
        name: float(compared_value - baseline_value)
        for (name, baseline_value), compared_value in zip(
            measure(baseline.sum(0)).items(), measure(compared.sum(0)).values(), strict=True
        )
    }
    # (2^M, M). For meetings marked 1, the outputs of the two models are swapped.
    swaps = np.array(list(itertools.product([0, 1], repeat=len(baseline))), dtype=float)
    swapped_baseline = measure((1 - swaps) @ baseline + swaps @ compared)
    swapped_compared = measure((1 - swaps) @ compared + swaps @ baseline)
    return {
        name: (
            value,
            float(
                np.mean(
                    np.abs(swapped_compared[name] - swapped_baseline[name]) >= abs(value) - 1e-12
                )
            ),
        )
        for name, value in observed.items()
    }
