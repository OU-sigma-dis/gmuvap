# SPDX-License-Identifier: Apache-2.0

"""Run a trained MuVAP or gMuVAP on the dev and eval meetings and save per-event outputs.

Metrics and tests are computed by ``aggregate`` from the saved outputs. Meetings are streamed from
the start; since each layer reads only the most recent ``context_frames``, the model is computed in
chunks (with the same output as sequential inference streaming the whole meeting).

The gMuVAP profile is chosen with ``evaluate.guide``.

- ``oracle``: profile guided by the ground-truth speech segments (``extract_profiles``).
- ``loop``: profile guided by the model's own current-utterance prediction (``gmuvap.streaming``).
  When faces are dropped, the faces at the same times are also dropped inside the loop.

Outputs are placed in ``evaluate.output_dir/<guide>/`` (``asd/`` for MuVAP).

- ``dev.json``: dev outputs with no face dropping (``aggregate`` chooses the shift threshold from
  it).
- ``drop<ratio>_seed<seed>.json``: eval outputs where each speaker's face is dropped over a
  contiguous span covering ``ratio`` of each window. The span position is drawn from the random
  numbers of ``seed``, and faces before T0 (the time when every speaker's speech has accumulated
  ``evaluate.start_frames`` frames) are not dropped. Ratios 0 and 1 do not depend on the random
  position, so only seed 0 is used.
- ``drop<ratio>_seed<seed>.activity.npz``: per-meeting speech segments of eval finalized in the
  loop.

Existing files are skipped, so an interrupted run resumes where it left off.
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig, OmegaConf

from gmuvap.networks import MuVAP
from gmuvap.streaming import conversation_stream, self_guided_profiles
from pyscripts.augmentation.face_drop import drop_faces, evaluation_drop_masks
from pyscripts.bin.train import model_inputs, with_dropped_faces
from pyscripts.datasets.meetings import (
    Meeting,
    collate_windows,
    cut_window,
    load_meetings,
    with_profiles,
)
from pyscripts.losses.vap import LOOKAHEAD_FRAMES
from pyscripts.metrics.turn_taking import profile_start_frame, read_events, turn_events
from pyscripts.networks.conditions import build_model, load_gse, load_trained_weights, uses_gse

logger = logging.getLogger(__name__)

# Number of frames passed at once from the fusion part onward (preceded by as much context as the
# stacked layers reach back).
CHUNK_FRAMES = 2000
# Number of meetings with the same number of participants streamed together in the loop (each
# meeting's result equals streaming one at a time).
LOOP_BATCH = 8


@jaxtyped(typechecker=beartype)
def stream_meetings(
    model: MuVAP,
    meetings: list[Meeting],
    max_speakers: int,
    device: torch.device,
    dropped: list[torch.Tensor] | None,
) -> list[dict[str, object]]:
    """Compute the outputs of all events, with the same output as streaming the meeting from the
    start.

    Speakers are the first ``max_speakers`` participants in participant-index order (same as
    validation in training). Events whose previous or next speaker is not among the speakers are not
    used.

    Args:
        model: ``MuVAP`` with ``context_frames`` set (eval mode).
        meetings: Meetings to evaluate.
        max_speakers: Number of speakers.
        device: Device to compute on.
        dropped: Per-meeting ``[participants, frames]`` times at which faces are dropped. If
            ``None``, none are dropped.

    Returns:
        Outputs of ``read_events`` (in meeting order, and within a meeting in gap order).
    """

    fuse_reach = model.reach_frames() - model.reach_frames(model.vap)
    records = []
    with torch.no_grad():
        for number, meeting in enumerate(meetings):
            frames = meeting.activity.shape[1]
            speakers = list(range(min(len(meeting.speaker_ids), max_speakers)))
            batch = collate_windows([cut_window(meeting, 0, frames, speakers, max_speakers)])
            if dropped is not None:
                # (P, T) -> (1, S, T). Only the participants that are speakers.
                mask = torch.zeros(1, max_speakers, frames, dtype=torch.bool)
                mask[0, : len(speakers)] = dropped[number][: len(speakers)]
                batch = with_dropped_faces(batch, mask)
            latents, streams, mask, _, present = model_inputs(batch, device)
            # (T, 512) -> (T, vap_dim) -> (1, T, vap_dim)
            conversation = conversation_stream(model, latents[0], CHUNK_FRAMES)[None]
            parts = []
            for start in range(0, frames, CHUNK_FRAMES):
                first, stop = max(0, start - fuse_reach), min(frames, start + CHUNK_FRAMES)
                gvap, svap, _ = model.fuse(
                    conversation[:, first:stop], streams[:, :, first:stop], mask[:, :, first:stop]
                )
                # Remove the prepended context. GVAP is (1, T, 136), SVAP is (1, S, T, 4).
                parts.append((gvap[:, start - first :], svap[:, :, start - first :]))
            global_logits = torch.cat([part[0] for part in parts], dim=1)
            speaker_logits = torch.cat([part[1] for part in parts], dim=2)
            events = [
                event
                for event in turn_events(torch.from_numpy(np.array(meeting.activity)))
                if max(event.previous, event.following) < max_speakers
            ]
            records += read_events(
                meeting.name, events, global_logits[0], speaker_logits[0], present[0]
            )
    return records


@jaxtyped(typechecker=beartype)
def loop_meetings(
    model: MuVAP,
    gse: torch.nn.Module,
    meetings: list[Meeting],
    dropped: list[torch.Tensor] | None,
    window: int,
    chunk: int,
    device: torch.device,
) -> tuple[list[Meeting], dict[str, np.ndarray]]:
    """Attach the profiles computed in the loop to the meetings and return them together with the
    finalized speech segments.

    Stream meetings with the same number of participants together, ``LOOP_BATCH`` at a time, sorted
    by length so that meetings of similar length are batched together.

    Args:
        model: Trained gMuVAP (eval mode).
        gse: Frozen ``GuidedFastDiar`` (eval mode).
        meetings: Meetings.
        dropped: Per-meeting ``[participants, frames]`` times at which faces are dropped. If
            ``None``, none are dropped.
        window: ``window`` of ``self_guided_profiles``.
        chunk: ``chunk`` of ``self_guided_profiles``.
        device: Device to compute on.

    Returns:
        The meetings with profiles attached (in the order of ``meetings``) and, per meeting name,
        the ``[participants, frames]`` speech segments.
    """

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    numbers = {meeting.name: number for number, meeting in enumerate(meetings)}
    groups: dict[int, list[Meeting]] = {}
    for meeting in sorted(meetings, key=lambda meeting: meeting.activity.shape[1]):
        groups.setdefault(meeting.activity.shape[0], []).append(meeting)
    for group in groups.values():
        for first in range(0, len(group), LOOP_BATCH):
            batch = group[first : first + LOOP_BATCH]
            lengths = [meeting.activity.shape[1] for meeting in batch]
            participants, frames = batch[0].activity.shape[0], max(lengths)
            latents = torch.zeros(len(batch), frames, 512, device=device)
            asd = torch.zeros(len(batch), participants, frames, 512, device=device)
            visible = torch.zeros(len(batch), participants, frames, dtype=torch.bool, device=device)
            for index, meeting in enumerate(batch):
                length = lengths[index]
                latents[index, :length] = torch.from_numpy(np.array(meeting.latents)).float()
                # Participants without a frontal camera read the blank-face stream.
                faces = torch.from_numpy(np.array(meeting.asd[meeting.asd_rows])).float()
                seen = torch.from_numpy(np.array(meeting.visible))
                if dropped is not None:
                    blank = torch.from_numpy(np.array(meeting.asd[-1])).float()
                    faces, seen = drop_faces(
                        faces[None], seen[None], blank[None], dropped[numbers[meeting.name]][None]
                    )
                    faces, seen = faces[0], seen[0]
                asd[index, :, :length], visible[index, :, :length] = faces, seen
            profiles, activity = self_guided_profiles(
                model, gse, latents, lengths, asd, visible, window, chunk
            )
            for index, meeting in enumerate(batch):
                length = lengths[index]
                results[meeting.name] = (
                    profiles[index, :, :length].half().cpu().numpy(),
                    activity[index, :, :length].cpu().numpy(),
                )
                logger.info("Looped %s (%d frames)", meeting.name, length)
    looped = [with_profiles(meeting, results[meeting.name][0]) for meeting in meetings]
    return looped, {name: activity for name, (_, activity) in results.items()}


@jaxtyped(typechecker=beartype)
def evaluate(config: DictConfig) -> None:
    """Save the outputs of ``evaluate.checkpoint`` to ``evaluate.output_dir``.

    Args:
        config: Hydra-resolved config.

    Raises:
        ValueError: If ``evaluate.guide`` is neither ``oracle`` nor ``loop``.
    """

    settings = config.evaluate
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(settings.checkpoint, map_location="cpu", weights_only=False)
    train_settings = OmegaConf.create(checkpoint["config"])
    model, _ = build_model(train_settings, Path(config.vap_weights))
    load_trained_weights(model, checkpoint["model"])
    model = model.to(device).eval()
    logger.info("Loaded %s (step %d)", settings.checkpoint, checkpoint["step"])
    proposed = uses_gse(train_settings.condition)
    guide = settings.guide if proposed else "asd"
    if guide not in ("oracle", "loop", "asd"):
        raise ValueError(f"unknown guide {guide!r}")
    output_dir = Path(settings.output_dir) / guide
    output_dir.mkdir(parents=True, exist_ok=True)
    gse = load_gse(Path(config.gse_checkpoint)).to(device).eval() if guide == "loop" else None
    profiles_root = Path(config.profiles.root) if guide == "oracle" else None
    shards = Path(config.meetings.root) / "shards"
    max_speakers = train_settings.max_speakers
    prefix, segment = train_settings.prefix_frames, train_settings.segment_frames

    def meetings_of(split: str) -> list[Meeting]:
        # Note: In TS3003d the speakers' faces are visible only about 20% of the time, and ASD and
        # MuVAP's speech estimation barely work, so it is excluded from the paper's evaluation
        # (evaluate.exclude_meetings). It is the last eval meeting, so excluding it does not change
        # the random numbers for the face-drop positions of other meetings.
        return [
            meeting
            for meeting in load_meetings(
                sorted((shards / split).glob("*.tar")),
                Path(config.mimi_latents.root),
                Path(config.asd.root),
                profiles_root,
            )
            if meeting.name not in settings.exclude_meetings
        ]

    def run(meetings: list[Meeting], name: str, dropped: list[torch.Tensor] | None) -> None:
        path = output_dir / f"{name}.json"
        if path.exists():
            logger.info("Skipping %s (exists)", path)
            return
        if guide == "loop":
            meetings, activity = loop_meetings(
                model, gse, meetings, dropped, prefix + segment, segment, device
            )
            np.savez_compressed(output_dir / f"{name}.activity.npz", **activity)
        records = stream_meetings(model, meetings, max_speakers, device, dropped)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(
            json.dumps({"checkpoint": str(settings.checkpoint), "records": records}),
            encoding="utf-8",
        )
        temporary.replace(path)
        logger.info("Saved %d events to %s", len(records), path)

    run(meetings_of("dev"), "dev", None)
    meetings = meetings_of("eval")
    starts = [
        profile_start_frame(
            torch.from_numpy(np.array(meeting.activity)), max_speakers, settings.start_frames
        )
        for meeting in meetings
    ]
    for drop in settings.face_drops:
        seeds = [0] if drop in (0.0, 1.0) else settings.drop_seeds
        for seed in seeds:
            dropped = None
            if drop > 0:
                # Note: The positions are the spans dropped in per-window evaluation (windows of
                # prefix + segment + LOOKAHEAD shifted by segment, with random numbers drawn per
                # batch_size windows) mapped onto meeting times. To get the same positions as the
                # paper's results, do not change this way of drawing or evaluate.batch_size.
                dropped = evaluation_drop_masks(
                    [meeting.activity.shape[1] for meeting in meetings],
                    [meeting.activity.shape[0] for meeting in meetings],
                    prefix + segment + LOOKAHEAD_FRAMES,
                    prefix,
                    segment,
                    max_speakers,
                    settings.batch_size,
                    drop,
                    starts,
                    seed,
                )
            run(meetings, f"drop{drop}_seed{seed}", dropped)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Evaluate with the settings in ``config.evaluate``.

    Args:
        config: Hydra-resolved config.
    """

    evaluate(config)


if __name__ == "__main__":
    main()
