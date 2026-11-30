# SPDX-License-Identifier: Apache-2.0

"""Multi-party VAP from the microphone mixture and per-speaker streams (official MuVAP structure).

The whole-conversation stream is the output of the same VAP backbone as ``vap-role-mimi-12hz`` (a
causal Transformer taking Mimi 12.5 Hz continuous latents as input); the per-speaker streams are
given by the caller (ASD embeddings, GSE profiles, or their concatenation). The two are fused by the
official ``MultiModalVAP``, and three outputs are produced.

- GlobalVAP (GVAP): the 136 classes of Role-Relative Projection.
- SpeakerVAP (SVAP): whether each speaker speaks in each of the 4 future intervals.
- Current speech of each speaker (not in the official model. Used at inference to estimate the
  speech intervals for updating profiles. Absent if ``activity_head`` is ``False``). The input of
  the current-speech path is detached, and its loss is not propagated to the fusion part (the GVAP
  and SVAP representations).

If ``speaker_layers`` is given, per-speaker temporal attention and within-frame speaker-axis
attention are placed alternately before the current-speech head (not in the official model). In the
official fusion part, each speaker's state is a gated sum of that frame's speaker stream and the
whole-conversation state, so it has neither a path that matches audio and speaker information along
time for each speaker nor a path that compares speakers with each other. If ``svap_layers`` is
given, another path of the same form is also placed before the SVAP head (so that the speech history
of speakers whose faces are not visible can be built from audio and profiles).

If ``context_frames`` is given, all temporal attention, including the VAP backbone, reads only the
most recent ``context_frames`` frames (sliding window). Training and sequential inference, with a KV
cache of that length in each layer, then compute the same thing.
"""

# Ruff interprets jaxtyping's whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

from logging import getLogger

import torch
from beartype import beartype
from einops import rearrange, repeat
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn

from gmuvap.functional.projection import PROJECTION_BIN_FRAMES, ROLE_CLASSES
from gmuvap.input_contract import MIMI_FEATURE_DIM
from gmuvap.third_party.muvap.attention import (
    FRAME_CHUNK,
    FrameTransformer,
    MultiHeadAttention,
    TransformerModel,
)
from gmuvap.third_party.muvap.models import AudioVAP, MultiModalVAP

logger = getLogger(__name__)


class MuVAP(nn.Module):
    """Multi-party VAP consisting of the VAP backbone and the official fusion part."""

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        vap_config: dict,
        fusion_config: dict,
        speaker_dim: int,
        stream_dims: list[int] | None = None,
        speaker_layers: int = 0,
        context_frames: int | None = None,
        activity_head: bool = True,
        svap_layers: int = 0,
    ) -> None:
        """
        Args:
            vap_config: ``vap`` in ``config.yaml`` of the official VAP release (``temporal`` is
                used).
            fusion_config: ``frame`` and ``temporal`` settings of the official MuVAP.
            speaker_dim: Dimension of the per-speaker stream.
            stream_dims: Dimension of each part of the concatenated per-speaker stream (e.g. ASD
                embedding and profile). If given, each part goes through a LayerNorm and a linear
                projection and is summed before being passed to the fusion part. If ``None``, the
                concatenation is passed as is, as in the official model.
            speaker_layers: Number of blocks placed before the current-speech head (none if 0). Each
                speaker's state and the whole-conversation stream are concatenated and projected,
                and each block applies in turn per-speaker causal temporal attention (one layer with
                the same settings as ``temporal`` in the fusion part, weights shared across
                speakers) and within-frame speaker-axis attention (one layer with the same settings
                as ``frame``, no positional information), adding the result to the state.
            context_frames: Number of most recent frames (including the current one) read by
                temporal attention. If ``None``, all of the past of the sequence is read, as in the
                official model.
            activity_head: If ``False``, has no current-speech head (same as the official MuVAP) and
                returns ``None`` instead of the current-speech logits.
            svap_layers: Number of blocks of another path, of the same form as the current-speech
                path, placed before the SVAP head (none if 0, same as the official model). The input
                of the path is not detached.

        Raises:
            ValueError: If the sum of ``stream_dims`` does not match ``speaker_dim``, if
                ``speaker_layers`` is given without a current-speech head, or if ``context_frames``
                is given and the causal attention is not ALiBi.
        """

        super().__init__()
        if speaker_layers > 0 and not activity_head:
            raise ValueError("speaker_layers needs the activity head")
        self.vap = AudioVAP(vap_config, MIMI_FEATURE_DIM, ROLE_CLASSES)
        vap_dim = vap_config["temporal"]["d_model"]
        model_dim = fusion_config["temporal"]["d_model"]
        self.stream_dims = stream_dims
        self.streams = None
        if stream_dims is not None:
            if sum(stream_dims) != speaker_dim:
                raise ValueError(f"stream_dims {stream_dims} do not sum to {speaker_dim}")
            # Normalizing per part keeps a high-dimensional part from setting the scale of the
            # others.
            self.streams = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, model_dim)) for dim in stream_dims
            )
            speaker_dim = model_dim
        fusion = {**fusion_config, "vap_dim": vap_dim, "asd_dim": speaker_dim}
        self.fusion = MultiModalVAP(fusion, ROLE_CLASSES, len(PROJECTION_BIN_FRAMES))
        self.activity = nn.Linear(model_dim, 1) if activity_head else None
        # Current-speech path (attribute names match the trained checkpoint) and SVAP path.
        self.speaker_input, self.speaker_temporal, self.speaker_across = _speaker_branch_modules(
            model_dim, vap_dim, fusion_config, speaker_layers
        )
        self.svap_input, self.svap_temporal, self.svap_across = _speaker_branch_modules(
            model_dim, vap_dim, fusion_config, svap_layers
        )
        self.context_frames = context_frames
        if context_frames is not None:
            for attention in self.temporal_attentions():
                if attention.pos_encoding != "alibi":
                    raise ValueError("context_frames needs ALiBi temporal attention")
                attention.window = context_frames
        logger.info(
            "Initialized MuVAP: speaker_dim=%d parameters=%d",
            speaker_dim,
            sum(parameter.numel() for parameter in self.parameters()),
        )

    @jaxtyped(typechecker=beartype)
    def temporal_attentions(self) -> list[MultiHeadAttention]:
        """Return the temporal causal attention of the VAP backbone, fusion part and pre-head
        layers."""

        return [m for m in self.modules() if isinstance(m, MultiHeadAttention) and m.causal]

    @jaxtyped(typechecker=beartype)
    def reach_frames(self, part: nn.Module | None = None) -> int:
        """Number of frames back to the oldest input the output depends on (if ``context_frames`` is
        set).

        Temporal attention is arranged in series in the order VAP backbone, fusion part, layers
        before the heads, so each layer reaches ``context_frames - 1`` frames into the past. Outputs
        at frames this far after the start of the sequence do not depend on earlier inputs.

        Args:
            part: The part to count (e.g. ``self.vap``). If ``None``, the whole model.

        Raises:
            ValueError: If ``context_frames`` is not given.
        """

        if self.context_frames is None:
            raise ValueError("reach_frames needs context_frames")
        modules = (self if part is None else part).modules()
        count = sum(isinstance(m, MultiHeadAttention) and m.causal for m in modules)
        return count * (self.context_frames - 1)

    @jaxtyped(typechecker=beartype)
    def speaker_streams(
        self, speakers: Float[Tensor, "batch speakers frames speaker_dim"]
    ) -> Float[Tensor, "batch speakers frames stream_dim"]:
        """Turn the input into per-speaker streams to pass to the fusion part.

        If ``stream_dims`` is given, each part is normalized, projected and summed; otherwise
        returned as is. This transform is also applied when calling the fusion part directly (e.g.
        in an inference loop).
        """

        if self.streams is None:
            return speakers
        parts = speakers.split(self.stream_dims, dim=-1)
        return sum(project(part) for project, part in zip(self.streams, parts, strict=True))

    @jaxtyped(typechecker=beartype)
    def speaker_branch_inputs(
        self,
        states: Float[Tensor, "batch speakers frames dim"],
        conversation: Float[Tensor, "batch frames vap_dim"],
    ) -> Float[Tensor, "batch speakers frames dim"]:
        """Return the input of the per-speaker temporal layers.

        The projection of each speaker's state concatenated with the whole-conversation stream. Used
        only if ``speaker_layers`` is given. The inference loop also goes through this transform.
        """

        # (B, T, V) -> (B, S, T, V). Concatenate the whole-conversation stream at the same time to
        # each speaker's state.
        shared = repeat(conversation, "b t v -> b s t v", s=states.shape[1])
        return self.speaker_input(torch.cat([states, shared], dim=-1))

    @jaxtyped(typechecker=beartype)
    def attend_across_speakers(
        self, index: int, hidden: Float[Tensor, "frames speakers dim"]
    ) -> Float[Tensor, "frames speakers dim"]:
        """Apply the speaker-axis attention of block ``index`` independently for each frame.

        Each speaker reads all speakers in the same frame (the order of speakers carries no
        meaning). Also used by the inference loop.

        Note: Also reads absent speakers added to equalize the number of speakers (the 4th person in
            a 3-person AMI meeting).
        """

        return self.speaker_across[index](hidden, src=hidden)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        latents: Float[Tensor, "batch frames 512"],
        speakers: Float[Tensor, "batch speakers frames speaker_dim"],
        speaker_mask: Bool[Tensor, "batch speakers frames"],
    ) -> tuple[
        Float[Tensor, "batch frames 136"],
        Float[Tensor, "batch speakers frames 4"],
        Float[Tensor, "batch speakers frames"] | None,
    ]:
        """Return the GVAP, SVAP and current-speech logits.

        Args:
            latents: ``[batch, frames, 512]`` Mimi continuous latents of the microphone mixture.
            speakers: ``[batch, speakers, frames, speaker_dim]`` per-speaker streams
                (concatenated in that order if ``stream_dims`` is given).
            speaker_mask: ``[batch, speakers, frames]`` speakers read by the within-frame attention
                at each time (the official ``visual_mask``). At times where all are ``False``, all
                speakers are read.

        Returns:
            GVAP of ``[batch, frames, 136]``, SVAP of ``[batch, speakers, frames, 4]``, and
            current-speech logits of ``[batch, speakers, frames]`` (``None`` if there is no head).
        """

        _, conversation = self.vap(latents, return_embeddings=True)
        return self.fuse(conversation, speakers, speaker_mask)

    @jaxtyped(typechecker=beartype)
    def fuse(
        self,
        conversation: Float[Tensor, "batch frames vap_dim"],
        speakers: Float[Tensor, "batch speakers frames speaker_dim"],
        speaker_mask: Bool[Tensor, "batch speakers frames"],
    ) -> tuple[
        Float[Tensor, "batch frames 136"],
        Float[Tensor, "batch speakers frames 4"],
        Float[Tensor, "batch speakers frames"] | None,
    ]:
        """Compute the same output as ``forward`` from the VAP backbone output ``conversation``.

        Arguments and return values are the same as ``forward`` (takes the VAP backbone output
        instead of ``latents``).
        """

        speakers = self.speaker_streams(speakers)
        # (B, T, D) -> (B, 1, T, D). The official fusion part treats the conversation stream as a
        # speaker.
        global_logits, speaker_logits, _, speaker_states = self.fusion(
            rearrange(conversation, "b t d -> b 1 t d"),
            speakers,
            speaker_mask,
            return_embeddings=True,
        )
        if self.svap_input is not None:
            hidden = _run_speaker_branch(
                self.svap_input, self.svap_temporal, self.svap_across, speaker_states, conversation
            )
            speaker_logits = self.fusion.svap_head(speaker_states + hidden)
        activity = None
        if self.activity is not None:
            # Do not propagate the current-speech loss to the fusion part. Detaching leaves values
            # unchanged, so inference is unaffected.
            states = speaker_states.detach()
            if self.speaker_input is not None:
                states = states + _run_speaker_branch(
                    self.speaker_input,
                    self.speaker_temporal,
                    self.speaker_across,
                    states,
                    conversation,
                )
            activity = self.activity(states)[..., 0]
        return global_logits[:, 0], speaker_logits, activity


def _speaker_branch_modules(
    model_dim: int, vap_dim: int, fusion_config: dict, layers: int
) -> tuple[nn.Module | None, nn.ModuleList, nn.ModuleList]:
    """Create the per-speaker path input projection and ``layers`` temporal / speaker-axis
    attentions."""

    project = None
    if layers > 0:
        project = nn.Sequential(
            nn.LayerNorm(model_dim + vap_dim), nn.Linear(model_dim + vap_dim, model_dim)
        )
    temporals = nn.ModuleList(
        TransformerModel({**fusion_config["temporal"], "n_layers": 1}) for _ in range(layers)
    )
    acrosses = nn.ModuleList(
        FrameTransformer({**fusion_config["frame"], "n_layers": 1}) for _ in range(layers)
    )
    return project, temporals, acrosses


def _run_speaker_branch(
    project: nn.Module,
    temporals: nn.ModuleList,
    acrosses: nn.ModuleList,
    states: Tensor,
    conversation: Tensor,
) -> Tensor:
    """Concatenate and project each speaker's state and the conversation stream, then attend."""

    count, frames = states.shape[1], states.shape[2]
    # (B, T, V) -> (B, S, T, V). Concatenate the whole-conversation stream at the same time to each
    # speaker's state.
    shared = repeat(conversation, "b t v -> b s t v", s=count)
    hidden = project(torch.cat([states, shared], dim=-1))
    for temporal, across in zip(temporals, acrosses, strict=True):
        # (B, S, T, D) -> (B * S, T, D). Pass along time as an independent sequence for each
        # speaker.
        hidden = temporal(rearrange(hidden, "b s t d -> (b s) t d"))
        # (B * S, T, D) -> (B * T, S, D). For each frame, each speaker reads all speakers.
        folded = rearrange(hidden, "(b s) t d -> (b t) s d", s=count)
        # As in the official fusion part, split to avoid exceeding the CUDA grid on long sequences.
        folded = torch.cat([across(chunk, src=chunk) for chunk in folded.split(FRAME_CHUNK)])
        hidden = rearrange(folded, "(b t) s d -> b s t d", t=frames)
    return hidden
