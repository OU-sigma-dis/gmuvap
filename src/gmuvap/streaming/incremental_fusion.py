# SPDX-License-Identifier: Apache-2.0

"""Advance the official fusion part (``MultiModalVAP``) one frame at a time and compute only the
output of the last frame.

The fusion part performs cross-speaker attention per frame and passes its output through a causal
Transformer along time (1 layer, ALiBi). Intra-frame attention depends only on that frame's input,
so by storing the temporal attention keys and values per frame, the output of the last frame is
obtained with the same computation without recomputing the whole window each time. As when the
whole window is recomputed each time, the window is the last ``window`` frames up to and including
the last frame.
"""

# Ruff interprets jaxtyping whitespace-separated shape strings as forward-reference expressions.
# ruff: noqa: F722

import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor
from torch.nn import functional as F

from gmuvap.networks import MuVAP
from gmuvap.third_party.muvap.attention import TransformerModel
from gmuvap.third_party.muvap.models import MultiModalVAP


class IncrementalLayer:
    """Advance one causal ALiBi Transformer layer one frame at a time, storing keys and values.

    The output equals the last-frame output obtained by passing the whole window of the last
    ``window`` frames through the layer each time.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self, stack: TransformerModel, batch: int, frames: int, window: int, device: torch.device
    ) -> None:
        """
        Args:
            stack: Trained temporal Transformer (eval mode).
            batch: Number of sequences advanced together.
            frames: Maximum number of frames per sequence.
            window: Number of frames attention looks at. If the attention has ``window``, that is
                used instead.

        Raises:
            ValueError: If ``stack`` is not a single ALiBi layer.
        """

        if len(stack.layers) != 1 or stack.pos_encoding != "alibi":
            raise ValueError("incremental decoding needs a single ALiBi temporal layer")
        self.layer = stack.layers[0]
        attention = self.layer.mha
        # If the attention itself has the number of frames to read (sliding window), use that.
        self.window = attention.window or window
        shape = (batch, attention.num_heads, frames, attention.head_dim)
        self.keys = torch.zeros(shape, device=device)
        self.values = torch.zeros(shape, device=device)

    @jaxtyped(typechecker=beartype)
    def step(self, t: int, inputs: Float[Tensor, "batch dim"]) -> Float[Tensor, "batch dim"]:
        """Add the input at time ``t`` and return the output at ``t``. Give ``t`` in order from 0
        in steps of 1."""

        attention, heads = self.layer.mha, self.layer.mha.num_heads
        # (B, D) -> (B, 1, D)
        frame = inputs[:, None]
        normed = self.layer.ln_self_attn(frame)
        # (B, 1, D) -> (B, H, 1, Dh)
        split = "b t (h d) -> b h t d"
        self.keys[:, :, t] = rearrange(attention.k_proj(normed), split, h=heads)[:, :, 0]
        self.values[:, :, t] = rearrange(attention.v_proj(normed), split, h=heads)[:, :, 0]
        first = max(0, t + 1 - self.window)
        # ALiBi: multiply the distance (0 or less) of each window frame from this frame by the
        # per-head slope.
        # (T,) x (H,) -> (1, H, 1, T)
        distance = torch.arange(first - t, 1, device=frame.device, dtype=frame.dtype)
        bias = (attention.slopes.to(frame.dtype)[:, None] * distance)[None, :, None]
        attended = F.scaled_dot_product_attention(
            rearrange(attention.q_proj(normed), split, h=heads),
            self.keys[:, :, first : t + 1],
            self.values[:, :, first : t + 1],
            attn_mask=bias,
        )
        # (B, H, 1, Dh) -> (B, 1, D)
        hidden = frame + attention.proj(rearrange(attended, "b h t d -> b t (h d)"))
        return (hidden + self.layer.ffnetwork(self.layer.ln_ffnetwork(hidden)))[:, 0]


class IncrementalFusion:
    """Compute the per-speaker states of ``MultiModalVAP`` one frame at a time, storing keys and
    values."""

    @jaxtyped(typechecker=beartype)
    def __init__(
        self, fusion: MultiModalVAP, batch: int, frames: int, window: int, device: torch.device
    ) -> None:
        """
        Args:
            fusion: Trained fusion part (eval mode).
            batch: Number of sequences advanced together.
            frames: Maximum number of frames per sequence.
            window: Number of frames the temporal attention looks at.

        Raises:
            ValueError: If the temporal Transformer is not a single ALiBi layer.
        """

        self.fusion = fusion
        self.temporal = IncrementalLayer(fusion.STE.ft.vap_temporal, batch, frames, window, device)

    @jaxtyped(typechecker=beartype)
    def step(
        self,
        t: int,
        conversation: Float[Tensor, "batch vap_dim"],
        speakers: Float[Tensor, "batch speakers speaker_dim"],
        speaker_mask: Bool[Tensor, "batch speakers"],
    ) -> Float[Tensor, "batch speakers dim"]:
        """Add the input at time ``t`` and return the per-speaker states at ``t`` (output of the
        fusion part).

        Args:
            t: Time. Call in order from 0 in steps of 1.
            conversation: VAP backbone output at ``t``.
            speakers: Per-speaker streams at ``t`` (passed through ``MuVAP.speaker_streams``).
            speaker_mask: Speakers read by the intra-frame attention at ``t``.
        """

        fusion, encoder = self.fusion, self.fusion.STE
        types = encoder.type_embed.weight
        # (B, D) -> (B, 1, D). Within a frame, a single conversation-level vector reads the
        # speakers.
        query = fusion.vap_enc(conversation)[:, None] + types[0]
        source = fusion.asd_enc(speakers) + types[1]
        # (B, S) -> (B, 1, 1, S). At times when no one can be read, read everyone (same as the
        # official implementation).
        mask = speaker_mask[:, None, None]
        mask = mask | ~mask.any(dim=-1, keepdim=True)
        frame = encoder.ft.vap_frame(x=query, src=source, mask=mask)
        # (B, 1, D) -> (B, D) -> (B, 1, D). One temporal layer.
        conversation_state = self.temporal.step(t, frame[:, 0])[:, None]
        # The per-speaker state is a gated mix of the speaker stream and the conversation-level
        # state (same as the official implementation).
        speaker_state = fusion.asd_enc2(speakers)
        shared = conversation_state.expand(-1, speaker_state.shape[1], -1)
        gate = fusion.conductor_gate(torch.cat([speaker_state, shared], dim=-1))
        return speaker_state + gate * shared


class IncrementalMuVAP:
    """Compute each speaker's current-speech logits of ``MuVAP`` one frame at a time, storing keys
    and values.

    The fusion part is advanced with ``IncrementalFusion`` and the per-speaker temporal layers
    before the current-speech head with ``IncrementalLayer``; the speaker-axis layers are
    self-contained within a frame, so they are passed through as is. Each layer reads the keys of
    the most recent ``window`` frames. For models with stacked temporal layers, the output equals
    ``MuVAP.fuse`` over the whole sequence for a model trained with ``context_frames`` (each layer's
    sliding window).
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        muvap: MuVAP,
        batch: int,
        speakers: int,
        frames: int,
        window: int,
        device: torch.device,
    ) -> None:
        """
        Args:
            muvap: Trained ``MuVAP`` (eval mode, with a current-speech head).
            batch: Number of sequences advanced together.
            speakers: Number of speakers per sequence.
            frames: Maximum number of frames per sequence.
            window: Number of frames to look at when the attention has no ``window``.

        Raises:
            ValueError: If there is no current-speech head, or if there are layers before the head
                but ``context_frames`` is not set (the incremental computation would not match
                training).
        """

        if muvap.activity is None:
            raise ValueError("incremental activity needs the activity head")
        if muvap.speaker_input is not None and muvap.context_frames is None:
            raise ValueError("stacked temporal layers need context_frames")
        self.muvap = muvap
        self.fusion = IncrementalFusion(muvap.fusion, batch, frames, window, device)
        self.temporal = [
            IncrementalLayer(layer, batch * speakers, frames, window, device)
            for layer in muvap.speaker_temporal
        ]

    @jaxtyped(typechecker=beartype)
    def step(
        self,
        t: int,
        conversation: Float[Tensor, "batch vap_dim"],
        speakers: Float[Tensor, "batch speakers speaker_dim"],
        speaker_mask: Bool[Tensor, "batch speakers"],
    ) -> Float[Tensor, "batch speakers"]:
        """Add the input at time ``t`` and return each speaker's current-speech logits at ``t``.

        Args:
            t: Time. Call in order from 0 in steps of 1.
            conversation: VAP backbone output at ``t``.
            speakers: Per-speaker streams at ``t`` (the input to ``MuVAP.fuse``).
            speaker_mask: Speakers read by the intra-frame attention at ``t``.
        """

        muvap = self.muvap
        # (B, S, D) -> (B, S, 1, D) -> (B, S, D). Per-part normalization and the like are
        # independent at each time.
        streams = muvap.speaker_streams(speakers[:, :, None])[:, :, 0]
        states = self.fusion.step(t, conversation, streams, speaker_mask)
        if self.temporal:
            # (B, S, D) -> (B, S, 1, D) -> (B, S, D)
            hidden = muvap.speaker_branch_inputs(states[:, :, None], conversation[:, None])
            hidden = hidden[:, :, 0]
            for index, layer in enumerate(self.temporal):
                # (B, S, D) -> (B * S, D) -> (B, S, D). Pass each speaker along the time axis, then
                # along the speaker axis.
                hidden = layer.step(t, rearrange(hidden, "b s d -> (b s) d"))
                hidden = rearrange(hidden, "(b s) d -> b s d", b=states.shape[0])
                hidden = muvap.attend_across_speakers(index, hidden)
            states = states + hidden
        # (B, S, D) -> (B, S)
        return muvap.activity(states)[..., 0]
