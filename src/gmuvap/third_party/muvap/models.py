"""Copy of ``AudioVAP`` in ``models/vap.py`` and ``MultiModalVAP`` in ``models/muvap.py``.

The only differences from the official code are as follows (weight key names are unchanged).

- ``AudioVAP`` has no frozen audio encoder; it takes the encoder output (Mimi 12.5 Hz latents)
  instead.
- The number of output classes and the number of intervals are passed as arguments, not taken
  from ``ProjectionWindow``.
"""

import torch
import torch.nn as nn

from .attention import FrameTemporalEncoder, TransformerModel
from .projection import LinearHead


def encoder_projection(encoder_dim, model_dim):
    """``encoder_projection`` in ``models/modules/audio.py``."""
    if encoder_dim == model_dim:
        return nn.Identity()
    return nn.Sequential(nn.LayerNorm(encoder_dim), nn.Linear(encoder_dim, model_dim))


class AudioVAP(nn.Module):
    """Single-channel VAP over a mixed recording, without the frozen audio encoder."""

    def __init__(self, cfg, encoder_dim, n_classes):
        super().__init__()
        model_dim = cfg["temporal"]["d_model"]
        self.encoder_proj = encoder_projection(encoder_dim, model_dim)
        self.transformer = TransformerModel(cfg["temporal"])
        self.vap_head = LinearHead(model_dim, n_classes)

    def forward(self, features, return_embeddings=False):
        embedding = self.transformer(self.encoder_proj(features))
        logits = self.vap_head(embedding)
        if return_embeddings:
            return logits, embedding
        return logits


class MultiModalVAP(nn.Module):
    """Global and per-speaker voice activity projection from two streams."""

    def __init__(self, cfg, n_classes, n_bins):
        super().__init__()
        model_dim = cfg["temporal"]["d_model"]
        if cfg["frame"]["d_model"] != model_dim:
            raise ValueError("MuVAP frame and temporal d_model must match")

        vap_dim = cfg["vap_dim"]
        asd_dim = cfg["asd_dim"]

        self.vap_enc = nn.Sequential(
            nn.LayerNorm(vap_dim),
            nn.Linear(vap_dim, model_dim),
        )
        self.asd_enc = nn.Sequential(
            nn.LayerNorm(asd_dim),
            nn.Linear(asd_dim, model_dim),
        )
        self.asd_enc2 = nn.Sequential(
            nn.LayerNorm(asd_dim),
            nn.Linear(asd_dim, model_dim),
        )
        self.conductor_gate = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.Sigmoid(),
        )
        self.STE = FrameTemporalEncoder(cfg)
        self.gvap_head = LinearHead(model_dim, n_classes)
        self.svap_head = LinearHead(model_dim, n_bins)

    def forward(self, vap, asd, speaker_mask=None, return_embeddings=False):
        """`[B, 1, T, vap_dim]` and `[B, S, T, asd_dim]` to two logit streams."""
        vap_embedding = self.vap_enc(vap)
        asd_context = self.asd_enc(asd)
        global_embedding, _ = self.STE(
            vap_embedding, asd_context, speaker_mask=speaker_mask
        )

        speaker_embedding = self.asd_enc2(asd)
        global_per_speaker = global_embedding.expand(
            -1, speaker_embedding.shape[1], -1, -1
        )
        gate = self.conductor_gate(
            torch.cat([speaker_embedding, global_per_speaker], dim=-1)
        )
        speaker_embedding = speaker_embedding + gate * global_per_speaker

        global_logits = self.gvap_head(global_embedding)
        speaker_logits = self.svap_head(speaker_embedding)
        if return_embeddings:
            return global_logits, speaker_logits, global_embedding, speaker_embedding
        return global_logits, speaker_logits
