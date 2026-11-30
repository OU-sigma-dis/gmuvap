"""Vendored copy of the official MuVAP implementation.

Source: https://github.com/Haotian-Qi/MuVAP (MIT, see LICENSE).

``attention.py``, ``positional.py`` and ``projection.py`` are verbatim copies of
``models/modules/`` at commit ``0fe3c66e3e3536f651d321b50f07f5e1c5647a12``. ``models.py`` is a
copy of ``AudioVAP`` in ``models/vap.py`` and ``MultiModalVAP`` in ``models/muvap.py``, keeping the
official weight key names but without the frozen audio encoder and ``ProjectionWindow``. The
official package depends on torchaudio, which is incompatible with the local torch, so it is
vendored.

Changes from the official code: ``MultiHeadAttention.window`` (default ``None``, same as the
official code) and a ``window`` argument of ``causal_alibi_bias`` were added so that the causal
ALiBi attention can read only the most recent ``window`` frames.
"""
