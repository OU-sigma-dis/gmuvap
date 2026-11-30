# SPDX-License-Identifier: Apache-2.0

"""Inference that advances gMuVAP one frame at a time (a loop that updates profiles with its own
current-speech predictions)."""

from gmuvap.streaming.incremental_fusion import IncrementalMuVAP
from gmuvap.streaming.self_guided import conversation_stream, self_guided_profiles
from gmuvap.streaming.streaming_gse import StreamingGSE

__all__ = ["IncrementalMuVAP", "StreamingGSE", "conversation_stream", "self_guided_profiles"]
