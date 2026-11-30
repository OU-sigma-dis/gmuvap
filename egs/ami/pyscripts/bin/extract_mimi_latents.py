# SPDX-License-Identifier: Apache-2.0

"""Convert the Mix-Headset of each AMI meeting into continuous Mimi latents before quantization and
save them per meeting.

As in the official MuVAP, loudness is normalized using statistics of the whole meeting, and audio is
encoded in chunks with context. The output is ``mimi_latents.root/<split>/<meeting>.npy`` (float16
``[frames, 512]``), with the same number of frames as the token shard of the same meeting. Meetings
that already exist are skipped, so an interrupted run resumes where it left off.
"""

from logging import getLogger
from pathlib import Path

import hydra
import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig
from torchcodec.decoders import AudioDecoder

from gmuvap.functional.triton_fp32 import use_triton_layers
from gmuvap.transforms.mimi_latents import MimiLatentEncoder, normalize_loudness

logger = getLogger(__name__)

SAMPLE_RATE = 16_000


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Write the latents of the meetings that have shards in ``meetings.root`` to
    ``mimi_latents.root``.

    Args:
        config: Hydra-resolved config.

    Raises:
        ValueError: If the audio is not 16 kHz.
    """

    settings = config.mimi_latents
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = MimiLatentEncoder.from_pretrained(settings.model, settings.revision)
    encoder = encoder.to(device)
    if device.type == "cuda":
        use_triton_layers(encoder.encoder)
        use_triton_layers(encoder.encoder_transformer)
    shards = [
        shard
        for split in settings.splits
        for shard in sorted((Path(config.meetings.root) / "shards" / split).glob("*.tar"))
    ]
    for number, shard in enumerate(shards, start=1):
        meeting, split = shard.stem, shard.parent.name
        output = Path(settings.root) / split / f"{meeting}.npy"
        if output.exists():
            continue
        samples = AudioDecoder(
            str(Path(config.meetings.audio_root) / meeting / "audio" / f"{meeting}.Mix-Headset.wav")
        ).get_all_samples()
        if samples.sample_rate != SAMPLE_RATE:
            raise ValueError(f"{meeting}: expected {SAMPLE_RATE} Hz, got {samples.sample_rate}")
        # (channels, samples) -> (1, samples). Normalize loudness using statistics of the whole
        # meeting.
        waveform = normalize_loudness(samples.data.mean(dim=0, keepdim=True))[0]
        latents = encoder.encode_long(
            waveform.to(device), settings.chunk_frames, settings.context_frames
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f"{output.name}.tmp.npy")
        np.save(temporary, latents.half().cpu().numpy())
        temporary.replace(output)
        logger.info("[%d/%d] Wrote %s (%d frames)", number, len(shards), output, latents.shape[0])


if __name__ == "__main__":
    main()
