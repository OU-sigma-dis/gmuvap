# SPDX-License-Identifier: Apache-2.0

"""Crop faces from AMI frontal camera video and turn them into the official MuVAP frozen ASD
embeddings.

The official ASD (``asd-mimi``) depends on torchaudio, which is incompatible with this repository's
torch, so this script runs in a separate environment (one with the official repository placed at
``asd.code_root`` and added to ``PYTHONPATH``). The steps for each meeting are as follows.

1. Map the frontal cameras (Closeup1–4) to participants (``global_name``) using ``meetings.xml``.
2. Every ``detect_every`` frames, detect faces with S3FD on the downscaled frame, and linearly
   interpolate in between.
3. Turn them into sequences of 112×112 grayscale faces with the official ``crop_face``. Times with
   no detection get a blank face.
4. Pass the Mix-Headset (loudness-normalized over the whole meeting) and the faces through ASD in
   chunks with context.
5. Average the 25 Hz embeddings 2 frames at a time to get 12.5 Hz, the same as Mimi.

An embedding with all faces blanked is also produced as the last stream. It is used for training and
evaluation with face dropping. The output is ``asd.root/<meeting>.npy`` (float16 ``[participants +
1, frames, 512]``, read via memory map during training) and ``asd.root/<meeting>.npz``
(``speakers``: ``global_name`` of each stream, ``visible``: bool ``[participants, frames]`` of the
times when the face is visible).
"""

import sys
import xml.etree.ElementTree as ET
from logging import getLogger
from pathlib import Path

import cv2
import hydra
import numpy as np
import soundfile
import torch
import yaml
from einops import rearrange, reduce
from face_alignment.detection.sfd.sfd_detector import SFDDetector
from omegaconf import DictConfig
from tqdm import tqdm

logger = getLogger(__name__)

SAMPLE_RATE = 16_000
# One 25 Hz ASD frame expressed in 16 kHz samples (40 ms).
ASD_FRAME_SAMPLES = 640
FACE = 112
BLANK = 128


def camera_speakers(meetings_xml: Path) -> dict[str, dict[str, str]]:
    """Read ``{camera: global_name}`` for each meeting from ``meetings.xml``."""

    mapping: dict[str, dict[str, str]] = {}
    for meeting in ET.parse(meetings_xml).getroot():
        cameras = {
            speaker.get("camera"): speaker.get("global_name")
            for speaker in meeting
            if speaker.get("camera")
        }
        mapping[meeting.get("observation")] = cameras
    return mapping


def detect_boxes(
    path: Path, detector: SFDDetector, frames: int, every: int, scale: float, batch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Detect faces every ``every`` frames and interpolate the box and validity mask for each frame.

    Pick the largest face in each detection frame. If both neighboring detection frames have a face,
    interpolate linearly; if only one side does, use the nearer box up to ``every // 2`` frames.
    Other frames are treated as having no face.

    Returns:
        ``[frames, 4]`` xyxy boxes (original resolution) and ``[frames]`` whether a face is present.
    """

    capture = cv2.VideoCapture(str(path))
    keys, images = [], []
    found: dict[int, np.ndarray] = {}

    def flush() -> None:
        # Pad to ``batch`` images with black images so the input shape stays fixed (the shape
        # would otherwise change for a remainder batch).
        images.extend([np.zeros_like(images[0])] * (batch - len(images)))
        # (N, H, W, 3) BGR -> (N, 3, H, W) RGB, downscaled for detection.
        tensor = torch.from_numpy(np.stack(images)[..., ::-1].copy()).cuda()
        tensor = rearrange(tensor, "n h w c -> n c h w").float()
        tensor = torch.nn.functional.interpolate(tensor, scale_factor=scale, mode="bilinear")
        for key, boxes in zip(keys, detector.detect_from_batch(tensor), strict=False):
            boxes = [box for box in boxes if box[4] > 0.5]
            if boxes:
                largest = max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
                found[key] = np.asarray(largest[:4]) / scale
        keys.clear()
        images.clear()

    for index in range(frames):
        if index % every:
            if not capture.grab():
                break
            continue
        ok, image = capture.read()
        if not ok:
            break
        keys.append(index)
        images.append(image)
        if len(images) == batch:
            flush()
    if images:
        flush()
    capture.release()

    boxes = np.zeros((frames, 4), dtype=np.float32)
    visible = np.zeros(frames, dtype=bool)
    for index in range(frames):
        previous, following = index - index % every, index - index % every + every
        if previous in found and following in found:
            weight = (index - previous) / every
            boxes[index] = (1 - weight) * found[previous] + weight * found[following]
            visible[index] = True
        elif previous in found and index - previous <= every // 2:
            boxes[index], visible[index] = found[previous], True
        elif following in found and following - index <= every // 2:
            boxes[index], visible[index] = found[following], True
    return boxes, visible


def crop_faces(path: Path, boxes: np.ndarray, visible: np.ndarray, crop_face) -> np.ndarray:
    """Crop each frame with ``crop_face``. Missing or unreadable frames get a blank face."""

    faces = np.full((len(boxes), FACE, FACE), BLANK, dtype=np.uint8)
    capture = cv2.VideoCapture(str(path))
    for index in range(len(boxes)):
        ok, image = capture.read()
        if not ok:
            break
        if visible[index]:
            faces[index] = crop_face(image, boxes[index])
    capture.release()
    return faces


def normalized_audio(path: Path, samples: int) -> torch.Tensor:
    """A 16 kHz mixture ``[1, samples]``, loudness-normalized over the whole meeting as in the
    official loader."""

    from data.media import normalize_waveform

    waveform, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate}")
    waveform = torch.from_numpy(waveform.mean(axis=1))[None]
    waveform, _ = normalize_waveform(waveform)
    return torch.nn.functional.pad(waveform, (0, max(samples - waveform.shape[-1], 0)))[:, :samples]


def asd_embeddings(
    asd: torch.nn.Module, audio: torch.Tensor, faces: list[np.ndarray], window: int, context: int
) -> np.ndarray:
    """Pass per-participant faces ``[frames, 112, 112]`` and the shared audio through ASD in chunks
    with context.

    A stream with all faces blanked is added last. Each chunk always takes ``context + window``
    frames as input (the first chunk, having no preceding context, extends further forward instead,
    and the end of the meeting is padded with blank faces and silence), so the input shape is the
    same for every meeting. Faces are built per chunk as ``[streams, length, 112, 112]`` instead of
    as a single array for the whole meeting, to limit memory use.

    Returns:
        ``[streams, frames, 512]`` float32 embeddings (25 Hz).
    """

    frames = len(faces[0])
    streams = len(faces) + 1
    length = context + window
    audio = torch.nn.functional.pad(audio, (0, length * ASD_FRAME_SAMPLES))
    outputs = []
    for start in range(0, frames, window):
        first = max(start - context, 0)
        end = first + length
        clip = audio[:, first * ASD_FRAME_SAMPLES : end * ASD_FRAME_SAMPLES].cuda()
        # The tail and the last stream remain blank faces. (S, length, 112, 112)
        visual = np.full((streams, length, FACE, FACE), BLANK, dtype=np.uint8)
        for stream, face in enumerate(faces):
            part = face[first:end]
            visual[stream, : len(part)] = part
        visual = torch.from_numpy(visual).cuda().float()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            # All streams hear the same mixture. (1, S) -> (streams, 1, S)
            _, _, _, fused, _, _ = asd(
                clip[None].expand(streams, -1, -1), visual, return_embeddings=True
            )
        outputs.append(fused[:, start - first : start - first + window].float().cpu().numpy())
    return np.concatenate(outputs, axis=1)[:, :frames]


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(config: DictConfig) -> None:
    """Write the ASD embeddings of the meetings in ``mimi_latents.root`` to ``asd.root``."""

    settings = config.asd
    sys.path.insert(0, str(settings.code_root))
    from models.asd import AudioVisualASD
    from models.release import load_weights
    from preprocess.asd.video import crop_face

    weights = Path(settings.weights)
    asd_config = yaml.safe_load((weights / "config.yaml").read_text())["asd"]
    asd = load_weights(AudioVisualASD(asd_config), weights / "weights.pt").cuda().eval()
    detector = SFDDetector(device="cuda")
    speakers = camera_speakers(Path(settings.meetings_xml))
    latents = sorted(Path(config.mimi_latents.root).glob("*/*.npy"))
    for latent in tqdm(latents, desc="AMI ASD", unit="meeting"):
        meeting = latent.stem
        output = Path(settings.root) / f"{meeting}.npz"
        if output.exists():
            continue
        videos = {
            camera: Path(settings.video_root) / f"{meeting}.{camera}.avi"
            for camera in speakers[meeting]
        }
        # Finished videos have ``<name>.done``, so videos still being fetched are not read.
        if not all(Path(f"{path}.done").exists() for path in videos.values()):
            logger.info("Skip %s: videos are not downloaded yet", meeting)
            continue
        # Match the number of Mimi's 12.5 Hz frames; ASD is computed at twice that, 25 Hz.
        frames = 2 * np.load(latent, mmap_mode="r").shape[0]
        audio = normalized_audio(
            Path(config.meetings.audio_root) / meeting / "audio" / f"{meeting}.Mix-Headset.wav",
            frames * ASD_FRAME_SAMPLES,
        )
        names, faces, visible = [], [], []
        for camera, path in videos.items():
            boxes, seen = detect_boxes(
                path, detector, frames, settings.detect_every, settings.detect_scale, 32
            )
            names.append(speakers[meeting][camera])
            faces.append(crop_faces(path, boxes, seen, crop_face))
            visible.append(seen)
        embeddings = asd_embeddings(asd, audio, faces, settings.window, settings.context)
        # (streams, 2T, 512) -> (streams, T, 512). 2 frames at 25 Hz are 1 Mimi frame.
        embeddings = reduce(embeddings, "s (t two) d -> s t d", "mean", two=2).astype(np.float16)
        # If a face is present in either of the 2 frames, that Mimi frame is treated as having a
        # face.
        # (speakers, 2T) -> (speakers, T)
        seen = reduce(np.stack(visible), "s (t two) -> s t", "max", two=2)
        for name, rate in zip(names, seen.mean(axis=1), strict=True):
            logger.info("%s %s: face visible in %.1f%% of frames", meeting, name, 100 * rate)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Write the embeddings first and place the .npz last (if the .npz exists, it is complete).
        np.save(output.with_suffix(".npy"), embeddings)
        temporary = output.with_name(f"{output.stem}.tmp.npz")
        np.savez(temporary, speakers=np.array(names), visible=seen)
        temporary.replace(output)
        logger.info("Wrote %s", output)


if __name__ == "__main__":
    main()
