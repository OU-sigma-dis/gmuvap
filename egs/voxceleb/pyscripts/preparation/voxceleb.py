# SPDX-License-Identifier: Apache-2.0

"""Download, inspect, and normalize audio-only VoxCeleb archives."""

import hashlib
import json
import logging
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import repeat
from pathlib import Path
from typing import TypedDict
from urllib.request import urlopen
from zipfile import ZipFile

from beartype import beartype
from huggingface_hub import hf_hub_download
from jaxtyping import jaxtyped
from torchcodec.decoders import AudioDecoder

from pyscripts.preparation.progress import log_progress

logger = logging.getLogger(__name__)

TRIAL_FILENAME = "veri_test2.txt"
SPEAKER_PATTERN = re.compile(r"^id\d{5}$")
AUDIO_SUFFIXES = {".aac", ".m4a", ".wav"}

# Only the audio and metadata archives. For VoxCeleb2, fetch AAC rather than the huge MP4.
DOWNLOAD_FILES = {
    "vox1": (
        "vox1/vox1_dev_wav.zip",
        "vox1/vox1_test_wav.zip",
        "vox1/vox1_dev_txt.zip",
        "vox1/vox1_test_txt.zip",
        "vox1/vox1_meta.csv",
    ),
    "vox2": (
        "vox2/vox2_aac_1.zip",
        "vox2/vox2_aac_2.zip",
        "vox2/vox2_test_aac.zip",
        "vox2/vox2_dev_txt.zip",
        "vox2/vox2_meta.csv",
    ),
}


class ManifestRecord(TypedDict):
    """One normalized audio item written to the JSONL manifest."""

    speaker_id: str
    utterance_id: str
    relative_path: str
    sample_rate: int
    duration: float
    split: str
    checksum: str


@jaxtyped(typechecker=beartype)
def _download_files(
    data_root: Path, repo_id: str, revision: str, datasets: tuple[str, ...]
) -> list[Path]:
    """Fetch under ``raw/`` while preserving the directory structure of the HF repository."""

    downloaded: list[Path] = []
    target_dir = data_root / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        for filename in DOWNLOAD_FILES[dataset]:
            path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=filename,
                    revision=revision,
                    local_dir=str(target_dir),
                )
            )
            downloaded.append(path)
            logger.info("Downloaded %s", path)
    return downloaded


@jaxtyped(typechecker=beartype)
def _download_trial_file(data_root: Path, url: str) -> Path:
    target = data_root / "raw" / "vox1" / TRIAL_FILENAME
    if target.exists():
        return target
    temporary = target.with_suffix(target.suffix + ".tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response, temporary.open("wb") as file:
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
    temporary.replace(target)
    logger.info("Downloaded VoxCeleb1-O trials to %s", target)
    return target


@jaxtyped(typechecker=beartype)
def download_voxceleb(data_root: Path, repo_id: str, revision: str, trial_url: str) -> list[Path]:
    """Fetch the audio-only VoxCeleb1/2 archives from Hugging Face.

    The text archive of the same name on HF holds frame metadata, so
    ``veri_test2.txt`` of VoxCeleb1-O is fetched separately from ``trial_url``.

    Args:
        data_root: Dataset root in which the ``raw`` directory is placed.
        repo_id: Hugging Face dataset repository ID.
        revision: Revision of the dataset to fetch.
        trial_url: URL of VoxCeleb1-O ``veri_test2.txt``.

    Returns:
        Paths of the fetched archives and metadata.
    """

    logger.info("Downloading VoxCeleb audio archives from %s@%s", repo_id, revision)
    downloaded = _download_files(data_root, repo_id, revision, tuple(DOWNLOAD_FILES))
    downloaded.append(_download_trial_file(data_root, trial_url))
    return downloaded


@jaxtyped(typechecker=beartype)
def _safe_extract(archive: Path, destination: Path) -> None:
    """Extract an archive, rejecting members that would be written outside the destination."""

    marker = destination / ".complete"
    if marker.exists():
        return

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            target = (root / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe path in archive {archive}: {member.filename}")
        zip_file.extractall(root)
    marker.touch()
    logger.info("Extracted %s", archive)


@jaxtyped(typechecker=beartype)
def _extract_archives(data_root: Path) -> None:
    for dataset in DOWNLOAD_FILES:
        raw_root = data_root / "raw" / dataset
        archives = sorted(raw_root.glob("*.zip"))
        if not archives:
            raise FileNotFoundError(f"No archives found under {raw_root}; run download first")
        for archive in archives:
            _safe_extract(archive, archive.parent / archive.stem)


@jaxtyped(typechecker=beartype)
def _speaker_and_utterance(path: Path) -> tuple[str, str]:
    """Treat ``idXXXXX`` in the path as the speaker ID and the rest as the utterance ID
    (``.wav``).
    """

    parts = path.parts
    for index, part in enumerate(parts[:-1]):
        if SPEAKER_PATTERN.fullmatch(part):
            utterance_parts = (*parts[index + 1 : -1], path.with_suffix(".wav").name)
            return part, "/".join(utterance_parts)
    raise RuntimeError(f"Could not find a VoxCeleb speaker ID in {path}")


@jaxtyped(typechecker=beartype)
def _audio_sources(data_root: Path) -> list[tuple[str, str, Path]]:
    """Enumerate extracted audio as ``(dataset, split, path)``."""

    sources: list[tuple[str, str, Path]] = []
    for dataset in DOWNLOAD_FILES:
        raw_root = data_root / "raw" / dataset
        for archive_root in sorted(path for path in raw_root.iterdir() if path.is_dir()):
            split = "test" if "test" in archive_root.name.lower() else "development"
            for path in sorted(archive_root.rglob("*")):
                if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
                    sources.append((dataset, split, path))
    if not sources:
        raise FileNotFoundError(f"No AAC/M4A/WAV files found under {data_root / 'raw'}")
    return sources


@jaxtyped(typechecker=beartype)
def _validate_metadata(data_root: Path, sources: list[tuple[str, str, Path]]) -> None:
    """Check that all speakers and splits of the extracted audio are declared in the metadata CSV.

    Declared speakers without audio only produce a warning.

    The VoxCeleb1 CSV is tab-separated; the VoxCeleb2 CSV is comma-separated.
    """

    actual = {(dataset, _speaker_and_utterance(path)[0], split) for dataset, split, path in sources}
    for dataset in DOWNLOAD_FILES:
        metadata_paths = sorted((data_root / "raw" / dataset).glob("*_meta.csv"))
        if len(metadata_paths) != 1:
            raise RuntimeError(f"Expected one {dataset} metadata CSV, found {metadata_paths}")
        declared: set[tuple[str, str, str]] = set()
        with metadata_paths[0].open(encoding="utf-8-sig", newline="") as file:
            delimiter = "\t" if dataset == "vox1" else ","
            for row in DictReader(file, delimiter=delimiter, skipinitialspace=True):
                values = {key.strip(): (value or "").strip() for key, value in row.items() if key}
                identity_key = next(
                    (key for key in values if key.startswith("VoxCeleb") and key.endswith("ID")),
                    None,
                )
                if identity_key is None or not values.get("Set"):
                    raise RuntimeError(f"Malformed {metadata_paths[0]} row: {row}")
                split = "development" if values["Set"] == "dev" else values["Set"]
                declared.add((dataset, values[identity_key], split))
        observed = {item for item in actual if item[0] == dataset}
        if undeclared := observed - declared:
            raise RuntimeError(
                f"Metadata mismatch for {dataset}: undeclared speakers {sorted(undeclared)[:10]}"
            )
        # Note: vox2_meta.csv lists 120 test speakers, but the distributed archive has
        # only the official 118 (id04170 and id05348 are missing).
        if missing := declared - observed:
            logger.warning(
                "%d %s speakers in metadata have no audio: %s",
                len(missing),
                dataset,
                sorted(speaker for _, speaker, _ in missing),
            )


@jaxtyped(typechecker=beartype)
def select_validation_speakers(speakers: set[str], fraction: float, seed: int) -> list[str]:
    """Deterministically select a fixed fraction of speakers for validation.

    Args:
        speakers: Speaker IDs of the development split.
        fraction: Fraction of speakers to select.
        seed: Seed used to shuffle the speaker IDs.

    Returns:
        Speaker IDs assigned to validation (sorted).

    Raises:
        ValueError: If ``fraction`` is outside (0, 1).
    """

    if not 0 < fraction < 1:
        raise ValueError(f"Validation fraction must be between 0 and 1: {fraction}")
    ordered = sorted(speakers)
    count = max(1, round(len(ordered) * fraction)) if ordered else 0
    generator = random.Random(seed)
    generator.shuffle(ordered)
    return sorted(ordered[:count])


@jaxtyped(typechecker=beartype)
def sha256_file(path: Path) -> str:
    """Return the SHA-256 of the file contents as a hexadecimal string.

    Args:
        path: Target file.

    Returns:
        SHA-256 digest.
    """

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@jaxtyped(typechecker=beartype)
def _run_ffmpeg(source: Path, output: Path, sample_rate: int) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "flac",
            # Note: Without this, AAC float output becomes s32 FLAC, which is about 2.5 times
            # larger.
            "-sample_fmt",
            "s16",
            # The format cannot be inferred from the temporary file's extension, so state it
            # explicitly.
            "-f",
            "flac",
            str(output),
        ],
        check=True,
    )


@jaxtyped(typechecker=beartype)
def _normalize_audio(source: Path, output: Path, sample_rate: int) -> tuple[int, float]:
    """Convert to 16-bit mono FLAC with ffmpeg and return the sampling rate and duration.

    If ``output`` already exists, conversion is skipped and only inspection and duration retrieval
    are done. To avoid leaving an incomplete FLAC on interruption, write to a temporary file and
    then replace ``output``.
    """

    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f"{output.name}.tmp")
        _run_ffmpeg(source, temporary, sample_rate)
        temporary.replace(output)
    decoder = AudioDecoder(str(output))
    metadata = decoder.metadata
    if (
        metadata.num_channels != 1
        or metadata.sample_rate != sample_rate
        or metadata.sample_format != "s16"
    ):
        raise RuntimeError(
            f"Unexpected normalized format for {output}: "
            f"{metadata.num_channels}ch/{metadata.sample_rate}Hz/{metadata.sample_format}"
        )
    duration = decoder.get_all_samples().data.shape[1] / sample_rate
    return sample_rate, duration


@jaxtyped(typechecker=beartype)
def _normalize_and_hash(source: Path, output: Path, sample_rate: int) -> tuple[int, float, str]:
    """Normalize one utterance and return its sampling rate, duration, and SHA-256. Run in a
    worker.
    """

    actual_rate, duration = _normalize_audio(source, output, sample_rate)
    return actual_rate, duration, sha256_file(output)


@jaxtyped(typechecker=beartype)
def normalize_all(
    jobs: list[tuple[Path, Path]], sample_rate: int, num_workers: int
) -> list[tuple[int, float, str]]:
    """Normalize ``(input, output)`` pairs in parallel across processes.

    Results are returned in the same order as ``jobs``. Starting ffmpeg and decoding are the
    bottleneck, so parallelize with processes rather than threads.

    Args:
        jobs: Pairs of input audio and output FLAC paths.
        sample_rate: Sampling rate after normalization.
        num_workers: Number of processes to run in parallel.

    Returns:
        Sampling rate, duration [s], and SHA-256 of each utterance.
    """

    sources = [source for source, _ in jobs]
    outputs = [output for _, output in jobs]
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = executor.map(
            _normalize_and_hash, sources, outputs, repeat(sample_rate), chunksize=64
        )
        return list(log_progress(results, "normalize", "utterance", total=len(jobs)))


@jaxtyped(typechecker=beartype)
def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """Atomically write records as JSONL via a temporary file.

    Args:
        path: Output destination.
        records: JSON-serializable records.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


@jaxtyped(typechecker=beartype)
def _trial_records(data_root: Path) -> list[dict[str, object]]:
    """Read VoxCeleb1-O trials in ``label enrollment test`` format."""

    trials: list[dict[str, object]] = []
    path = data_root / "raw" / "vox1" / TRIAL_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Missing VoxCeleb1-O trial file: {path}; run download first")
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) >= 3 and fields[0] in {"0", "1"}:
            trials.append(
                {
                    "label": int(fields[0]),
                    "enrollment": fields[1],
                    "test": fields[2],
                    "source": f"{path.name}:{line_number}",
                }
            )
    if not trials:
        raise RuntimeError(f"No VoxCeleb1-O trials found in {path}")
    return trials


@jaxtyped(typechecker=beartype)
def drop_duplicate_audio(records: list[ManifestRecord]) -> list[ManifestRecord]:
    """Remove all utterances with identical audio content from non-test splits.

    VoxCeleb contains the same segment duplicated under different speaker IDs and video IDs, which
    causes contradictory training labels and leakage into validation. Test is kept because the
    official trials reference both duplicates.

    Args:
        records: Records of normalized audio.

    Returns:
        Records with duplicates removed (input order is preserved).
    """

    counts = Counter(record["checksum"] for record in records)
    kept = [
        record for record in records if record["split"] == "test" or counts[record["checksum"]] == 1
    ]
    logger.warning("Dropped %d utterances with duplicated audio", len(records) - len(kept))
    return kept


@jaxtyped(typechecker=beartype)
def _validate_records(records: list[ManifestRecord], trials: list[dict[str, object]]) -> None:
    """Reject duplicate utterances, invalid metadata, and dangling trial references."""

    keys: set[tuple[str, str]] = set()
    paths = {f"{record['speaker_id']}/{record['utterance_id']}" for record in records}
    for record in records:
        key = (record["speaker_id"], record["utterance_id"])
        if key in keys:
            raise RuntimeError(f"Duplicate speaker/utterance metadata: {key}")
        keys.add(key)
        if record["sample_rate"] <= 0 or record["duration"] <= 0:
            raise RuntimeError(f"Invalid audio metadata: {record}")

    for trial in trials:
        if trial["enrollment"] not in paths or trial["test"] not in paths:
            raise RuntimeError(f"VoxCeleb1-O trial references missing audio: {trial}")


@jaxtyped(typechecker=beartype)
def prepare_voxceleb(
    data_root: Path,
    sample_rate: int,
    validation_fraction: float,
    validation_seed: int,
    num_workers: int,
) -> Path:
    """Extract and normalize VoxCeleb audio and write reproducible manifests.

    Generates the following files under ``manifests/``.

    - ``voxceleb.jsonl``: speaker, utterance, relative path, sampling rate, duration, split, SHA-256
    - ``vox1_o_trials.jsonl``: trial labels and references of VoxCeleb1-O
    - ``validation_speakers.txt``: deterministically selected validation speakers

    Args:
        data_root: Dataset root holding the downloaded archives in ``raw``.
        sample_rate: Sampling rate of the normalized FLAC.
        validation_fraction: Fraction of development speakers assigned to validation.
        validation_seed: Seed of the speaker-level validation split.
        num_workers: Number of processes used for normalization.

    Returns:
        Path of the generated JSONL manifest.
    """

    _extract_archives(data_root)
    sources = _audio_sources(data_root)
    _validate_metadata(data_root, sources)
    development_speakers = {
        _speaker_and_utterance(path)[0] for _, split, path in sources if split == "development"
    }
    validation_speakers = select_validation_speakers(
        development_speakers, validation_fraction, validation_seed
    )
    validation_set = set(validation_speakers)
    logger.info(
        "Selected %d validation speakers from %d", len(validation_set), len(development_speakers)
    )

    processed_root = data_root / "processed"
    entries: list[tuple[str, str, str, Path, Path]] = []
    for dataset, source_split, source in sources:
        speaker_id, utterance_id = _speaker_and_utterance(source)
        split = (
            "validation"
            if source_split == "development" and speaker_id in validation_set
            else source_split
        )
        # Keep utterance_id as ``.wav`` for matching against trials; only the file becomes FLAC.
        output = (processed_root / dataset / split / speaker_id / utterance_id).with_suffix(".flac")
        entries.append((speaker_id, utterance_id, split, source, output))

    logger.info("Normalizing %d utterances with %d workers", len(entries), num_workers)
    results = normalize_all(
        [(source, output) for *_, source, output in entries], sample_rate, num_workers
    )
    records: list[ManifestRecord] = [
        {
            "speaker_id": speaker_id,
            "utterance_id": utterance_id,
            "relative_path": output.relative_to(data_root).as_posix(),
            "sample_rate": actual_rate,
            "duration": duration,
            "split": split,
            "checksum": checksum,
        }
        for (speaker_id, utterance_id, split, _, output), (actual_rate, duration, checksum) in zip(
            entries, results, strict=True
        )
    ]

    records = drop_duplicate_audio(records)
    trials = _trial_records(data_root)
    _validate_records(records, trials)
    manifest_path = data_root / "manifests" / "voxceleb.jsonl"
    write_jsonl(manifest_path, records)
    write_jsonl(data_root / "manifests" / "vox1_o_trials.jsonl", trials)
    speaker_path = data_root / "manifests" / "validation_speakers.txt"
    speaker_path.write_text("\n".join(validation_speakers) + "\n", encoding="utf-8")
    logger.info("Wrote %d records to %s", len(records), manifest_path)
    return manifest_path
