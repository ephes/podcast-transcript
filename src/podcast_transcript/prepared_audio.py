"""Bind transcripts and recovery copies to the bytes of the prepared audio."""

import hashlib
import json
from contextlib import closing
from pathlib import Path
from time import monotonic

from .audio import Audio
from .input_admission import file_generation
from .json_input import load_control_json
from .safe_io import regular_file_blocks, regular_file_digest

PREPARED_AUDIO_MAX_BYTES = 64 * 1024**3
PREPARED_AUDIO_HASH_TIMEOUT_SECONDS = 3600.0


class _HashBudget:
    """One byte and time budget for all prepared audio hashed in a pass."""

    def __init__(self):
        self.remaining = PREPARED_AUDIO_MAX_BYTES
        self.deadline = monotonic() + PREPARED_AUDIO_HASH_TIMEOUT_SECONDS

    def check(self) -> None:
        if monotonic() >= self.deadline:
            raise RuntimeError("Prepared audio hashing exceeded elapsed limit.")

    def digest(
        self, path: Path, *, expected_generation: tuple[int, ...] | None = None
    ) -> str:
        digest = hashlib.sha256()
        with closing(
            regular_file_blocks(path, expected_generation=expected_generation)
        ) as blocks:
            for block in blocks:
                self.check()
                self.remaining -= len(block)
                if self.remaining < 0:
                    raise RuntimeError("Prepared audio hashing exceeded byte limit.")
                digest.update(block)
        self.check()
        return digest.hexdigest()


def chunk_byte_provenance(audio: Audio, chunks: list[Path]) -> dict[str, str]:
    """Bind cached raw and derived transcripts to each admitted MP3's bytes."""
    budget = _HashBudget()
    result = {}
    for chunk in chunks:
        source = chunk
        if chunk.is_symlink():
            if not audio._is_owned_short_chunk_link(chunk, chunk_count=len(chunks)):
                raise RuntimeError("Prepared chunk link is not owned resampled audio.")
            source = audio.resampled_episode_path
        result[chunk.name] = budget.digest(source)
    return result


def _prepared_audio_digest(audio: Audio) -> str:
    """Bind recovery to the admitted MP3 inventory and any inference WAV caches."""
    budget = _HashBudget()
    chunks = audio._load_chunk_manifest()
    if chunks is None:
        raise RuntimeError("Recovery requires a valid prepared audio inventory.")
    resampled = audio.resampled_episode_path
    wavs = [chunk.with_suffix(".wav") for chunk in chunks]
    wavs = [wav for wav in wavs if wav.exists() or wav.is_symlink()]
    inventory = hashlib.sha256()

    def record(path: Path, digest: str) -> None:
        name = path.relative_to(audio.podcast_dir).as_posix()
        inventory.update(json.dumps((name, digest)).encode() + b"\n")

    budget.check()
    resampled_generation = file_generation(resampled.lstat())
    resampled_digest = budget.digest(
        resampled, expected_generation=resampled_generation
    )
    record(resampled, resampled_digest)
    for chunk in chunks:
        budget.check()
        if not chunk.is_symlink():
            record(chunk, budget.digest(chunk))
            continue
        if not audio._is_owned_short_chunk_link(chunk, chunk_count=len(chunks)):
            raise RuntimeError("Recovery requires an owned short chunk link.")
        if file_generation(resampled.lstat()) != resampled_generation:
            raise RuntimeError(
                "Prepared audio changed before short chunk digest reuse."
            )
        budget.check()
        record(chunk, resampled_digest)
    for wav in wavs:
        budget.check()
        record(wav, budget.digest(wav))
    return inventory.hexdigest()


def prepared_audio_generation(audio: Audio) -> dict[str, str | None]:
    """What a recovery copy records about the audio its transcripts belong to."""
    result: dict[str, str | None] = {}
    for name in ("source.json", "chunks/chunks.json"):
        path = audio.podcast_dir / name
        try:
            load_control_json(path)
        except FileNotFoundError:
            result[name] = None
        else:
            result[name] = regular_file_digest(path)
    result["prepared_audio_sha256"] = _prepared_audio_digest(audio)
    return result
