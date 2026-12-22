"""One transcription run: backend settings, chunk results, episode lock and publication."""

import json
import logging
from collections.abc import Callable
from contextlib import contextmanager, suppress
from pathlib import Path

from filelock import FileLock, SoftFileLock, Timeout

from .audio import Audio
from .backends import MLX, TranscriptionBackend, Voxhelm, WhisperCpp
from .config import private_mkdir, settings
from .dote_assembly import (
    combine_dote_chunks as combine_dote_chunks,
    load_combined_cues,
    prepare_dote_chunks,
    whisper_text_chunks_to_dote as whisper_text_chunks_to_dote,
    whisper_to_dote as whisper_to_dote,
)
from .dote_export import (
    convert_dote_to_podlove as convert_dote_to_podlove,
    convert_to_plaintext as convert_to_plaintext,
    convert_to_srt as convert_to_srt,
    convert_to_webvtt as convert_to_webvtt,
)
from .generations import (
    can_keep_current_generation,
    derived_exports,
    promote_transcripts,
    publish_unfinished_replacement,
    restore_previous_generation,
    transcript_paths,
)
from .json_input import CONTROL_MAX_BYTES, load_control_json
from .model_identity import local_model_identity
from .prepared_audio import chunk_byte_provenance, prepared_audio_generation
from .progress import print_progress
from .safe_io import atomic_output, write_text_atomic
from .staging import (
    prepare_replacement,
    remove_abandoned_staging,
    replacement_stage,
)
from .transcript_validation import load_whisper_transcript

logger = logging.getLogger(__name__)
_EPISODE_LOCK_RELEASE_WARNING = "Could not release the episode cache lock."


def _backend_settings_metadata(backend: TranscriptionBackend) -> dict:
    """The cache metadata known from configuration, without hashing a model."""
    metadata = {
        "backend": type(backend).__name__,
        "model": getattr(backend, "model_name", None),
        "language": getattr(backend, "language", None),
        "prompt": getattr(backend, "prompt", None),
    }
    if isinstance(backend, WhisperCpp):
        metadata["processors"] = backend.processors
    if isinstance(backend, MLX):
        metadata["word_timestamps"] = backend.word_timestamps
    if isinstance(backend, Voxhelm):
        metadata["service"] = backend.cache_service_identity
    return metadata


def _check_cache_metadata_size(metadata: dict, consequence: str) -> None:
    if len(json.dumps(metadata, sort_keys=True).encode("utf-8")) > CONTROL_MAX_BYTES:
        raise RuntimeError(
            "Transcription settings exceed the cache.json size limit; shorten the "
            f"prompt, model, language or service URL. {consequence}"
        )


def backend_cache_metadata(backend: TranscriptionBackend) -> dict:
    """
    Settings that change what a backend transcribes. They are stored in the
    episode's ``cache.json``; different settings require a new transcript
    generation. Secrets such as API keys are never included.
    """
    metadata = _backend_settings_metadata(backend)
    if isinstance(backend, (WhisperCpp, MLX)):
        model_path = (
            backend.model_path
            if isinstance(backend, WhisperCpp)
            else Path(backend.model_name).expanduser()
        )
        identity = local_model_identity(model_path)
        if identity is not None:
            metadata["local_model_sha256"] = identity
    return metadata


def audio_chunks_to_text(
    service: TranscriptionBackend,
    audio_chunks: list[Path],
    *,
    validate_chunk: Callable[[Path], None] | None = None,
) -> list[Path]:
    """Convert the audio chunks to text. Only convert if the transcript does not exist yet."""
    file_names = " ".join([chunk.name for chunk in audio_chunks])
    print_progress(f"Converting {file_names} to text")

    raw_transcripts = []
    for chunk in audio_chunks:
        chunk_name = chunk.name.split(".")[0]
        transcript_name = f"{chunk_name}.json"
        transcript_path = chunk.parent / transcript_name
        if transcript_path.exists():
            load_whisper_transcript(transcript_path)
        else:
            # Admit the result and recheck inputs before making the chunk reusable.
            with atomic_output(transcript_path) as target:
                service.transcribe(chunk, target)
                if validate_chunk is not None:
                    validate_chunk(chunk)
                if not target.exists():
                    raise RuntimeError(
                        f"Transcription backend did not produce {transcript_path}"
                    )
                load_whisper_transcript(target, name=transcript_name, cached=False)
        raw_transcripts.append(transcript_path)
    return raw_transcripts


@contextmanager
def _episode_lock(audio: Audio):
    # Outside episode data so replacement cannot change the lock identity.
    lock_dir = audio.base_dir / ".locks"
    private_mkdir(lock_dir)
    # Without flock, fail instead of using a marker lock that survives a crash.
    lock = FileLock(
        lock_dir / f"{audio.cache_key}.lock", mode=0o600, fallback_to_soft=False
    )
    if isinstance(lock, SoftFileLock):
        raise RuntimeError(
            "Episode locking needs an operating system file lock, "
            "which this Python does not provide."
        )
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError(
            "Episode cache is busy; retry after the other transcription finishes."
        ) from exc
    body_error: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        try:
            lock.release()
        except Exception:
            # Cleanup reporting must preserve the primary error or result.
            with suppress(Exception):
                if body_error is None:
                    logger.warning(
                        "Episode operation completed. %s", _EPISODE_LOCK_RELEASE_WARNING
                    )
                else:
                    BaseException.add_note(body_error, _EPISODE_LOCK_RELEASE_WARNING)


def transcribe(
    url: str, backend: TranscriptionBackend, *, refresh_source: bool = False
) -> dict[str, Path]:
    audio = Audio(
        base_dir=settings.transcript_dir, url=url, refresh_source=refresh_source
    )
    with _episode_lock(audio):
        return _transcribe_locked(audio, backend)


def restore_last_success(url: str) -> dict[str, Path]:
    """Make the previous complete transcripts current again, without a backend."""
    audio = Audio(base_dir=settings.transcript_dir, url=url)
    with _episode_lock(audio):
        return restore_previous_generation(audio)


def _transcribe_locked(audio: Audio, backend: TranscriptionBackend) -> dict[str, Path]:
    audio.validate_control_files()
    # Refuse oversized settings before preparation, which discards transcripts
    # of a changed source.
    _check_cache_metadata_size(
        _backend_settings_metadata(backend), "Previous transcripts were preserved."
    )
    audio_chunks = audio.prepare_audio_for_transcription()
    # Probe before transcription or invalidating outputs, so malformed audio
    # cannot publish transcripts or discard the previous run's combined files.
    chunk_durations = [audio.chunk_duration(chunk) for chunk in audio_chunks]
    metadata = backend_cache_metadata(backend)
    try:
        cached = load_control_json(audio.cache_metadata_path, expected_type=dict)
    except FileNotFoundError:
        cached = None
    provenance = chunk_byte_provenance(audio, audio_chunks)
    if (
        cached is not None
        and "chunk_sha256" in cached
        and cached["chunk_sha256"] != provenance
    ):
        raise RuntimeError(
            "Prepared chunk bytes changed; previous transcripts were preserved. "
            "Restore the prepared audio or move the episode cache aside and retry."
        )
    metadata["chunk_sha256"] = provenance
    # The per-chunk digests are known only after preparation.
    _check_cache_metadata_size(metadata, "No new transcript was written.")

    def validate_audio(name: str | None) -> None:
        chunks = [chunk for chunk in audio_chunks if name is None or chunk.name == name]
        expected = {chunk.name: provenance[chunk.name] for chunk in chunks}
        if chunk_byte_provenance(audio, chunks) != expected:
            raise RuntimeError(
                "Prepared chunk bytes changed during transcription; retry."
            )

    # Now that the audio and settings are known, finished chunks of an earlier
    # replacement can be told apart from leftovers.
    stage = remove_abandoned_staging(audio, metadata=metadata, published=cached)
    keep_current = (
        cached is not None and cached != metadata and can_keep_current_generation(audio)
    )
    # Without complete current transcripts, an unfinished replacement still goes
    # on in its stage, e.g. after its publication was interrupted.
    if keep_current or stage is not None:
        # Bind the recovery copy to the prepared audio before inference, so an
        # unhashable inventory fails fast instead of after every replacement.
        audio_generation = prepared_audio_generation(audio)
        # Do all inference and export work without touching the current generation.
        with replacement_stage(audio, stage) as directory:
            staged = audio.stored_in(directory)
            _transcribe_prepared(
                staged,
                backend,
                prepare_replacement(staged, audio_chunks),
                chunk_durations,
                metadata,
                validate_audio=validate_audio,
            )
            if keep_current:
                promote_transcripts(audio, staged, audio_generation)
            else:
                publish_unfinished_replacement(audio, staged)
        return transcript_paths(audio)
    return _transcribe_prepared(
        audio,
        backend,
        audio_chunks,
        chunk_durations,
        metadata,
        validate_audio=validate_audio,
    )


def _transcribe_prepared(
    audio: Audio,
    backend: TranscriptionBackend,
    audio_chunks: list[Path],
    chunk_durations: list[float],
    metadata: dict,
    *,
    validate_audio: Callable[[str | None], None],
) -> dict[str, Path]:
    audio.ensure_transcript_cache_matches(metadata)

    def validate_inputs(chunk: Path) -> None:
        validate_audio(chunk.name)
        if "local_model_sha256" in metadata and backend_cache_metadata(backend) != {
            key: value for key, value in metadata.items() if key != "chunk_sha256"
        }:
            raise RuntimeError(
                "Local model changed during transcription; retry with a stable model."
            )

    text_chunks = audio_chunks_to_text(
        backend, audio_chunks, validate_chunk=validate_inputs
    )
    validate_audio(None)
    dote_chunks, pending_receipts = prepare_dote_chunks(text_chunks)
    dote_path = audio.output_path(".dote.json")
    if pending_receipts or not dote_path.exists():
        combine_dote_chunks(dote_chunks, dote_path, chunk_durations)
    cues = None
    for path, write in derived_exports(audio):
        if not pending_receipts and path.exists():
            continue
        if cues is None:
            cues = load_combined_cues(dote_path)
        write(cues, path)
    # A failed or interrupted export leaves a missing receipt, so the next
    # run refreshes all formats even if the new DOTe was already written.
    for path, receipt in pending_receipts.items():
        write_text_atomic(path, json.dumps(receipt))
    return transcript_paths(audio)
