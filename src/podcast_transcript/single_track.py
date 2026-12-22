import json
import hashlib
import logging
import shutil
import stat
import os
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, closing, suppress
from fractions import Fraction

from pathlib import Path
from time import monotonic

from filelock import FileLock, SoftFileLock, Timeout
from .dote_export import (
    _ExportCue,
    _load_export_cues,
    _write_plaintext,
    _write_podlove,
    _write_srt,
    _write_webvtt,
    convert_dote_to_podlove as convert_dote_to_podlove,
    convert_to_plaintext as convert_to_plaintext,
    convert_to_srt as convert_to_srt,
    convert_to_webvtt as convert_to_webvtt,
)
from .progress import print_progress

from .audio import (
    Audio,
    ModelBudget,
    GENERATED_TRANSCRIPT_RE,
    LATER_TRANSCRIPT_OUTPUT_SUFFIXES,
    TRANSCRIPT_OUTPUT_LABELS,
    TRANSCRIPT_OUTPUT_SUFFIXES,
)
from .backends import MLX, TranscriptionBackend, Voxhelm, WhisperCpp
from .config import private_mkdir, settings
from .input_admission import file_generation
from .json_input import CONTROL_MAX_BYTES, load_control_json
from .transcript_validation import (
    DOTE_MAX_MILLISECONDS,
    validate_segments,
    validate_dote,
    exact_seconds,
    seconds_to_milliseconds,
    load_whisper_transcript,
    load_dote,
    _iter_dote_file_cues,
    _read_transcript,
    format_dote_timecode,
)
from .safe_io import (
    TranscriptWorkBudget,
    TranscriptWorkBudgetError,
    atomic_output,
    durable_unlink,
    sync_directory,
    copy_file_atomic,
    read_regular_bounded,
    regular_file_blocks,
    write_bytes_atomic,
    write_complete,
    write_text_atomic,
)


logger = logging.getLogger(__name__)
_EPISODE_LOCK_RELEASE_WARNING = "Could not release the episode cache lock."


MODEL_DIRECTORY_DESCRIPTORS_SUPPORTED = (
    hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.scandir in os.supports_fd
)


def local_model_identity(path: Path) -> str | None:
    """Hash local model bytes, including relative filenames for directory models."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None  # MLX also accepts non-local model identifiers.
    if stat.S_ISREG(info.st_mode):
        return Audio._content_fingerprint(path, source_budget=False)
    if stat.S_ISDIR(info.st_mode):
        try:
            return _directory_model_identity(path, info)
        except OSError:
            raise RuntimeError(
                "Local model directory changed or could not be admitted."
            ) from None
    raise RuntimeError(
        "Local model must be a regular file or directory without symlinks."
    )


def _directory_generation(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _model_directory_at(
    root: int,
    parts: tuple[str, ...],
    admitted: dict[tuple[str, ...], os.stat_result],
    budget: ModelBudget,
):
    """Reopen components from the pinned root, keeping only two traversal descriptors live."""
    descriptor = os.dup(root)
    try:
        for depth in range(len(parts) + 1):
            budget.check()
            if depth:
                child = os.open(
                    parts[depth - 1],
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=descriptor,
                )
                os.close(descriptor)
                descriptor = child
            if _directory_generation(os.fstat(descriptor)) != _directory_generation(
                admitted[parts[:depth]]
            ):
                raise RuntimeError("Local model directory changed during hashing.")
        yield descriptor
        budget.check()
        if _directory_generation(os.fstat(descriptor)) != _directory_generation(
            admitted[parts]
        ):
            raise RuntimeError("Local model directory changed during hashing.")
    finally:
        os.close(descriptor)


def _directory_model_identity(path: Path, info: os.stat_result) -> str:
    if not MODEL_DIRECTORY_DESCRIPTORS_SUPPORTED:
        raise RuntimeError(
            "Local model directory requires no-follow directory descriptor support."
        )
    budget = ModelBudget()
    root = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        admitted: dict[tuple[str, ...], os.stat_result] = {(): info}
        artifacts = []
        pending: list[tuple[str, ...]] = [()]
        while pending:
            parts = pending.pop()
            with _model_directory_at(root, parts, admitted, budget) as directory:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        budget.admit_entry()
                        child_parts = (*parts, entry.name)
                        child_info = os.stat(
                            entry.name, dir_fd=directory, follow_symlinks=False
                        )
                        if stat.S_ISDIR(child_info.st_mode):
                            admitted[child_parts] = child_info
                            pending.append(child_parts)
                        elif stat.S_ISREG(child_info.st_mode):
                            artifacts.append(child_parts)
                        else:
                            raise RuntimeError(
                                "Local model directory must contain only regular files and directories without symlinks."
                            )
        # Sorting stays compatible and is bounded by the shared entry budget.
        files = []
        for parts in sorted(artifacts):
            with _model_directory_at(root, parts[:-1], admitted, budget) as directory:
                digest = Audio._read_local_source(
                    Path(parts[-1]), model=True, model_budget=budget, dir_fd=directory
                )
                files.append(("/".join(parts), digest))
        # Reopen every admitted component before accepting any cache identity.
        for parts in admitted:
            with _model_directory_at(root, parts, admitted, budget):
                pass
        if _directory_generation(path.lstat()) != _directory_generation(info):
            raise RuntimeError("Local model directory changed during hashing.")
        budget.check()
        identity = hashlib.sha256(json.dumps(files).encode()).hexdigest()
        budget.check()
        return identity
    finally:
        os.close(root)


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
    validate_model: Callable[[], None] | None = None,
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
                if validate_model is not None:
                    validate_model()
                if validate_chunk is not None:
                    validate_chunk(chunk)
                if not target.exists():
                    raise RuntimeError(
                        f"Transcription backend did not produce {transcript_path}"
                    )
                load_whisper_transcript(target, name=transcript_name, cached=False)
        raw_transcripts.append(transcript_path)
    return raw_transcripts


def whisper_to_dote(input_data):
    """Convert the Whisper JSON to DOTe format."""

    validate_segments(input_data)
    output_data = {"lines": []}
    for item in input_data:
        start_ms = seconds_to_milliseconds(item["start"])
        end_ms = seconds_to_milliseconds(item["end"])
        line = {
            "startTime": format_dote_timecode(start_ms),
            "endTime": format_dote_timecode(end_ms),
            "speakerDesignation": "",
            "text": item["text"].strip(),
        }
        output_data["lines"].append(line)
    return output_data


def whisper_text_chunks_to_dote(raw_text_chunks: list[Path]) -> list[Path]:
    """Transform the raw Whisper text chunks to DOTe format."""
    paths, _ = _prepare_dote_chunks(raw_text_chunks)
    return paths


def _prepare_dote_chunks(
    raw_text_chunks: list[Path],
) -> tuple[list[Path], dict[Path, dict[str, str]]]:
    dote_paths = []
    pending_receipts = {}
    for chunk in raw_text_chunks:
        dote_path = chunk.with_suffix(".dote.json")
        dote_paths.append(dote_path)
        receipt_path = chunk.with_suffix(".dote.receipt.json")
        raw = _read_transcript(chunk, "Raw transcript")
        raw_digest = hashlib.sha256(raw).hexdigest()
        whisper_transcript = load_whisper_transcript(chunk, snapshot=raw)
        del raw
        try:
            cached = load_control_json(receipt_path, expected_type=dict)
        except FileNotFoundError:
            cached = None
        if (
            cached is not None
            and cached.get("raw_sha256") == raw_digest
            and dote_path.exists()
        ):
            dote = _read_transcript(dote_path, "DOTe transcript")
            if cached.get("dote_sha256") == hashlib.sha256(dote).hexdigest():
                load_dote(dote_path, snapshot=dote)
                del dote
                continue
            del dote
        print_progress(f"Converting {chunk.name} to DOTe format")
        dote_transcript = whisper_to_dote(whisper_transcript["segments"])
        payload = json.dumps(dote_transcript).encode("utf-8")
        durable_unlink(receipt_path)
        write_bytes_atomic(dote_path, payload)
        pending_receipts[receipt_path] = {
            "raw_sha256": raw_digest,
            "dote_sha256": hashlib.sha256(payload).hexdigest(),
        }
    return dote_paths, pending_receipts


# Bound both object overhead and all serialized content (including unknown fields).
COMBINED_MAX_LINES = 250_000
COMBINED_MAX_BYTES = 64 * 1024 * 1024


def _json_size(data: object) -> int:
    return sum(
        len(part.encode("utf-8")) for part in json.JSONEncoder().iterencode(data)
    )


def _check_combined_budget(lines: int, size: int) -> None:
    if lines > COMBINED_MAX_LINES or size > COMBINED_MAX_BYTES:
        raise ValueError("Combined transcript exceeds episode line/byte limit.")


def combine_dote_chunks(
    dote_chunks: list[Path], output_path: Path, chunk_durations: list[float]
) -> None:
    """
    Combine the DOTe chunks into a single DOTe file.

    Each chunk's timestamps are shifted by the summed audio durations of the
    chunks before it. Using the audio duration (and not the end of the last
    line) keeps trailing silence or music in a chunk from pulling every later
    timestamp early.

    Whisper pads the last window of a chunk to 30 seconds and can place cues in
    that padding. Cues before another chunk therefore end with their own audio;
    empty ones that start after it are dropped.
    """
    if len(dote_chunks) != len(chunk_durations):
        raise ValueError(
            f"Got {len(dote_chunks)} DOTe chunks but {len(chunk_durations)} chunk durations"
        )
    if not dote_chunks:
        raise ValueError("Require at least one DOTe chunk to combine.")
    durations = []
    for position, duration in enumerate(chunk_durations, 1):
        try:
            durations.append(exact_seconds(duration))
        except ValueError:
            raise ValueError(
                f"Invalid chunk duration at position {position}."
            ) from None
    if len(dote_chunks) == 1:
        [source_dote_file] = dote_chunks
        try:
            snapshot = read_regular_bounded(
                source_dote_file,
                limit=COMBINED_MAX_BYTES,
                description=f"Combined transcript ({source_dote_file.name})",
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from None
        load_dote(source_dote_file, snapshot=snapshot, max_lines=COMBINED_MAX_LINES)
        print_progress(f"Copying {source_dote_file} to {output_path}")
        write_bytes_atomic(output_path, snapshot)
        return None

    print_progress(f"Combining {len(dote_chunks)} DOTe chunks into {output_path}")

    combined_lines: list[dict] = []
    size = _json_size({"lines": []})
    _check_combined_budget(0, size)
    # Keep decimal durations exact; round only the cumulative boundary.
    offset = Fraction(0)

    for position, (filename, chunk_duration) in enumerate(
        zip(dote_chunks, durations), 1
    ):
        offset_ms = round(offset * 1000)
        if offset_ms > DOTE_MAX_MILLISECONDS:
            raise ValueError(
                f"DOTe chunk offset at position {position} exceeds {DOTE_MAX_MILLISECONDS} milliseconds."
            )
        boundary_ms = (
            round((offset + chunk_duration) * 1000)
            if position < len(dote_chunks)
            else None
        )
        cues = _iter_dote_file_cues(
            filename, max_lines=COMBINED_MAX_LINES - len(combined_lines)
        )
        for cue_position, (line, start_ms, end_ms) in enumerate(cues, 1):
            start_ms += offset_ms
            end_ms += offset_ms
            if boundary_ms is not None:
                if start_ms >= boundary_ms and not line["text"].strip():
                    continue
                start_ms = min(start_ms, boundary_ms)
                end_ms = min(end_ms, boundary_ms)
            new_line = dict(line)
            try:
                new_line["startTime"] = format_dote_timecode(start_ms)
                new_line["endTime"] = format_dote_timecode(end_ms)
            except ValueError as exc:
                raise ValueError(
                    f"{filename.name}: Invalid DOTe line {cue_position}: {exc}"
                ) from None
            size += _json_size(new_line) + (2 if combined_lines else 0)
            _check_combined_budget(len(combined_lines) + 1, size)
            combined_lines.append(new_line)

        # Only a following chunk uses this cumulative duration.
        offset += chunk_duration

    combined = {"lines": combined_lines}
    validate_dote(combined)
    # Avoid a second episode-sized joined string after admission.
    with atomic_output(output_path) as temporary:
        with temporary.open("x", encoding="utf-8") as target:
            for piece in json.JSONEncoder().iterencode(combined):
                write_complete(target.write, piece)


def _derived_exports(
    audio: Audio,
) -> tuple[tuple[Path, Callable[[tuple[_ExportCue, ...], Path], None]], ...]:
    return (
        (audio.output_path(".podlove.json"), _write_podlove),
        (audio.output_path(".webvtt"), _write_webvtt),
        (audio.output_path(".srt"), _write_srt),
        (audio.output_path(".txt"), _write_plaintext),
    )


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


def _generation_at(audio: Audio, directory: Path) -> Audio:
    generation = Audio(base_dir=audio.base_dir, url=audio.url, title=audio.title)
    generation.podcast_dir = directory
    generation.episode_chunks_dir = directory / "chunks"
    return generation


def _file_digest(path: Path, *, budget: TranscriptWorkBudget | None = None) -> str:
    budget = budget or TranscriptWorkBudget()
    digest = hashlib.sha256()
    for block in regular_file_blocks(path, budget=budget):
        digest.update(block)
    return digest.hexdigest()


PREPARED_AUDIO_MAX_BYTES = 64 * 1024**3
PREPARED_AUDIO_HASH_TIMEOUT_SECONDS = 3600.0


def _chunk_byte_provenance(audio: Audio, chunks: list[Path]) -> dict[str, str]:
    """Bind cached raw and derived transcripts to each admitted MP3's bytes."""
    deadline = monotonic() + PREPARED_AUDIO_HASH_TIMEOUT_SECONDS
    remaining = PREPARED_AUDIO_MAX_BYTES
    result = {}
    for chunk in chunks:
        source = chunk
        if chunk.is_symlink():
            if not audio._is_owned_short_chunk_link(chunk, chunk_count=len(chunks)):
                raise RuntimeError("Prepared chunk link is not owned resampled audio.")
            source = audio.resampled_episode_path
        digest = hashlib.sha256()
        with closing(regular_file_blocks(source)) as blocks:
            for block in blocks:
                if monotonic() >= deadline:
                    raise RuntimeError("Prepared audio hashing exceeded elapsed limit.")
                remaining -= len(block)
                if remaining < 0:
                    raise RuntimeError("Prepared audio hashing exceeded byte limit.")
                digest.update(block)
        if monotonic() >= deadline:
            raise RuntimeError("Prepared audio hashing exceeded elapsed limit.")
        result[chunk.name] = digest.hexdigest()
    return result


def _prepared_audio_digest(audio: Audio) -> str:
    """Bind recovery to the admitted MP3 inventory and any inference WAV caches."""
    deadline = monotonic() + PREPARED_AUDIO_HASH_TIMEOUT_SECONDS

    def check_time():
        if monotonic() >= deadline:
            raise RuntimeError("Prepared audio hashing exceeded elapsed limit.")

    chunks = audio._load_chunk_manifest()
    if chunks is None:
        raise RuntimeError("Recovery requires a valid prepared audio inventory.")
    chunk_set = set(chunks)
    resampled = audio.resampled_episode_path
    paths = [resampled, *chunks]
    for chunk in chunks:
        wav = chunk.with_suffix(".wav")
        if wav.exists() or wav.is_symlink():
            paths.append(wav)
    remaining = PREPARED_AUDIO_MAX_BYTES

    def hash_audio(
        path: Path, *, expected_generation: tuple[int, ...] | None = None
    ) -> str:
        nonlocal remaining
        digest = hashlib.sha256()
        with closing(
            regular_file_blocks(path, expected_generation=expected_generation)
        ) as blocks:
            for block in blocks:
                check_time()
                remaining -= len(block)
                if remaining < 0:
                    raise RuntimeError("Prepared audio hashing exceeded byte limit.")
                digest.update(block)
        check_time()
        return digest.hexdigest()

    check_time()
    resampled_generation = file_generation(resampled.lstat())
    resampled_digest = hash_audio(resampled, expected_generation=resampled_generation)
    inventory = hashlib.sha256()
    for path in paths:
        check_time()
        if path == resampled:
            digest = resampled_digest
        elif path in chunk_set and path.is_symlink():
            if not audio._is_owned_short_chunk_link(path, chunk_count=len(chunks)):
                raise RuntimeError("Recovery requires an owned short chunk link.")
            if file_generation(resampled.lstat()) != resampled_generation:
                raise RuntimeError(
                    "Prepared audio changed before short chunk digest reuse."
                )
            check_time()
            digest = resampled_digest
        else:
            digest = hash_audio(path)
        inventory.update(
            json.dumps(
                (path.relative_to(audio.podcast_dir).as_posix(), digest)
            ).encode()
        )
        inventory.update(b"\n")
    return inventory.hexdigest()


def _audio_generation(audio: Audio) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in ("source.json", "chunks/chunks.json"):
        path = audio.podcast_dir / name
        try:
            load_control_json(path)
        except FileNotFoundError:
            result[name] = None
        else:
            result[name] = _file_digest(path)
    result["prepared_audio_sha256"] = _prepared_audio_digest(audio)
    return result


def _generation_digest(
    audio: Audio,
    *,
    budget: TranscriptWorkBudget | None = None,
    known: list[Path] | None = None,
) -> str:
    # Hash the derived allowlisted inventory as well as its bytes: missing chunks
    # or exports cannot silently disappear from a restored generation.
    budget = budget or TranscriptWorkBudget()
    files = [*_transcript_files(audio, budget=budget), audio.cache_metadata_path]
    if known is not None:
        files = [path for path in files if path in known]
    inventory = [
        (
            path.relative_to(audio.podcast_dir).as_posix(),
            _file_digest(path, budget=budget),
        )
        for path in files
    ]
    return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()


def restore_last_success(url: str) -> dict[str, Path]:
    """Restore an admitted backup locally, with no source preparation or backend."""
    audio = Audio(base_dir=settings.transcript_dir, url=url)
    with _episode_lock(audio):
        budget = TranscriptWorkBudget()
        recovery = _generation_at(audio, audio.podcast_dir / RECOVERY_DIRECTORY)
        displaced = audio.podcast_dir / DISPLACED_DIRECTORY
        if displaced.is_dir() and not os.path.lexists(recovery.podcast_dir):
            # An earlier restore stopped between the renames of its last step.
            os.replace(displaced, recovery.podcast_dir)
            sync_directory(audio.podcast_dir)
        if recovery.podcast_dir.is_symlink() or not recovery.podcast_dir.is_dir():
            raise RuntimeError("No admitted last-success recovery generation.")
        if recovery.episode_chunks_dir.is_symlink():
            raise RuntimeError("Recovery chunks must not be a symlink.")
        manifest = load_control_json(recovery.podcast_dir / "recovery.json")
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"version", "audio", "inventory_sha256"}
            or type(manifest["version"]) is not int
            or manifest["version"] != 2
            or manifest["audio"] != _audio_generation(audio)
            or manifest["inventory_sha256"]
            != _generation_digest(recovery, budget=budget)
        ):
            raise RuntimeError(
                "Incomplete recovery generation or changed prepared audio."
            )
        # Own the copied bytes before schema validation/publication. Reopening the
        # recovery paths after their digest check can otherwise read a new generation.
        with tempfile.TemporaryDirectory(
            prefix=".replacement-", dir=audio.podcast_dir
        ) as directory:
            snapshot = _generation_at(audio, Path(directory))
            _mark_stage(audio, snapshot.podcast_dir)
            for path in [
                *_transcript_files(recovery, budget=budget),
                recovery.cache_metadata_path,
            ]:
                copy_file_atomic(
                    path,
                    snapshot.podcast_dir / path.relative_to(recovery.podcast_dir),
                    budget=budget,
                )
            if (
                _generation_digest(snapshot, budget=budget)
                != manifest["inventory_sha256"]
            ):
                raise RuntimeError("Recovery generation changed while copying.")
            metadata = load_control_json(snapshot.cache_metadata_path)
            if not isinstance(metadata, dict) or not isinstance(
                metadata.get("backend"), str
            ):
                raise RuntimeError("Invalid recovery cache metadata.")
            budget.check()
            cues = _load_export_cues(snapshot.output_path(".dote.json"))
            snapshot_files = _transcript_files(snapshot, budget=budget)
            for path in snapshot_files:
                budget.check()
                if path.parent == snapshot.episode_chunks_dir:
                    if path.name.endswith(".dote.json"):
                        load_dote(path)
                    elif path.name.endswith(".dote.receipt.json"):
                        load_control_json(path, expected_type=dict)
                    elif path.name.endswith(".whisper-cpp.json"):
                        WhisperCpp.read_native_transcript(path)
                    else:
                        load_whisper_transcript(path)
            # Legacy backups can contain readable derivatives from a different
            # generation, or lack later formats such as SRT. Publish all formats
            # from the same admitted DOTe cues.
            for path, write in _derived_exports(snapshot):
                budget.check()
                write(cues, path)
            budget.check()
            # Publish the validated inventory plus every export written above,
            # including ones the backup lacked; never rescan the staging.
            snapshot_files += [
                path
                for path, _ in _derived_exports(snapshot)
                if path not in snapshot_files
            ]
            restored = _generation_digest(
                snapshot,
                budget=budget,
                known=[*snapshot_files, snapshot.cache_metadata_path],
            )
            _keep_current_transcripts(
                audio,
                displaced,
                manifest["audio"],
                same={restored, manifest["inventory_sha256"]},
                budget=budget,
            )
            if manifest["audio"] != _audio_generation(audio):
                raise RuntimeError("Changed prepared audio during recovery.")
            # Keep recovery untouched, even if a later copy/fsync fails.
            _publish_transcripts(
                audio,
                snapshot,
                new_files=snapshot_files,
                old_files=_transcript_files(audio, budget=budget),
                budget=budget,
            )
        if displaced.is_dir():
            try:
                (displaced / "recovery.json").lstat()
            except FileNotFoundError:
                _set_recovery_aside(displaced)
                return _transcript_paths(audio)
            # The restored transcripts are public now, so the ones they replaced
            # take over the recovery copy. Restoring again switches back.
            if restored == manifest["inventory_sha256"]:
                _remove_recovery(audio, recovery.podcast_dir)
            else:
                # Exports are derived again, so the old copy can hold hand edits.
                _set_recovery_aside(recovery.podcast_dir)
            os.replace(displaced, recovery.podcast_dir)
            sync_directory(audio.podcast_dir)
        return _transcript_paths(audio)


RECOVERY_DIRECTORY = ".previous-transcripts"
# Holds the transcripts a restore replaces until they become the recovery copy.
DISPLACED_DIRECTORY = ".displaced-transcripts"


def _set_recovery_aside(path: Path) -> None:
    """Keep a transcript copy under a name that no command removes."""
    os.replace(path, path.with_name(f"{RECOVERY_DIRECTORY}-{uuid.uuid4().hex[:8]}"))
    sync_directory(path.parent)


def _is_missing(path: Path) -> bool:
    """Whether ``path`` is known to be absent; a failing check does not say so."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


def _keep_current_transcripts(
    audio: Audio,
    displaced: Path,
    audio_generation: dict[str, str | None],
    *,
    same: set[str],
    budget: TranscriptWorkBudget,
) -> None:
    """Copy the transcripts a restore is about to replace, or refuse to go on.

    Without ``cache.json`` they are the rest of an interrupted publication. Their
    content is not judged: a read error must never pass for a damaged file.
    """
    if _is_missing(audio.cache_metadata_path):
        return
    directory_generation = _chunk_directory_generation(audio)
    expected = _transcript_files(audio, budget=budget)
    files = [path for path in expected if not _is_missing(path)]
    complete = files == expected
    if complete and _generation_digest(audio, budget=budget) in same:
        return
    if not _is_missing(displaced):
        _set_recovery_aside(displaced)
    _back_up_transcripts(
        audio,
        audio_generation,
        displaced,
        files=files,
        directory_generation=directory_generation,
        budget=budget,
        restorable=complete,
    )


def _remove_recovery(audio: Audio, recovery: Path) -> None:
    with tempfile.TemporaryDirectory(
        prefix=".backup-", dir=audio.podcast_dir, ignore_cleanup_errors=True
    ) as directory:
        _mark_stage(audio, Path(directory))
        os.replace(recovery, Path(directory) / "retired")


STAGING_PREFIXES = (".replacement-", ".backup-")
STAGE_MANIFEST = ".stage-owner.json"


def _stage_manifest(audio: Audio, name: str, info: os.stat_result) -> dict:
    return {
        "version": 1,
        "episode": audio.cache_key,
        "name": name,
        "device": info.st_dev,
        "inode": info.st_ino,
    }


def _mark_stage(audio: Audio, path: Path) -> None:
    write_text_atomic(
        path / STAGE_MANIFEST,
        json.dumps(_stage_manifest(audio, path.name, path.stat())),
    )


def _unfinished_replacement(stage: int) -> dict | None:
    """Settings of an opened replacement stage, or None without finished chunks.

    Errors other than a missing file are raised: they do not prove absence.
    """
    try:
        # Chunks are transcribed in order, so the first one is there if any is.
        for name, is_type in (
            ("chunks", stat.S_ISDIR),
            ("chunks/chunk_000.json", stat.S_ISREG),
        ):
            if not is_type(os.stat(name, dir_fd=stage, follow_symlinks=False).st_mode):
                return None
        return load_control_json(Path("cache.json"), dir_fd=stage, expected_type=dict)
    except FileNotFoundError:
        return None


def _remove_abandoned_staging(
    audio: Audio, *, metadata: dict | None = None, published: dict | None = None
) -> Path | None:
    """Reclaim only admitted stages, with all deletion anchored to their descriptor.

    Replacements with finished chunks of the audio in ``metadata`` stay until
    their settings are ``published``. Return the one that matches ``metadata``.
    """
    resumable = None
    if not shutil.rmtree.avoids_symlink_attacks:
        return None  # Keep ambiguous stages on platforms without fd-based deletion.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = os.open(audio.podcast_dir, flags)
    except FileNotFoundError:
        return None
    try:
        with os.scandir(parent) as entries:
            names = [
                entry.name
                for entry in entries
                if entry.name.startswith(STAGING_PREFIXES)
            ]
        for name in names:
            try:
                descriptor = os.open(name, flags, dir_fd=parent)
            except OSError:
                continue
            try:
                info = os.fstat(descriptor)
                expected = _stage_manifest(audio, name, info)
                try:
                    manifest = load_control_json(
                        Path(STAGE_MANIFEST), dir_fd=descriptor
                    )
                except (OSError, ValueError, RuntimeError):
                    continue
                if manifest != expected or any(
                    type(manifest[key]) is not type(value)
                    for key, value in expected.items()
                ):
                    continue
                named = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if not os.path.samestat(info, named):
                    continue
                if metadata is not None and name.startswith(".replacement-"):
                    try:
                        unfinished = _unfinished_replacement(descriptor)
                    except (OSError, RuntimeError):
                        continue  # Never delete finished chunks on a read error.
                    if (
                        unfinished is not None
                        and unfinished != published
                        and unfinished.get("chunk_sha256") == metadata["chunk_sha256"]
                    ):
                        if unfinished == metadata:
                            resumable = audio.podcast_dir / name
                        continue
                # Even an exchange after this check cannot redirect traversal:
                # child deletion uses the verified opened stage, never its path.
                with os.scandir(descriptor) as entries:
                    children = list(entries)
                for child in children:
                    if child.is_dir(follow_symlinks=False):
                        shutil.rmtree(child.name, dir_fd=descriptor)
                    else:
                        os.unlink(child.name, dir_fd=descriptor)
                named = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(info, named):
                    os.rmdir(name, dir_fd=parent)
                    os.fsync(parent)
            except FileNotFoundError:
                continue  # An exchanged/missing name is never repaired.
            finally:
                os.close(descriptor)
    finally:
        os.close(parent)
    return resumable


def _load_combined_cues(audio: Audio) -> tuple[_ExportCue, ...]:
    try:
        return _load_export_cues(
            audio.output_path(".dote.json"), max_lines=COMBINED_MAX_LINES
        )
    except ValueError as exc:
        raise ValueError(
            f"{exc} Correct or remove the cached combined DOTe and rerun."
        ) from None


def _restore_missing_exports(audio: Audio) -> None:
    """Derive deleted exports again, so that the rest of their generation is kept.

    Only a missing DOTe leaves them missing. Any other problem stops the run, as
    with unchanged settings, instead of giving up the generation. Exports that
    older versions did not write yet are not needed.
    """
    missing = [
        (path, write)
        for path, write in _derived_exports(audio)
        if not path.name.endswith(LATER_TRANSCRIPT_OUTPUT_SUFFIXES)
        and _is_missing(path)
    ]
    if not missing:
        return
    try:
        cues = _load_combined_cues(audio)
    except FileNotFoundError:
        return
    for path, write in missing:
        write(cues, path)


def _current_generation_readable(audio: Audio) -> bool:
    """Whether the published generation can be kept until its replacement is ready."""
    budget = TranscriptWorkBudget()
    try:
        load_dote(audio.output_path(".dote.json"))
        for path in [
            *_transcript_files(audio, budget=budget),
            audio.cache_metadata_path,
        ]:
            for _ in regular_file_blocks(path, budget=budget):
                pass
    except (OSError, ValueError):
        return False
    return True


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
    provenance = _chunk_byte_provenance(audio, audio_chunks)
    if (
        isinstance(cached, dict)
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
        if _chunk_byte_provenance(audio, chunks) != expected:
            raise RuntimeError(
                "Prepared chunk bytes changed during transcription; retry."
            )

    # Now that the audio and settings are known, finished chunks of an earlier
    # replacement can be told apart from leftovers.
    stage = _remove_abandoned_staging(audio, metadata=metadata, published=cached)
    preserve_current = False
    if isinstance(cached, dict) and cached != metadata:
        _restore_missing_exports(audio)
        if all(
            audio.output_path(suffix).is_file()
            for suffix in TRANSCRIPT_OUTPUT_SUFFIXES
            if suffix not in LATER_TRANSCRIPT_OUTPUT_SUFFIXES
        ):
            try:
                preserve_current = _current_generation_readable(audio)
            except TranscriptWorkBudgetError as exc:
                raise TranscriptWorkBudgetError(
                    f"{exc} Readability check refused; previous transcripts were preserved."
                ) from None

    # Without complete current transcripts, an unfinished replacement still goes
    # on in its stage, e.g. after its publication was interrupted.
    if preserve_current or stage is not None:
        # Bind the recovery copy to the prepared audio before inference, so an
        # unhashable inventory fails fast instead of after every replacement.
        audio_generation = _audio_generation(audio)
        # Do all inference and export work without touching the current generation.
        with _replacement_stage(audio, stage) as directory:
            staged = _generation_at(audio, directory)
            private_mkdir(staged.episode_chunks_dir)
            _keep_only_raw_chunks(staged, audio_chunks)
            staged_chunks = []
            for chunk in audio_chunks:
                link = staged.episode_chunks_dir / chunk.name
                link.unlink(missing_ok=True)
                link.symlink_to(chunk.resolve())
                staged_chunks.append(link)
            _transcribe_prepared(
                staged,
                backend,
                staged_chunks,
                chunk_durations,
                metadata,
                validate_audio=validate_audio,
            )
            if preserve_current:
                _promote_transcripts(audio, staged, audio_generation)
            else:
                budget = TranscriptWorkBudget()
                _publish_transcripts(
                    audio,
                    staged,
                    new_files=_transcript_files(staged, budget=budget, complete=True),
                    old_files=_transcript_files(audio, budget=budget),
                    budget=budget,
                )
        return _transcript_paths(audio)
    return _transcribe_prepared(
        audio,
        backend,
        audio_chunks,
        chunk_durations,
        metadata,
        validate_audio=validate_audio,
    )


@contextmanager
def _replacement_stage(audio: Audio, stage: Path | None) -> Iterator[Path]:
    """Yield a private stage and keep it on failure once it has finished chunks."""
    if stage is None:
        stage = Path(tempfile.mkdtemp(prefix=".replacement-", dir=audio.podcast_dir))
    try:
        _mark_stage(audio, stage)
        yield stage
    except BaseException:
        # Finished chunks cost computing time or money. Only a platform that can
        # reclaim stages later keeps them.
        if not shutil.rmtree.avoids_symlink_attacks or _is_missing(
            stage / "chunks" / "chunk_000.json"
        ):
            shutil.rmtree(stage, ignore_errors=True)
        raise
    # Everything is published. The next run reclaims what cannot be removed now.
    shutil.rmtree(stage, ignore_errors=True)


def _keep_only_raw_chunks(staged: Audio, audio_chunks: list[Path]) -> None:
    """Reuse only backend results of an earlier attempt and derive the rest again."""
    raw = {
        f"{chunk.stem}{suffix}"
        for chunk in audio_chunks
        for suffix in (".json", ".whisper-cpp.json")
    }
    for path in staged.episode_chunks_dir.iterdir():
        if GENERATED_TRANSCRIPT_RE.fullmatch(path.name) and path.name not in raw:
            path.unlink()


def _transcript_paths(audio: Audio) -> dict[str, Path]:
    return {
        TRANSCRIPT_OUTPUT_LABELS[suffix]: audio.output_path(suffix)
        for suffix in TRANSCRIPT_OUTPUT_SUFFIXES
    }


def _transcript_files(
    audio: Audio,
    *,
    budget: TranscriptWorkBudget | None = None,
    complete: bool = False,
) -> list[Path]:
    """Allowlisted transcript inventory of a generation.

    ``complete`` is for generations this run wrote: they must contain every
    export. Without it, a prior generation may lack later exports such as SRT.
    """
    budget = budget or TranscriptWorkBudget()
    chunks = []
    try:
        with os.scandir(audio.episode_chunks_dir) as entries:
            for entry in entries:
                budget.admit_entry()  # Even irrelevant entries cost directory work.
                if GENERATED_TRANSCRIPT_RE.fullmatch(entry.name):
                    chunks.append(audio.episode_chunks_dir / entry.name)
    except FileNotFoundError:
        pass
    budget.check()
    outputs = []
    for suffix in TRANSCRIPT_OUTPUT_SUFFIXES:
        path = audio.output_path(suffix)
        # Generations cached or backed up before a later export existed stay
        # admitted without it. Once present, it is part of the inventory, so
        # it cannot silently disappear from a backup either.
        if (
            not complete
            and suffix in LATER_TRANSCRIPT_OUTPUT_SUFFIXES
            and _is_missing(path)
        ):
            continue
        outputs.append(path)
    return outputs + sorted(chunks)


def _chunk_directory_generation(audio: Audio) -> tuple[int, ...] | None:
    try:
        return file_generation(audio.episode_chunks_dir.stat())
    except FileNotFoundError:
        return None


def _transcript_file_generation(
    path: Path, budget: TranscriptWorkBudget
) -> tuple[int, ...]:
    budget.check()
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError("Transcript backup requires a regular file.")
    return file_generation(info)


def _promote_transcripts(
    audio: Audio, staged: Audio, audio_generation: dict[str, str | None]
) -> None:
    if _audio_generation(audio) != audio_generation:
        raise RuntimeError("Prepared audio changed during transcription; retry.")
    # Admit both inventories before replacing either recovery or public metadata.
    budget = TranscriptWorkBudget()
    old_generation = _chunk_directory_generation(audio)
    new_generation = _chunk_directory_generation(staged)
    old_files = _transcript_files(audio, budget=budget)
    new_files = _transcript_files(staged, budget=budget, complete=True)
    staged_generations = {
        path: _transcript_file_generation(path, budget)
        for path in [*new_files, staged.cache_metadata_path]
    }

    def check_staged_generations() -> None:
        if new_generation != _chunk_directory_generation(staged):
            raise RuntimeError("Transcript inventory changed during backup; retry.")
        for path, generation in staged_generations.items():
            if _transcript_file_generation(path, budget) != generation:
                raise RuntimeError(
                    "Staged transcript source changed during backup; retry."
                )

    # Keep a durable recovery copy before touching any currently published file.
    _back_up_transcripts(
        audio,
        audio_generation,
        audio.podcast_dir / RECOVERY_DIRECTORY,
        files=old_files,
        directory_generation=old_generation,
        budget=budget,
        check=check_staged_generations,
    )
    check_staged_generations()
    _publish_transcripts(
        audio,
        staged,
        new_files=new_files,
        old_files=old_files,
        budget=budget,
        expected_generations=staged_generations,
    )


def _back_up_transcripts(
    audio: Audio,
    audio_generation: dict[str, str | None],
    recovery: Path,
    *,
    files: list[Path],
    directory_generation: tuple[int, ...] | None,
    budget: TranscriptWorkBudget,
    check: Callable[[], None] = lambda: None,
    restorable: bool = True,
) -> None:
    """Replace ``recovery`` with a durable copy of the published transcripts.

    An incomplete copy is not ``restorable`` and gets no ``recovery.json``.

    ``directory_generation`` is the chunk directory's from before ``files`` was
    listed, so a transcript added since then is noticed.
    """
    old_file_generations = {
        path: _transcript_file_generation(path, budget)
        for path in [*files, audio.cache_metadata_path]
    }
    with tempfile.TemporaryDirectory(
        prefix=".backup-", dir=audio.podcast_dir
    ) as directory:
        backup = Path(directory)
        _mark_stage(audio, backup)
        for path, generation in old_file_generations.items():
            target = backup / path.relative_to(audio.podcast_dir)
            copy_file_atomic(
                path, target, budget=budget, expected_generation=generation
            )
        backup_audio = _generation_at(audio, backup)
        if restorable:
            digest = _generation_digest(backup_audio, budget=budget)
            write_text_atomic(
                backup / "recovery.json",
                json.dumps(
                    {
                        "version": 2,
                        "audio": audio_generation,
                        "inventory_sha256": digest,
                    }
                ),
            )
        sync_directory(backup)
        budget.check()
        # The lock covers cooperating writers. Detect external edits to both
        # the published files and the inventory before committing recovery.
        for path, generation in old_file_generations.items():
            if _transcript_file_generation(path, budget) != generation:
                raise RuntimeError("Transcript source changed during backup; retry.")
        if directory_generation != _chunk_directory_generation(audio):
            raise RuntimeError("Transcript inventory changed during backup; retry.")
        check()
        budget.check()
        if recovery.exists():
            shutil.rmtree(recovery)
        os.replace(backup, recovery)
        sync_directory(audio.podcast_dir)


def _publish_transcripts(
    audio: Audio,
    staged: Audio,
    *,
    new_files: list[Path],
    old_files: list[Path],
    budget: TranscriptWorkBudget,
    expected_generations: dict[Path, tuple[int, ...]] | None = None,
) -> None:
    # Metadata is the completion claim: a partial multi-file promotion must never
    # make either old or mixed bytes reusable as the replacement generation.
    budget.check()
    durable_unlink(audio.cache_metadata_path)
    targets = {
        audio.podcast_dir / path.relative_to(staged.podcast_dir) for path in new_files
    }
    generations = expected_generations or {}
    for path in new_files:
        target = audio.podcast_dir / path.relative_to(staged.podcast_dir)
        copy_file_atomic(
            path, target, budget=budget, expected_generation=generations.get(path)
        )
    for stale in old_files:
        budget.check()
        if stale not in targets:
            durable_unlink(stale)
    copy_file_atomic(
        staged.cache_metadata_path,
        audio.cache_metadata_path,
        budget=budget,
        expected_generation=generations.get(staged.cache_metadata_path),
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
    dote_chunks, pending_receipts = _prepare_dote_chunks(text_chunks)
    dote_path = audio.output_path(".dote.json")
    if pending_receipts or not dote_path.exists():
        combine_dote_chunks(dote_chunks, dote_path, chunk_durations)
    cues = None
    for path, write in _derived_exports(audio):
        if not pending_receipts and path.exists():
            continue
        if cues is None:
            cues = _load_combined_cues(audio)
        write(cues, path)
    # A failed or interrupted export leaves a missing receipt, so the next
    # run refreshes all formats even if the new DOTe was already written.
    for path, receipt in pending_receipts.items():
        write_text_atomic(path, json.dumps(receipt))
    return _transcript_paths(audio)
