"""Published transcript generations of an episode: inventory, recovery, publication."""

import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path

from .audio import GENERATED_TRANSCRIPT_RE, Audio
from .backends import WhisperCpp
from .dote_assembly import load_combined_cues
from .dote_export import (
    _ExportCue,
    _load_export_cues,
    _write_plaintext,
    _write_podlove,
    _write_srt,
    _write_webvtt,
)
from .episode_paths import (
    LATER_TRANSCRIPT_OUTPUT_SUFFIXES,
    RECOVERY_DIRECTORY,
    TRANSCRIPT_OUTPUT_LABELS,
    TRANSCRIPT_OUTPUT_SUFFIXES,
    is_missing,
)
from .input_admission import file_generation
from .json_input import load_control_json
from .prepared_audio import prepared_audio_generation
from .safe_io import (
    TranscriptWorkBudget,
    TranscriptWorkBudgetError,
    copy_file_atomic,
    durable_unlink,
    regular_file_blocks,
    regular_file_digest,
    sync_directory,
    write_text_atomic,
)
from .staging import mark_stage
from .transcript_validation import load_dote, load_whisper_transcript

RECOVERY_MANIFEST = "recovery.json"
# Holds the transcripts a restore replaces until they become the recovery copy.
DISPLACED_DIRECTORY = ".displaced-transcripts"


def transcript_paths(audio: Audio) -> dict[str, Path]:
    return {
        TRANSCRIPT_OUTPUT_LABELS[suffix]: audio.output_path(suffix)
        for suffix in TRANSCRIPT_OUTPUT_SUFFIXES
    }


def transcript_files(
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
            and is_missing(path)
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


def promote_transcripts(
    audio: Audio, staged: Audio, audio_generation: dict[str, str | None]
) -> None:
    if prepared_audio_generation(audio) != audio_generation:
        raise RuntimeError("Prepared audio changed during transcription; retry.")
    # Admit both inventories before replacing either recovery or public metadata.
    budget = TranscriptWorkBudget()
    old_generation = _chunk_directory_generation(audio)
    new_generation = _chunk_directory_generation(staged)
    old_files = transcript_files(audio, budget=budget)
    new_files = transcript_files(staged, budget=budget, complete=True)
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
    publish_transcripts(
        audio,
        staged,
        new_files=new_files,
        old_files=old_files,
        budget=budget,
        expected_generations=staged_generations,
    )


def publish_unfinished_replacement(audio: Audio, staged: Audio) -> None:
    """Publish a finished stage where no current generation is worth a backup."""
    budget = TranscriptWorkBudget()
    publish_transcripts(
        audio,
        staged,
        new_files=transcript_files(staged, budget=budget, complete=True),
        old_files=transcript_files(audio, budget=budget),
        budget=budget,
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
        mark_stage(audio, backup)
        for path, generation in old_file_generations.items():
            target = backup / path.relative_to(audio.podcast_dir)
            copy_file_atomic(
                path, target, budget=budget, expected_generation=generation
            )
        backup_audio = audio.stored_in(backup)
        if restorable:
            digest = generation_digest(backup_audio, budget=budget)
            write_text_atomic(
                backup / RECOVERY_MANIFEST,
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


def publish_transcripts(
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


def generation_digest(
    audio: Audio,
    *,
    budget: TranscriptWorkBudget | None = None,
    known: list[Path] | None = None,
) -> str:
    # Hash the derived allowlisted inventory as well as its bytes: missing chunks
    # or exports cannot silently disappear from a restored generation.
    budget = budget or TranscriptWorkBudget()
    files = [*transcript_files(audio, budget=budget), audio.cache_metadata_path]
    if known is not None:
        files = [path for path in files if path in known]
    inventory = [
        (
            path.relative_to(audio.podcast_dir).as_posix(),
            regular_file_digest(path, budget=budget),
        )
        for path in files
    ]
    return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()


def derived_exports(
    audio: Audio,
) -> tuple[tuple[Path, Callable[[tuple[_ExportCue, ...], Path], None]], ...]:
    return (
        (audio.output_path(".podlove.json"), _write_podlove),
        (audio.output_path(".webvtt"), _write_webvtt),
        (audio.output_path(".srt"), _write_srt),
        (audio.output_path(".txt"), _write_plaintext),
    )


def _restore_missing_exports(audio: Audio) -> None:
    """Derive deleted exports again, so that the rest of their generation is kept.

    Only a missing DOTe leaves them missing. Any other problem stops the run, as
    with unchanged settings, instead of giving up the generation. Exports that
    older versions did not write yet are not needed.
    """
    missing = [
        (path, write)
        for path, write in derived_exports(audio)
        if not path.name.endswith(LATER_TRANSCRIPT_OUTPUT_SUFFIXES) and is_missing(path)
    ]
    if not missing:
        return
    try:
        cues = load_combined_cues(audio.output_path(".dote.json"))
    except FileNotFoundError:
        return
    for path, write in missing:
        write(cues, path)


def can_keep_current_generation(audio: Audio) -> bool:
    """Whether the published generation can stay until its replacement is ready.

    Missing exports are derived again first. A read error of the budget is raised:
    it does not prove that the generation is damaged.
    """
    _restore_missing_exports(audio)
    if not all(
        audio.output_path(suffix).is_file()
        for suffix in TRANSCRIPT_OUTPUT_SUFFIXES
        if suffix not in LATER_TRANSCRIPT_OUTPUT_SUFFIXES
    ):
        return False
    budget = TranscriptWorkBudget()
    try:
        load_dote(audio.output_path(".dote.json"))
        for path in [
            *transcript_files(audio, budget=budget),
            audio.cache_metadata_path,
        ]:
            for _ in regular_file_blocks(path, budget=budget):
                pass
    except TranscriptWorkBudgetError as exc:
        raise TranscriptWorkBudgetError(
            f"{exc} Readability check refused; previous transcripts were preserved."
        ) from None
    except (OSError, ValueError):
        return False
    return True


def restore_previous_generation(audio: Audio) -> dict[str, Path]:
    """Restore an admitted backup locally, with no source preparation or backend."""
    budget = TranscriptWorkBudget()
    displaced = audio.podcast_dir / DISPLACED_DIRECTORY
    recovery, manifest = _admit_recovery(audio, displaced, budget)
    # Own the copied bytes before schema validation/publication. Reopening the
    # recovery paths after their digest check can otherwise read a new generation.
    with tempfile.TemporaryDirectory(
        prefix=".replacement-", dir=audio.podcast_dir
    ) as directory:
        snapshot = audio.stored_in(Path(directory))
        mark_stage(audio, snapshot.podcast_dir)
        _copy_recovery(recovery, snapshot, manifest["inventory_sha256"], budget)
        files = _validate_and_export_snapshot(snapshot, budget)
        restored = generation_digest(
            snapshot, budget=budget, known=[*files, snapshot.cache_metadata_path]
        )
        _keep_current_transcripts(
            audio,
            displaced,
            manifest["audio"],
            same={restored, manifest["inventory_sha256"]},
            budget=budget,
        )
        if manifest["audio"] != prepared_audio_generation(audio):
            raise RuntimeError("Changed prepared audio during recovery.")
        # Keep recovery untouched, even if a later copy/fsync fails.
        publish_transcripts(
            audio,
            snapshot,
            new_files=files,
            old_files=transcript_files(audio, budget=budget),
            budget=budget,
        )
    if displaced.is_dir():
        _replace_recovery(
            audio,
            recovery.podcast_dir,
            displaced,
            recovery_is_public=restored == manifest["inventory_sha256"],
        )
    return transcript_paths(audio)


def _admit_recovery(
    audio: Audio, displaced: Path, budget: TranscriptWorkBudget
) -> tuple[Audio, dict]:
    """Return the recovery copy and its manifest if both fit the prepared audio."""
    recovery = audio.stored_in(audio.podcast_dir / RECOVERY_DIRECTORY)
    if displaced.is_dir() and not os.path.lexists(recovery.podcast_dir):
        # An earlier restore stopped between the renames of its last step.
        os.replace(displaced, recovery.podcast_dir)
        sync_directory(audio.podcast_dir)
    if recovery.podcast_dir.is_symlink() or not recovery.podcast_dir.is_dir():
        raise RuntimeError(
            "There are no previous transcripts to restore for this source."
        )
    if recovery.episode_chunks_dir.is_symlink():
        raise RuntimeError("Recovery chunks must not be a symlink.")
    manifest = load_control_json(recovery.podcast_dir / RECOVERY_MANIFEST)
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"version", "audio", "inventory_sha256"}
        or type(manifest["version"]) is not int
        or manifest["version"] != 2
        or manifest["audio"] != prepared_audio_generation(audio)
        or manifest["inventory_sha256"] != generation_digest(recovery, budget=budget)
    ):
        raise RuntimeError("Incomplete recovery generation or changed prepared audio.")
    return recovery, manifest


def _copy_recovery(
    recovery: Audio, snapshot: Audio, digest: str, budget: TranscriptWorkBudget
) -> None:
    for path in [
        *transcript_files(recovery, budget=budget),
        recovery.cache_metadata_path,
    ]:
        copy_file_atomic(
            path,
            snapshot.podcast_dir / path.relative_to(recovery.podcast_dir),
            budget=budget,
        )
    if generation_digest(snapshot, budget=budget) != digest:
        raise RuntimeError("Recovery generation changed while copying.")


def _validate_and_export_snapshot(
    snapshot: Audio, budget: TranscriptWorkBudget
) -> list[Path]:
    """Validate the copied files, write all exports and return what to publish."""
    metadata = load_control_json(snapshot.cache_metadata_path)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("backend"), str):
        raise RuntimeError("Invalid recovery cache metadata.")
    budget.check()
    cues = _load_export_cues(snapshot.output_path(".dote.json"))
    files = transcript_files(snapshot, budget=budget)
    for path in files:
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
    exports = derived_exports(snapshot)
    for path, write in exports:
        budget.check()
        write(cues, path)
    budget.check()
    # Publish the validated inventory plus every export written above,
    # including ones the backup lacked; never rescan the staging.
    return files + [path for path, _ in exports if path not in files]


def _replace_recovery(
    audio: Audio, recovery: Path, displaced: Path, *, recovery_is_public: bool
) -> None:
    """Let the transcripts a restore replaced take over as the recovery copy.

    Restoring again then switches back. An incomplete copy has no manifest and
    cannot be restored, so it is only set aside.
    """
    try:
        (displaced / RECOVERY_MANIFEST).lstat()
    except FileNotFoundError:
        _set_recovery_aside(displaced)
        return
    if recovery_is_public:
        _remove_recovery(audio, recovery)
    else:
        # Exports are derived again, so the old copy can hold hand edits.
        _set_recovery_aside(recovery)
    os.replace(displaced, recovery)
    sync_directory(audio.podcast_dir)


def _set_recovery_aside(path: Path) -> None:
    """Keep a transcript copy under a name that no command removes."""
    os.replace(path, path.with_name(f"{RECOVERY_DIRECTORY}-{uuid.uuid4().hex[:8]}"))
    sync_directory(path.parent)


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
    if is_missing(audio.cache_metadata_path):
        return
    directory_generation = _chunk_directory_generation(audio)
    expected = transcript_files(audio, budget=budget)
    files = [path for path in expected if not is_missing(path)]
    complete = files == expected
    if complete and generation_digest(audio, budget=budget) in same:
        return
    if not is_missing(displaced):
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
        mark_stage(audio, Path(directory))
        os.replace(recovery, Path(directory) / "retired")
