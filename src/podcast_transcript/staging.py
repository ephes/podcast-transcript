"""Private work directories inside an episode: ownership, resumption and removal."""

import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .audio import GENERATED_TRANSCRIPT_RE, Audio
from .directories import private_mkdir
from .episode_paths import is_missing
from .json_input import load_control_json
from .safe_io import write_text_atomic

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


def mark_stage(audio: Audio, path: Path) -> None:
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


def remove_abandoned_staging(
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


@contextmanager
def replacement_stage(audio: Audio, stage: Path | None) -> Iterator[Path]:
    """Yield a private stage and keep it on failure once it has finished chunks."""
    if stage is None:
        stage = Path(tempfile.mkdtemp(prefix=".replacement-", dir=audio.podcast_dir))
    try:
        mark_stage(audio, stage)
        yield stage
    except BaseException:
        # Finished chunks cost computing time or money. Only a platform that can
        # reclaim stages later keeps them.
        if not shutil.rmtree.avoids_symlink_attacks or is_missing(
            stage / "chunks" / "chunk_000.json"
        ):
            shutil.rmtree(stage, ignore_errors=True)
        raise
    # Everything is published. The next run reclaims what cannot be removed now.
    shutil.rmtree(stage, ignore_errors=True)


def prepare_replacement(staged: Audio, audio_chunks: list[Path]) -> list[Path]:
    """Link the prepared audio into a stage and return its chunks.

    Only backend results of an earlier attempt are reused; the rest is derived again.
    """
    private_mkdir(staged.episode_chunks_dir)
    raw = {
        f"{chunk.stem}{suffix}"
        for chunk in audio_chunks
        for suffix in (".json", ".whisper-cpp.json")
    }
    for path in staged.episode_chunks_dir.iterdir():
        if GENERATED_TRANSCRIPT_RE.fullmatch(path.name) and path.name not in raw:
            path.unlink()
    links = []
    for chunk in audio_chunks:
        link = staged.episode_chunks_dir / chunk.name
        link.unlink(missing_ok=True)
        link.symlink_to(chunk.resolve())
        links.append(link)
    return links
