"""Synthetic local admission and durable completion publication regressions."""

import errno
import hashlib
import json
import os
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from podcast_transcript import audio, directories, safe_io
from podcast_transcript.config import settings
from podcast_transcript.json_input import load_control_json


@pytest.mark.parametrize("operation", ["hash", "copy"])
def test_local_byte_budget_preserves_completed_files(tmp_path, monkeypatch, operation):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"too-large")
    store = audio.Audio(base_dir=tmp_path / "cache", url=str(source))
    store.podcast_dir.mkdir(parents=True)
    store.source_metadata_path.write_text('{"sha256":"previous"}')
    previous = store.output_path(".txt")
    previous.write_text("previous transcript")
    monkeypatch.setattr(
        audio,
        "resample_audio",
        lambda *args: pytest.fail("admission reached media work"),
    )
    monkeypatch.setattr(settings, "transcript_source_max_bytes", 4)
    with pytest.raises(RuntimeError, match="TRANSCRIPT_SOURCE_MAX_BYTES"):
        if operation == "hash":
            store.prepare_audio_for_transcription()
        else:
            store.make_sure_audio_file_exists()
    assert previous.read_text() == "previous transcript"
    assert store.source_metadata_path.read_text() == '{"sha256":"previous"}'
    assert not store.episode_path.exists()


@pytest.mark.parametrize("limit", [True, 4.5, 4.0, b"4"])
def test_invalid_source_byte_limit_is_refused_before_open(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(settings, "transcript_source_max_bytes", limit)
    with pytest.raises(ValueError, match="TRANSCRIPT_SOURCE_MAX_BYTES"):
        audio.Audio._content_fingerprint(tmp_path / "missing.mp3")


@pytest.mark.parametrize("limit", [4, " +4 "])
def test_source_byte_limit_accepts_exact_number_of_bytes(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(settings, "transcript_source_max_bytes", limit)
    source = tmp_path / "source.mp3"
    source.write_bytes(b"abcd")
    assert (
        audio.Audio._content_fingerprint(source) == hashlib.sha256(b"abcd").hexdigest()
    )

    source.write_bytes(b"abcde")
    with pytest.raises(RuntimeError, match="TRANSCRIPT_SOURCE_MAX_BYTES"):
        audio.Audio._content_fingerprint(source)


def test_local_descriptor_refuses_special_file_before_read(tmp_path, monkeypatch):
    source = tmp_path / "synthetic-special"
    source.write_bytes(b"unused")
    real_fstat = os.fstat
    opened = []
    real_open = os.open

    def open_file(path, flags, *args, **kwargs):
        if Path(path) == source:
            opened.append(flags)
        return real_open(path, flags, *args, **kwargs)

    def fstat(fd):
        info = real_fstat(fd)
        return os.stat_result((stat.S_IFIFO | 0o600, *tuple(info)[1:]))

    monkeypatch.setattr(os, "open", open_file)
    monkeypatch.setattr(os, "fstat", fstat)
    with pytest.raises(RuntimeError, match="regular file"):
        audio.Audio._content_fingerprint(source)
    assert opened and opened[0] & getattr(os, "O_NONBLOCK", 0) == getattr(
        os, "O_NONBLOCK", 0
    )


def test_growing_local_descriptor_is_bounded(tmp_path, monkeypatch):
    source = tmp_path / "growing.mp3"
    source.write_bytes(b"abc")
    monkeypatch.setattr(settings, "transcript_source_max_bytes", 5)
    real_read = os.read
    reads = []

    def growing(fd, size):
        block = real_read(fd, min(size, 3))
        reads.append(len(block))
        with source.open("ab") as file:
            file.write(b"abc")
        assert len(reads) < 5, "unbounded source reader"
        return block

    monkeypatch.setattr(os, "read", growing)
    with pytest.raises(RuntimeError, match="TRANSCRIPT_SOURCE_MAX_BYTES"):
        audio.Audio._content_fingerprint(source)
    assert reads == [3, 3]


def test_local_elapsed_budget_checked_during_hash(tmp_path, monkeypatch):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"abc")
    monkeypatch.setattr(settings, "transcript_source_total_timeout", 1)
    ticks = iter([0, 0, 2, 2, 2])
    monkeypatch.setattr(audio, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="TRANSCRIPT_SOURCE_TOTAL_TIMEOUT"):
        audio.Audio._content_fingerprint(source)


def test_local_copy_uses_admitted_descriptor(tmp_path, monkeypatch):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"admitted")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"replacement")
    store = audio.Audio(base_dir=tmp_path / "cache", url=str(source))
    real_open = os.open
    swapped = []

    def open_file(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if Path(path) == source:
            os.replace(replacement, source)
            swapped.append(True)
        return fd

    monkeypatch.setattr(os, "open", open_file)
    store.make_sure_audio_file_exists()
    assert swapped
    assert store.episode_path.read_bytes() == b"admitted"


def record_publication(monkeypatch):
    events = []
    real_sync, real_replace = os.fsync, os.replace

    def sync(fd):
        events.append(
            ("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file", None)
        )
        return real_sync(fd)

    def replace(source, target):
        events.append(("replace", Path(target).name))
        return real_replace(source, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_atomic_output_publishes_near_limit_media_name(tmp_path):
    target = tmp_path / ("a" * 250 + ".mp3")
    with safe_io.atomic_output(target) as stage:
        assert stage.suffix == ".mp3"
        assert stage.parent.parent == target.parent
        stage.write_bytes(b"synthetic audio")

    assert target.read_bytes() == b"synthetic audio"
    assert not stage.parent.exists()


@pytest.mark.parametrize("fail_ancestor_sync", [False, True])
def test_atomic_output_syncs_new_ancestor_entries(
    tmp_path, monkeypatch, fail_ancestor_sync
):
    target = tmp_path / "new" / "nested" / "result.json"
    real_open, real_sync = os.open, os.fsync
    paths = {}
    directory_syncs = []

    def open_file(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        paths[fd] = Path(path)
        return fd

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            path = paths[fd]
            directory_syncs.append(path)
            if fail_ancestor_sync and path == tmp_path and len(directory_syncs) == 1:
                raise OSError(errno.EIO, "synthetic ancestor sync failure")
        real_sync(fd)

    monkeypatch.setattr(os, "open", open_file)
    monkeypatch.setattr(os, "fsync", sync)
    if fail_ancestor_sync:
        with pytest.raises(OSError, match="Durability is uncertain") as raised:
            safe_io.write_text_atomic(target, "complete")
        assert str(tmp_path) in str(raised.value)
        assert not isinstance(raised.value, safe_io.PublicationUncertainError)
        assert not target.exists()
        assert directory_syncs == [tmp_path]
        directory_syncs.clear()
        fail_ancestor_sync = False

    with safe_io.atomic_output(target) as stage:
        assert directory_syncs == [tmp_path, target.parent.parent]
        stage.write_text("complete")
    assert target.read_text() == "complete"
    assert directory_syncs == [
        tmp_path,
        target.parent.parent,
        target.parent,
        stage.parent,
    ]


def test_concurrent_output_checks_parent_before_publishing(tmp_path, monkeypatch):
    directory = tmp_path / "transcripts"
    first = directory / "first.txt"
    second = directory / "second.txt"
    mkdir = Path.mkdir
    sync_directory = directories.sync_directory
    sync_error = OSError(errno.EIO, "synthetic parent sync failure")

    def fail_parent_sync(path):
        if path == tmp_path:
            raise sync_error
        sync_directory(path)

    def mkdir_then_publish(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        if path == directory:
            # Run the second writer while the first is still inside mkdir.
            with pytest.raises(OSError, match="Durability is uncertain") as raised:
                safe_io.write_text_atomic(second, "second writer")
            assert raised.value.__cause__ is sync_error
            assert not second.exists()

    monkeypatch.setattr(Path, "mkdir", mkdir_then_publish)
    monkeypatch.setattr(directories, "sync_directory", fail_parent_sync)
    with pytest.raises(OSError, match="Durability is uncertain") as raised:
        safe_io.write_text_atomic(first, "first writer")
    assert raised.value.__cause__ is sync_error
    assert not first.exists()


def test_output_retry_checks_parent_of_retained_directory(tmp_path, monkeypatch):
    directory = tmp_path / "transcripts"
    previous = directory / "previous.txt"
    target = directory / "result.txt"
    sync_directory = directories.sync_directory
    sync_error = OSError(errno.EIO, "synthetic parent sync failure")

    def fail_parent_sync(path):
        if path == tmp_path:
            if not previous.exists():
                previous.write_text("previous")
            raise sync_error
        sync_directory(path)

    with monkeypatch.context() as patch:
        patch.setattr(directories, "sync_directory", fail_parent_sync)
        for _ in range(2):
            with pytest.raises(OSError, match="Durability is uncertain") as raised:
                safe_io.write_text_atomic(target, "complete")
            assert raised.value.__cause__ is sync_error
            assert previous.read_text() == "previous"
            assert not target.exists()

    safe_io.write_text_atomic(target, "complete")
    assert target.read_text() == "complete"


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a non-root POSIX user to make a directory unreadable",
)
def test_existing_output_directory_requires_readable_parent(tmp_path):
    parent = tmp_path / "parent"
    directory = parent / "transcripts"
    directory.mkdir(parents=True)
    target = directory / "result.txt"
    parent.chmod(0o311)
    try:
        with pytest.raises(OSError, match="Durability is uncertain") as raised:
            safe_io.write_text_atomic(target, "complete")
        assert isinstance(raised.value.__cause__, PermissionError)
        assert directory.is_dir()
        assert not target.exists()
    finally:
        parent.chmod(0o700)
    safe_io.write_text_atomic(target, "complete")
    assert target.read_text() == "complete"


@pytest.mark.parametrize("platform", ["posix", "nt"])
def test_atomic_output_syncs_data_then_rename_then_directory(
    tmp_path, monkeypatch, platform
):
    events = record_publication(monkeypatch)
    record_sync, record_replace = os.fsync, os.replace
    synced_descriptor = None

    def sync(descriptor):
        nonlocal synced_descriptor
        if stat.S_ISREG(os.fstat(descriptor).st_mode):
            synced_descriptor = descriptor
        record_sync(descriptor)

    def replace(source, target):
        assert synced_descriptor is not None
        if platform == "nt":
            with pytest.raises(OSError) as raised:
                os.fstat(synced_descriptor)
            assert raised.value.errno == errno.EBADF
        else:
            assert os.fstat(synced_descriptor).st_ino == source.lstat().st_ino
        record_replace(source, target)

    platform_os = SimpleNamespace(
        **{**vars(os), "name": platform, "fsync": sync, "replace": replace}
    )
    monkeypatch.setattr(safe_io, "os", platform_os)
    safe_io.write_text_atomic(tmp_path / "result.json", "complete")
    assert events[:4] == [
        ("directory", None),
        ("file", None),
        ("replace", "result.json"),
        ("directory", None),
    ]


@pytest.mark.parametrize("change", ["replace", "rewrite", "unlink"])
@pytest.mark.skipif(
    os.name == "nt", reason="Fault mutates a file opened without delete sharing"
)
def test_atomic_output_refuses_stage_changed_after_sync(tmp_path, monkeypatch, change):
    target = tmp_path / "result.json"
    target.write_bytes(b"previous")
    real_sync = os.fsync
    synced = []

    def sync_then_change(descriptor):
        real_sync(descriptor)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return
        synced.append(descriptor)
        if change == "replace":
            replacement = stage.with_name("different.json")
            replacement.write_bytes(b"changed")
            replacement.replace(stage)
        elif change == "rewrite":
            stage.write_bytes(b"changed size")
        else:
            stage.unlink()

    monkeypatch.setattr(os, "fsync", sync_then_change)
    with pytest.raises(RuntimeError, match="Staged output changed before publication"):
        with safe_io.atomic_output(target) as stage:
            stage.write_bytes(b"replacement")
    assert len(synced) == 1
    assert target.read_bytes() == b"previous"
    assert not stage.parent.exists()


@pytest.mark.parametrize(
    ("writer", "data"),
    [
        (safe_io.write_text_atomic, "replacement"),
        (safe_io.write_bytes_atomic, b"replacement"),
    ],
)
def test_atomic_writer_closes_descriptor_when_stream_construction_fails(
    tmp_path, monkeypatch, writer, data
):
    target = tmp_path / "transcript.json"
    target.write_bytes(b"previous")
    error = OSError("synthetic stream construction failure")
    descriptors = []

    def fail_adoption(fd, *args, **kwargs):
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        descriptors.append(fd)
        raise error

    monkeypatch.setattr(os, "fdopen", fail_adoption)
    with pytest.raises(OSError) as raised:
        writer(target, data)

    [descriptor] = descriptors
    try:
        os.fstat(descriptor)
    except OSError as exc:
        assert exc.errno == errno.EBADF
    else:
        os.close(descriptor)
        pytest.fail("staged output descriptor leaked")
    assert raised.value is error
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".output-*"))


@pytest.mark.parametrize(
    ("writer", "data"),
    [
        (safe_io.write_text_atomic, '{"cue":"replacement"}'),
        (safe_io.write_bytes_atomic, b'{"cue":"replacement"}'),
    ],
)
def test_atomic_writer_refuses_short_write(tmp_path, monkeypatch, writer, data):
    target = tmp_path / "transcript.json"
    previous = b'{"cue":"previous"}'
    target.write_bytes(previous)
    real_fdopen = os.fdopen

    @contextmanager
    def short_fdopen(fd, mode, **kwargs):
        with real_fdopen(fd, mode, **kwargs) as stream:
            yield SimpleNamespace(write=lambda payload: stream.write(payload[:-1]))

    monkeypatch.setattr(os, "fdopen", short_fdopen)
    with pytest.raises(OSError, match="Incomplete output write"):
        writer(target, data)

    assert target.read_bytes() == previous
    assert not list(tmp_path.glob(".output-*"))


def test_atomic_text_writer_round_trips_utf8_receipt(tmp_path, monkeypatch):
    target = tmp_path / "chunk_000.dote.receipt.json"
    receipt = {"label": "café 日本語"}
    text = json.dumps(receipt, ensure_ascii=False)
    real_fdopen = os.fdopen

    def fdopen_with_ascii_default(fd, mode, *, encoding="ascii", **kwargs):
        return real_fdopen(fd, mode, encoding=encoding, **kwargs)

    monkeypatch.setattr(os, "fdopen", fdopen_with_ascii_default)
    safe_io.write_text_atomic(target, text)

    assert target.read_bytes() == text.encode("utf-8")
    assert load_control_json(target, expected_type=dict) == receipt


@pytest.mark.parametrize("exhaust_budget", [True, False])
def test_atomic_copy_output_close_failure_preserves_destination(
    tmp_path, monkeypatch, caplog, exhaust_budget
):
    source, target = tmp_path / "source.json", tmp_path / "target.json"
    source.write_bytes(b"replacement")
    target.write_bytes(b"previous")
    budget = safe_io.TranscriptWorkBudget()
    if exhaust_budget:
        budget.remaining = 1
    output_descriptor = None
    close_attempts = 0
    open_descriptor, close_descriptor = os.open, os.close
    close_error = OSError(errno.EIO, "synthetic output close failure")

    def remember_output(path, flags, *args, **kwargs):
        nonlocal output_descriptor
        descriptor = open_descriptor(path, flags, *args, **kwargs)
        if flags & os.O_EXCL:
            output_descriptor = descriptor
        return descriptor

    def fail_output_close(descriptor):
        nonlocal output_descriptor, close_attempts
        close_descriptor(descriptor)
        if descriptor == output_descriptor:
            output_descriptor = None
            close_attempts += 1
            raise close_error

    monkeypatch.setattr(os, "open", remember_output)
    monkeypatch.setattr(os, "close", fail_output_close)
    if exhaust_budget:
        with pytest.raises(RuntimeError, match="Transcript work exceeded byte limit"):
            safe_io.copy_file_atomic(source, target, budget=budget)
        assert "Could not close the staged transcript output descriptor" in caplog.text
    else:
        with pytest.raises(OSError) as raised:
            safe_io.copy_file_atomic(source, target, budget=budget)
        assert raised.value is close_error

    assert close_attempts == 1
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".output-*"))


@pytest.mark.parametrize("exhaust_budget", [True, False])
def test_atomic_copy_input_close_failure_preserves_destination(
    tmp_path, monkeypatch, caplog, exhaust_budget
):
    source, target = tmp_path / "source.json", tmp_path / "target.json"
    source.write_bytes(b"replacement")
    target.write_bytes(b"previous")
    budget = safe_io.TranscriptWorkBudget()
    if exhaust_budget:
        budget.remaining = 1
    input_descriptor = None
    close_attempts = 0
    open_descriptor, close_descriptor = os.open, os.close
    close_error = OSError(errno.EIO, "synthetic input close failure")

    def remember_input(path, flags, *args, **kwargs):
        nonlocal input_descriptor
        descriptor = open_descriptor(path, flags, *args, **kwargs)
        if path == source:
            input_descriptor = descriptor
        return descriptor

    def fail_input_close(descriptor):
        nonlocal close_attempts
        if descriptor == input_descriptor:
            close_attempts += 1
            close_descriptor(descriptor)
            raise close_error
        close_descriptor(descriptor)

    monkeypatch.setattr(os, "open", remember_input)
    monkeypatch.setattr(os, "close", fail_input_close)
    if exhaust_budget:
        with pytest.raises(RuntimeError, match="Transcript work exceeded byte limit"):
            safe_io.copy_file_atomic(source, target, budget=budget)
        assert "Could not close the transcript input descriptor" in caplog.text
    else:
        with pytest.raises(OSError) as raised:
            safe_io.copy_file_atomic(source, target, budget=budget)
        assert raised.value is close_error

    assert close_attempts == 1
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".output-*"))


def test_atomic_output_reports_visible_output_after_directory_sync_failure(
    tmp_path, monkeypatch
):
    target = tmp_path / "result.json"
    target.write_bytes(b"previous")
    original_error = OSError("synthetic directory sync failure")
    real_sync = safe_io.sync_directory
    syncs = []

    def sync_directory(path):
        syncs.append(path)
        if path == failed_directory:
            raise original_error
        real_sync(path)

    monkeypatch.setattr(safe_io, "sync_directory", sync_directory)
    with pytest.raises(safe_io.PublicationUncertainError) as raised:
        with safe_io.atomic_output(target) as stage:
            failed_directory = target.parent
            stage.write_bytes(b"replacement")

    assert target.read_bytes() == b"replacement"
    assert not stage.parent.exists()
    assert syncs == [target.parent]
    error = raised.value
    assert "Durability is uncertain" in str(error)
    assert error.target == target
    assert error.directory == failed_directory
    assert error.__cause__ is original_error


@pytest.mark.parametrize("private_stage", [False, True], ids=["sibling", "atomic"])
def test_stage_sync_failure_keeps_committed_output(
    tmp_path, monkeypatch, caplog, private_stage
):
    destination = tmp_path / "destination"
    destination.mkdir()
    target = destination / "result.json"
    target.write_bytes(b"previous")
    real_sync = safe_io.sync_directory
    syncs = []

    def sync_directory(path):
        syncs.append(path)
        if path == stage.parent:
            raise OSError("synthetic stage sync failure")
        real_sync(path)

    monkeypatch.setattr(safe_io, "sync_directory", sync_directory)
    if private_stage:
        with safe_io.atomic_output(target) as stage:
            stage.write_bytes(b"replacement")
    else:
        staging = tmp_path / "staging"
        staging.mkdir()
        stage = staging / "staged.json"
        stage.write_bytes(b"replacement")
        safe_io.durable_replace(stage, target)

    assert syncs == [destination, stage.parent]
    assert target.read_bytes() == b"replacement"
    assert not stage.exists()
    assert f"Output is durable at {target}" in caplog.text
    assert f"Retirement of staged file {stage} is uncertain" in caplog.text


@pytest.mark.parametrize(
    "sync_error",
    [OSError(errno.EIO, "synthetic fsync failure"), KeyboardInterrupt(), None],
    ids=["fsync-failed", "fsync-interrupted", "fsync-succeeded"],
)
def test_published_output_when_directory_close_fails(
    tmp_path, monkeypatch, caplog, sync_error
):
    target = tmp_path / "result.json"
    descriptor = -17
    events = []

    def open_directory(path, flags):
        return descriptor if path == target.parent else os.open(path, flags)

    def sync(fd):
        if fd != descriptor:
            return os.fsync(fd)
        events.append("fsync")
        if sync_error is not None:
            raise sync_error

    def close(fd):
        if fd != descriptor:
            return os.close(fd)
        events.append("close")
        raise OSError(errno.EIO, "synthetic close failure")

    monkeypatch.setattr(
        directories,
        "os",
        SimpleNamespace(
            **{**vars(os), "open": open_directory, "fsync": sync, "close": close}
        ),
    )
    if isinstance(sync_error, OSError):
        with pytest.raises(safe_io.PublicationUncertainError) as raised:
            safe_io.write_text_atomic(target, "complete")
        assert raised.value.directory == target.parent
        assert raised.value.__cause__ is sync_error
    elif isinstance(sync_error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt) as raised:
            safe_io.write_text_atomic(target, "complete")
        assert raised.value is sync_error
    else:
        safe_io.write_text_atomic(target, "complete")
        assert "Could not close the synced directory descriptor" in caplog.text
        assert str(target.parent) in caplog.text

    assert target.read_text() == "complete"
    assert events == ["fsync", "close"]


@pytest.mark.parametrize("phase", ["file", "directory", "replace"])
def test_publication_failure_does_not_publish_completion(tmp_path, monkeypatch, phase):
    store = audio.Audio(base_dir=tmp_path, url="https://example.test/episode.mp3")
    store.episode_chunks_dir.mkdir(parents=True)
    store.resampled_episode_path.write_bytes(b"audio")
    monkeypatch.setattr(audio, "get_audio_duration", lambda path: 1)
    real_sync, real_replace = os.fsync, os.replace
    faults = []

    def sync(fd):
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if phase == kind:
            faults.append(kind)
            raise OSError("synthetic sync failure")
        return real_sync(fd)

    def replace(source, target):
        if phase == "replace":
            faults.append(phase)
            raise OSError("synthetic replace failure")
        return real_replace(source, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError) as raised:
        store.split_into_chunks()
    error = raised.value
    if phase == "directory":
        # The absent manifest is retired first; its directory sync fails.
        assert isinstance(error, safe_io.RetirementUncertainError)
        assert error.already_absent
        assert error.target == store.chunks_manifest_path
        error = error.__cause__
    assert "synthetic" in str(error)
    assert faults
    assert not store.chunks_manifest_path.exists()
    assert store._load_chunk_manifest() is None
    assert store.resampled_episode_path.read_bytes() == b"audio"


def test_source_completion_follows_durable_audio_and_chunk_marker(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"synthetic")
    store = audio.Audio(base_dir=tmp_path / "cache", url=str(source))
    monkeypatch.setattr(audio, "resample_audio", shutil.copyfile)
    monkeypatch.setattr(audio, "get_audio_duration", lambda path: 1)
    events = record_publication(monkeypatch)
    root = tmp_path.stat()
    record_sync = os.fsync

    def sync(fd):
        record_sync(fd)
        if os.path.samestat(os.fstat(fd), root):
            events.append(("cache ancestor", None))

    monkeypatch.setattr(os, "fsync", sync)
    store.prepare_audio_for_transcription()
    assert events[:2] == [("directory", None), ("cache ancestor", None)]
    replacements = [
        (i, name) for i, (kind, name) in enumerate(events) if kind == "replace"
    ]
    assert replacements[-1][1] == "source.json"
    last_chunks = max(i for i, name in replacements if name == "chunks.json")
    assert any(
        kind == "directory" for kind, _ in events[last_chunks + 1 : replacements[-1][0]]
    )
    assert events[-1][0] == "directory"
    assert json.loads(store.source_metadata_path.read_text()) == {
        "sha256": hashlib.sha256(b"synthetic").hexdigest()
    }


def test_source_retirement_sync_blocks_promotion_until_retry_passes(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"original")
    store = audio.Audio(base_dir=tmp_path / "cache", url=str(source))
    monkeypatch.setattr(audio, "resample_audio", shutil.copyfile)
    monkeypatch.setattr(audio, "get_audio_duration", lambda path: 1)
    store.prepare_audio_for_transcription()
    source.write_bytes(b"replacement")

    marker = store.source_metadata_path
    real_sync = safe_io.sync_directory
    sync_error = OSError(errno.EIO, "synthetic retirement sync failure")
    fail = True
    barrier_passed = False

    def sync_directory(path):
        nonlocal barrier_passed
        if path == marker.parent and not barrier_passed:
            assert not marker.exists()
            assert store.episode_path.read_bytes() == b"original"
            if fail:
                raise sync_error
            real_sync(path)
            barrier_passed = True
        else:
            real_sync(path)

    monkeypatch.setattr(safe_io, "sync_directory", sync_directory)
    with pytest.raises(OSError, match="File was retired") as raised:
        store.prepare_audio_for_transcription()

    error = raised.value
    assert isinstance(error, safe_io.RetirementUncertainError)
    assert error.target == marker
    assert error.directory == marker.parent
    assert error.__cause__ is sync_error

    with pytest.raises(OSError, match="File was already absent") as retry:
        store.prepare_audio_for_transcription()
    assert isinstance(retry.value, safe_io.RetirementUncertainError)
    assert retry.value.already_absent
    assert retry.value.target == marker
    assert retry.value.directory == marker.parent
    assert retry.value.__cause__ is sync_error
    assert store.episode_path.read_bytes() == b"original"
    assert not marker.exists()

    fail = False
    chunks = store.prepare_audio_for_transcription()
    assert barrier_passed
    assert chunks[0].read_bytes() == b"replacement"
    assert json.loads(marker.read_text()) == {
        "sha256": hashlib.sha256(b"replacement").hexdigest()
    }


def test_invalid_chunk_manifest_retirement_retries_before_removing_chunks(
    tmp_path, monkeypatch
):
    store = audio.Audio(base_dir=tmp_path, url="https://example.test/episode.mp3")
    store.episode_chunks_dir.mkdir(parents=True)
    store.resampled_episode_path.write_bytes(b"audio")
    stale = store.episode_chunks_dir / "chunk_001.mp3"
    stale.write_bytes(b"stale")
    marker = store.chunks_manifest_path
    marker.write_text('["chunk_001.mp3"]')
    monkeypatch.setattr(audio, "get_audio_duration", lambda path: 1)
    real_sync = safe_io.sync_directory

    def fail_sync(path):
        if path == marker.parent:
            raise OSError(errno.EIO, "synthetic retirement sync failure")
        real_sync(path)

    with monkeypatch.context() as patch:
        patch.setattr(safe_io, "sync_directory", fail_sync)
        for _ in range(2):
            with pytest.raises(OSError):
                store.split_into_chunks()
            assert not marker.exists()
            assert stale.read_bytes() == b"stale"

    assert store.split_into_chunks()[0].read_bytes() == b"audio"
    assert not stale.exists()
