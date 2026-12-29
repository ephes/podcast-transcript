"""Replacement failures and promotion interruption retain a recoverable generation."""

import json
import os

import pytest

from podcast_transcript import (
    audio,
    backends,
    dote_assembly,
    dote_export,
    generations,
    safe_io,
    single_track,
    staging,
)
from single_track_test import RecordingBackend

STAGES = staging.STAGING_PREFIXES


@pytest.mark.parametrize("change", ["prompt", "model", "backend"])
@pytest.mark.parametrize("failure", ["inference", "invalid", "interrupt", "export"])
def test_replacement_failure_leaves_previous_generation_current(
    episode, monkeypatch, change, failure
):
    store, previous = episode
    cls = (
        type("OtherBackend", (RecordingBackend,), {})
        if change == "backend"
        else RecordingBackend
    )
    replacement = cls("new" if change == "model" else "old", "new transcript")
    if change == "prompt":
        replacement.prompt = "new synthetic prompt"
    original = replacement.transcribe
    calls = []

    def infer(chunk, target):
        assert json.loads(store.cache_metadata_path.read_text())["model"] == "old"
        calls.append(chunk.name)
        original(chunk, target)
        if len(calls) == 2:
            if failure == "inference":
                raise RuntimeError("synthetic failure")
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "invalid":
                target.write_text('{"segments":false}')

    monkeypatch.setattr(replacement, "transcribe", infer)
    export = generations._write_webvtt
    if failure == "export":
        monkeypatch.setattr(
            generations,
            "_write_webvtt",
            lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic export failure")),
        )
    with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt)):
        single_track.transcribe(store.url, replacement)
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )
    # Only the finished chunks wait for a retry.
    [stage] = store.podcast_dir.glob(".replacement-*")
    assert (stage / "chunks" / "chunk_000.json").is_file()
    assert (stage / "chunks" / "chunk_001.json").exists() == (failure == "export")
    # Returning to the previous backend uses the unchanged complete generation.
    old = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, old)
    assert old.calls == []
    monkeypatch.setattr(generations, "_write_webvtt", export)
    monkeypatch.setattr(replacement, "transcribe", original)
    paths = single_track.transcribe(store.url, replacement)
    assert paths["plain text"].read_text() == "new transcript\nnew transcript"
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    recorded = json.loads(store.cache_metadata_path.read_text())
    assert recorded.pop("chunk_sha256")
    assert recorded == single_track.backend_cache_metadata(replacement)
    replacement.calls.clear()
    single_track.transcribe(store.url, replacement)
    assert replacement.calls == []


def test_interrupted_promotion_keeps_recovery_and_retry_does_not_mix(
    episode, monkeypatch
):
    store, previous = episode
    replacement = RecordingBackend("new", "new transcript")
    # Fail after one root export is replaced, before the new cache marker.
    write = generations.copy_file_atomic
    promoted = []

    def fail(source, path, **kwargs):
        if path.parent == store.podcast_dir and path.suffix != ".json":
            promoted.append(path)
            if len(promoted) == 2:
                raise OSError("synthetic interrupted promotion")
        return write(source, path, **kwargs)

    monkeypatch.setattr(generations, "copy_file_atomic", fail)
    with pytest.raises(OSError):
        single_track.transcribe(store.url, replacement)
    assert not store.cache_metadata_path.exists()
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    monkeypatch.setattr(generations, "copy_file_atomic", write)
    paths = single_track.transcribe(store.url, replacement)
    assert paths["plain text"].read_text() == "new transcript\nnew transcript"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    assert json.loads(store.cache_metadata_path.read_text())["model"] == "new"


def test_promotion_and_recovery_copy_exact_bytes(episode):
    store, previous = episode
    # Lone CR, CRLF and non-UTF-8 bytes must survive both copies unchanged.
    odd = b"old\rline\r\nmore\xff\n"
    text_path = store.output_path(".txt")
    text_path.write_bytes(odd)
    previous[text_path.relative_to(store.podcast_dir)] = odd
    replacement = RecordingBackend("new", "new\r\ntranscript")
    paths = single_track.transcribe(store.url, replacement)
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    staged_text = b"new\r\ntranscript\nnew\r\ntranscript"
    assert paths["plain text"].read_bytes() == staged_text


@pytest.mark.parametrize("damage", ["invalid-json", "not-utf8", "bad-shape"])
def test_unreadable_current_generation_is_replaced_in_place(episode, damage):
    store, _ = episode
    dote = store.output_path(".dote.json")
    dote.write_bytes(
        {"invalid-json": b"{", "not-utf8": b"\xff\xfe", "bad-shape": b'{"lines":1}'}[
            damage
        ]
    )
    replacement = RecordingBackend("new", "new transcript")
    paths = single_track.transcribe(store.url, replacement)
    assert paths["plain text"].read_text() == "new transcript\nnew transcript"
    assert json.loads(store.cache_metadata_path.read_text())["model"] == "new"
    assert not (store.podcast_dir / ".previous-transcripts").exists()


def test_abandoned_staging_is_removed_under_the_episode_lock(episode):
    store, _ = episode
    for name in (".replacement-killed", ".backup-killed"):
        (store.podcast_dir / name / "chunks").mkdir(parents=True)
        staging.mark_stage(store, store.podcast_dir / name)
        (store.podcast_dir / name / "chunks" / "chunk_000.wav").write_bytes(b"x")
    keep = store.podcast_dir / ".previous-transcripts"
    keep.mkdir()
    old = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, old)
    assert old.calls == []
    assert not list(store.podcast_dir.glob(".replacement-*"))
    assert not list(store.podcast_dir.glob(".backup-*"))
    assert keep.is_dir()


def test_generation_copies_stream_large_binary_export(episode, monkeypatch):
    from pathlib import Path

    store, _ = episode
    content = b"line\r\n\xff" * (1024 * 1024)
    store.output_path(".txt").write_bytes(content)
    read_bytes = Path.read_bytes
    reads = []
    original_read = os.read

    def bounded_read(fd, size):
        assert 0 < size <= 1024 * 1024
        reads.append(size)
        return original_read(fd, size)

    def forbid_eager_read(path):
        raise AssertionError(f"Whole-file binary read: {path.name}")

    monkeypatch.setattr(Path, "read_bytes", forbid_eager_read)
    monkeypatch.setattr(os, "read", bounded_read)
    single_track.transcribe(store.url, RecordingBackend("new", "replacement"))
    assert reads
    assert (
        read_bytes(
            store.podcast_dir / ".previous-transcripts" / store.output_path(".txt").name
        )
        == content
    )


@pytest.mark.parametrize("failure", ["read", "write"])
def test_failed_stream_copy_preserves_destination(tmp_path, monkeypatch, failure):
    from podcast_transcript import safe_io

    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"synthetic\r\n\xff" * 200000)
    target.write_bytes(b"previous recovery")
    original = os.read if failure == "read" else os.write
    calls = 0

    def fail(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic stream failure")
        return original(*args)

    monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="synthetic stream failure"):
        safe_io.copy_file_atomic(source, target)
    assert target.read_bytes() == b"previous recovery"
    assert not list(tmp_path.glob(".output-*"))


def test_killed_promotion_restores_last_success_without_backend(
    episode, monkeypatch, capsys
):
    import signal
    import subprocess
    import sys
    import podcast_transcript

    store, previous = episode
    script = """
import os, signal, sys, json
from pathlib import Path
from podcast_transcript import audio, generations, single_track
from podcast_transcript.backends import TranscriptionBackend
single_track.settings.transcript_dir = Path(sys.argv[1])
single_track.Audio.prepare_audio_for_transcription = lambda self: sorted(self.episode_chunks_dir.glob("chunk_*.mp3"))
audio.get_audio_duration = lambda _: 1.0006
class Replacement(TranscriptionBackend):
    model_name = "new"
    def transcribe(self, chunk, target):
        target.write_text(json.dumps({"segments": [{"start": 0, "end": 1, "text": "new"}]}))
copy = generations.copy_file_atomic
def kill(source, target, **kwargs):
    copy(source, target, **kwargs)
    if target.parent.name == sys.argv[2] and target.name.endswith(".dote.json"):
        os.kill(os.getpid(), signal.SIGKILL)
generations.copy_file_atomic = kill
single_track.transcribe(sys.argv[3], Replacement())
"""
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(store.base_dir),
            store.podcast_dir.name,
            store.url,
        ],
        capture_output=True,
        timeout=20,
    )
    assert process.returncode == -signal.SIGKILL, process.stderr
    assert not store.cache_metadata_path.exists()
    assert (
        store.output_path(".dote.json").read_bytes()
        != previous[store.output_path(".dote.json").relative_to(store.podcast_dir)]
    )

    restart_script = """
import sys
from pathlib import Path
import podcast_transcript
from podcast_transcript import single_track
single_track.settings.transcript_dir = Path(sys.argv[1])
def unavailable(*args):
    raise AssertionError("Backend and source preparation are unavailable")
for name in ("whisper_cpp_from_settings_and_args", "mlx_from_settings", "groq_from_settings", "voxhelm_from_settings"):
    setattr(podcast_transcript, name, unavailable)
single_track.Audio.prepare_audio_for_transcription = unavailable
sys.argv = ["transcribe", "--restore-last-success", sys.argv[2]]
podcast_transcript.transcribe_cli()
"""
    restarted = subprocess.run(
        [sys.executable, "-c", restart_script, str(store.base_dir), store.url],
        capture_output=True,
        timeout=20,
    )
    assert restarted.returncode == 0, restarted.stdout + restarted.stderr
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )

    # Repeating restore is safe and still does not construct a backend.
    def unavailable(*args):
        raise AssertionError("Restore must not construct a backend or prepare audio")

    monkeypatch.setattr(
        podcast_transcript, "whisper_cpp_from_settings_and_args", unavailable
    )
    monkeypatch.setattr(audio.Audio, "prepare_audio_for_transcription", unavailable)
    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--restore-last-success", store.url]
    )
    with pytest.raises(SystemExit) as result:
        podcast_transcript.transcribe_cli()
    assert result.value.code == 0, capsys.readouterr().out
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )
    assert all(
        (store.podcast_dir / ".previous-transcripts" / p).read_bytes() == data
        for p, data in previous.items()
    )


@pytest.mark.parametrize(
    "damage", ["missing", "corrupt", "symlink", "source-changed", "manifest"]
)
def test_restore_refuses_incomplete_or_changed_generation(episode, damage):
    store, _ = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    recovery = store.podcast_dir / ".previous-transcripts"
    target = recovery / store.output_path(".txt").name
    if damage == "missing":
        target.unlink()
    elif damage == "corrupt":
        target.write_bytes(b"edited")
    elif damage == "symlink":
        target.unlink()
        target.symlink_to(store.output_path(".txt"))
    elif damage == "source-changed":
        store.source_metadata_path.write_text('{"sha256":"different"}')
    else:
        (recovery / "recovery.json").write_text('{"version":999}')
    before = {
        p: p.read_bytes()
        for p in [store.cache_metadata_path, *generations.transcript_files(store)]
    }
    with pytest.raises((RuntimeError, ValueError, OSError)):
        single_track.restore_last_success(store.url)
    assert all(p.read_bytes() == value for p, value in before.items())
    assert recovery.is_dir()


def test_failed_restore_keeps_backup_and_retires_marker(episode, monkeypatch):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    copy = generations.copy_file_atomic
    calls = []

    newer = current_files(store, previous)

    def fail(source, target, **kwargs):
        if not any(part.startswith(STAGES) for part in target.parts):
            calls.append(target)
            if len(calls) == 2:
                raise OSError("synthetic restore failure")
        copy(source, target, **kwargs)

    monkeypatch.setattr(generations, "copy_file_atomic", fail)
    with pytest.raises(OSError, match="synthetic restore failure"):
        single_track.restore_last_success(store.url)
    assert not store.cache_metadata_path.exists()
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    monkeypatch.setattr(generations, "copy_file_atomic", copy)
    # The retry still restores the older transcripts and keeps the newer ones.
    for expected in (previous, newer):
        single_track.restore_last_success(store.url)
        assert current_files(store, previous) == expected


def test_failed_new_backup_preserves_previous_recovery(episode, monkeypatch):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    copy = generations.copy_file_atomic

    def fail(source, target, **kwargs):
        if any(part.startswith(".backup-") for part in target.parts):
            raise OSError("synthetic backup failure")
        copy(source, target, **kwargs)

    monkeypatch.setattr(generations, "copy_file_atomic", fail)
    with pytest.raises(OSError, match="synthetic backup failure"):
        single_track.transcribe(store.url, RecordingBackend("third", "third"))
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    assert json.loads(store.cache_metadata_path.read_text())["model"] == "new"


def test_restore_shares_episode_lock_and_publishes_metadata_last(episode, monkeypatch):
    from filelock import FileLock

    store, _ = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    lock_path = store.base_dir / ".locks" / f"{store.cache_key}.lock"
    with FileLock(lock_path):
        with pytest.raises(RuntimeError, match="busy"):
            single_track.restore_last_success(store.url)
    copy = generations.copy_file_atomic
    copies = []

    def record(source, target, **kwargs):
        if not any(part.startswith(STAGES) for part in target.parts):
            assert not store.cache_metadata_path.exists()
            copies.append(target)
        copy(source, target, **kwargs)

    monkeypatch.setattr(generations, "copy_file_atomic", record)
    single_track.restore_last_success(store.url)
    assert copies[-1] == store.cache_metadata_path


@pytest.mark.parametrize("artifact", ["export", "raw", "metadata"])
def test_restore_pins_verified_bytes_before_publication(episode, monkeypatch, artifact):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    recovery = store.podcast_dir / ".previous-transcripts"
    path = {
        "export": recovery / store.output_path(".txt").name,
        "raw": recovery / "chunks/chunk_000.json",
        "metadata": recovery / "cache.json",
    }[artifact]
    original = path.read_bytes()
    digest = generations.generation_digest
    replaced = []

    def replace_after_admission(generation, **kwargs):
        result = digest(generation, **kwargs)
        if generation.podcast_dir == recovery and not replaced:
            # Atomic pathname replacement after admission, before restore reopens.
            replacement = path.with_name("replacement")
            replacement.write_bytes(original + b" ")
            replacement.replace(path)
            replaced.append(path)
        return result

    monkeypatch.setattr(generations, "generation_digest", replace_after_admission)
    before = {
        p: p.read_bytes()
        for p in [store.cache_metadata_path, *generations.transcript_files(store)]
    }
    with pytest.raises(RuntimeError, match="(?i)recovery.*changed|changed.*recovery"):
        single_track.restore_last_success(store.url)
    assert all(p.read_bytes() == value for p, value in before.items())
    assert path.read_bytes() == original + b" "  # Restore never edits its backup.
    path.write_bytes(original)
    monkeypatch.setattr(generations, "generation_digest", digest)
    single_track.restore_last_success(store.url)
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )


@pytest.mark.parametrize(
    "change", ["edit-chunk", "replace-chunk", "resampled", "wav", "legacy"]
)
def test_restore_requires_prepared_audio_byte_provenance(episode, monkeypatch, change):
    store, previous = episode
    # Retained WAVs can be the bytes actually submitted to whisper-cpp.
    wav = store.episode_chunks_dir / "chunk_000.wav"
    wav.write_bytes(b"synthetic prepared wav")
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    recovery = store.podcast_dir / ".previous-transcripts"
    backup = {
        p.relative_to(recovery): p.read_bytes()
        for p in recovery.rglob("*")
        if p.is_file()
    }
    manifest = recovery / "recovery.json"
    if change == "legacy":
        data = json.loads(manifest.read_text())
        data["version"] = 1
        data["audio"] = {
            k: v
            for k, v in data["audio"].items()
            if k in {"source.json", "chunks/chunks.json"}
        }
        manifest.write_text(json.dumps(data))
        backup[manifest.relative_to(recovery)] = manifest.read_bytes()
    else:
        target = (
            store.resampled_episode_path
            if change == "resampled"
            else wav
            if change == "wav"
            else store.episode_chunks_dir / "chunk_000.mp3"
        )
        if change == "replace-chunk":
            replacement = target.with_suffix(".replacement")
            replacement.write_bytes(b"different audio")
            replacement.replace(target)
        else:
            target.write_bytes(b"different audio")
    before = {
        p: p.read_bytes()
        for p in [store.cache_metadata_path, *generations.transcript_files(store)]
    }
    with pytest.raises(RuntimeError, match="recovery|prepared audio"):
        single_track.restore_last_success(store.url)
    assert all(p.read_bytes() == value for p, value in before.items())
    assert all((recovery / p).read_bytes() == value for p, value in backup.items())


def test_generation_and_restore_receipts_follow_output_inventory(episode, monkeypatch):
    store, previous = episode
    suffixes = tuple(reversed(generations.TRANSCRIPT_OUTPUT_SUFFIXES))
    monkeypatch.setattr(generations, "TRANSCRIPT_OUTPUT_SUFFIXES", suffixes)
    monkeypatch.setattr(audio, "TRANSCRIPT_OUTPUT_SUFFIXES", suffixes)
    expected = {
        "DOTe": store.output_path(".dote.json"),
        "podlove": store.output_path(".podlove.json"),
        "WebVTT": store.output_path(".webvtt"),
        "SRT": store.output_path(".srt"),
        "plain text": store.output_path(".txt"),
    }

    generated = single_track.transcribe(store.url, RecordingBackend("new", "new"))
    assert generated == expected
    assert generated["plain text"].read_text() == "new\nnew"

    restored = single_track.restore_last_success(store.url)
    assert restored == expected
    for receipt in (generated, restored):
        assert len(receipt) == len(set(receipt.values())) == len(suffixes)
        assert list(receipt.values()) == [
            store.output_path(suffix) for suffix in suffixes
        ]
    assert all(
        path.read_bytes() == previous[path.relative_to(store.podcast_dir)]
        for path in restored.values()
    )


def test_missing_export_repair_checks_episode_line_limit(episode, monkeypatch, mocker):
    store, previous = episode
    dote = store.output_path(".dote.json")
    dote_key = dote.relative_to(store.podcast_dir)
    missing = store.output_path(".txt")
    missing_key = missing.relative_to(store.podcast_dir)
    missing.unlink()

    legacy = json.loads(previous[dote_key])
    monkeypatch.setattr(dote_assembly, "COMBINED_MAX_LINES", len(legacy["lines"]))
    legacy["lines"].append(legacy["lines"][-1])
    oversized = json.dumps(legacy).encode("utf-8")
    dote.write_bytes(oversized)
    export_cue = mocker.spy(dote_export, "_ExportCue")
    backend = RecordingBackend("old", "unused")

    with pytest.raises(ValueError, match="episode line limit") as error:
        single_track.transcribe(store.url, backend)

    assert dote.name in str(error.value)
    assert "Correct or remove the cached combined DOTe and rerun." in str(error.value)
    export_cue.assert_not_called()
    assert not missing.exists()
    assert dote.read_bytes() == oversized
    for path, content in previous.items():
        if path not in (dote_key, missing_key):
            assert (store.podcast_dir / path).read_bytes() == content

    dote.write_bytes(previous[dote_key])
    single_track.transcribe(store.url, backend)

    assert not backend.calls
    for path, content in previous.items():
        assert (store.podcast_dir / path).read_bytes() == content


def test_missing_exports_use_one_dote_snapshot(episode, monkeypatch):
    store, _ = episode
    dote = store.output_path(".dote.json")
    podlove = store.output_path(".podlove.json")
    webvtt = store.output_path(".webvtt")
    plaintext = store.output_path(".txt")
    expected = {path: path.read_bytes() for path in (podlove, webvtt, plaintext)}
    for path in expected:
        path.unlink()

    updated = json.loads(dote.read_text())
    updated["lines"][0]["text"] = "updated transcript"
    replacement = dote.with_name("updated.dote.json")
    replacement.write_text(json.dumps(updated))

    write = dote_export.write_text_atomic

    def replace_dote_after_podlove(path, content):
        write(path, content)
        if path == podlove:
            replacement.replace(dote)

    monkeypatch.setattr(dote_export, "write_text_atomic", replace_dote_after_podlove)
    backend = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, backend)

    assert not backend.calls
    assert json.loads(dote.read_text()) == updated
    assert {path: path.read_bytes() for path in expected} == expected


@pytest.mark.parametrize("conversion_fails", [False, True])
def test_restore_regenerates_derivatives_from_admitted_dote(
    episode, monkeypatch, conversion_fails
):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new transcript"))
    recovery = store.podcast_dir / ".previous-transcripts"
    snapshot = store.stored_in(recovery)
    for suffix in (".podlove.json", ".webvtt", ".txt"):
        snapshot.output_path(suffix).write_bytes(store.output_path(suffix).read_bytes())
    manifest_path = recovery / "recovery.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inventory_sha256"] = generations.generation_digest(snapshot)
    manifest_path.write_text(json.dumps(manifest))
    evidence = {
        path: path.read_bytes() for path in recovery.rglob("*") if path.is_file()
    }
    current = {path: (store.podcast_dir / path).read_bytes() for path in previous}

    if conversion_fails:

        def fail_conversion(cues, path):
            raise RuntimeError("synthetic export conversion failure")

        monkeypatch.setattr(generations, "_write_plaintext", fail_conversion)
        with pytest.raises(RuntimeError, match="synthetic export conversion failure"):
            single_track.restore_last_success(store.url)
        assert all(
            (store.podcast_dir / path).read_bytes() == data
            for path, data in current.items()
        )
    else:
        single_track.restore_last_success(store.url)
        assert all(
            (store.podcast_dir / path).read_bytes() == data
            for path, data in previous.items()
        )
        # Its exports differ from the published ones, so this copy is kept aside.
        evidence = {
            next(store.podcast_dir.glob(".previous-transcripts-*"))
            / path.relative_to(recovery): data
            for path, data in evidence.items()
        }

    assert {path: path.read_bytes() for path in evidence} == evidence
    assert not list(store.podcast_dir.glob(".replacement-*"))


@pytest.mark.parametrize("seek", [-1, 0], ids=["invalid-native", "valid-native"])
def test_restore_admits_native_whisper_before_publication(episode, seek):
    store, previous = episode
    native = store.episode_chunks_dir / "chunk_000.whisper-cpp.json"
    payload = json.dumps(
        {
            "transcription": [
                {
                    "offsets": {"from": seek, "to": 1000},
                    "timestamps": {"from": "00:00:00,000", "to": "00:00:01,000"},
                    "text": "old transcript",
                }
            ]
        }
    ).encode()
    native.write_bytes(payload)
    single_track.transcribe(store.url, RecordingBackend("new", "new transcript"))
    assert not native.exists()
    recovery = store.podcast_dir / ".previous-transcripts"
    backup = {path: path.read_bytes() for path in recovery.rglob("*") if path.is_file()}
    assert backup[recovery / native.relative_to(store.podcast_dir)] == payload
    public = {path: (store.podcast_dir / path).read_bytes() for path in previous}

    if seek < 0:
        with pytest.raises(ValueError, match="Invalid native transcript"):
            single_track.restore_last_success(store.url)
        assert not native.exists()
        assert {
            path: (store.podcast_dir / path).read_bytes() for path in public
        } == public
    else:
        single_track.restore_last_success(store.url)
        assert native.read_bytes() == payload
        assert {
            path: (store.podcast_dir / path).read_bytes() for path in previous
        } == previous
        return

    assert {
        path: path.read_bytes() for path in recovery.rglob("*") if path.is_file()
    } == backup


SRT_OLD = (
    "1\n00:00:00,000 --> 00:00:01,000\nold transcript\n"
    "\n2\n00:00:01,001 --> 00:00:02,001\nold transcript\n"
)


def _srt_text(path):
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def test_fake_backend_run_publishes_srt(episode):
    store, previous = episode
    srt = store.output_path(".srt")
    assert previous[srt.relative_to(store.podcast_dir)]
    assert _srt_text(srt) == SRT_OLD


def test_cached_generation_without_srt_gains_it_without_transcription(episode):
    store, previous = episode
    srt = store.output_path(".srt")
    srt.unlink()
    backend = RecordingBackend("old", "unused")

    paths = single_track.transcribe(store.url, backend)

    assert backend.calls == []
    assert paths["SRT"] == srt
    assert _srt_text(srt) == SRT_OLD
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )


def test_restore_of_backup_without_srt_publishes_generated_srt(episode):
    store, previous = episode
    srt = store.output_path(".srt")
    # A generation published before SRT existed is still preserved as recovery.
    srt.unlink()
    single_track.transcribe(store.url, RecordingBackend("new", "new transcript"))
    assert "new transcript" in _srt_text(srt)
    recovery = store.podcast_dir / ".previous-transcripts"
    assert not (recovery / srt.name).exists()
    evidence = {
        path: path.read_bytes() for path in recovery.rglob("*") if path.is_file()
    }

    restored = single_track.restore_last_success(store.url)

    assert restored["SRT"] == srt
    assert _srt_text(srt) == SRT_OLD
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )
    assert json.loads(store.cache_metadata_path.read_text())["model"] == "old"
    # The copy without SRT differs from the published files and is kept aside.
    [kept] = store.podcast_dir.glob(".previous-transcripts-*")
    assert {
        recovery / path.relative_to(kept): path.read_bytes()
        for path in kept.rglob("*")
        if path.is_file()
    } == evidence


def test_restore_refuses_backup_that_lost_its_srt(episode):
    store, _ = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    recovery = store.podcast_dir / ".previous-transcripts"
    (recovery / store.output_path(".srt").name).unlink()
    before = {
        p: p.read_bytes()
        for p in [store.cache_metadata_path, *generations.transcript_files(store)]
    }

    with pytest.raises(RuntimeError, match="Incomplete recovery generation"):
        single_track.restore_last_success(store.url)

    assert all(p.read_bytes() == value for p, value in before.items())


def test_restore_publishes_only_validated_chunks_and_known_exports(
    episode, monkeypatch
):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    write = generations._write_srt

    def write_and_plant(cues, path):
        write(cues, path)
        (path.parent / "chunks" / "chunk_009.json").write_text('{"segments":false}')

    monkeypatch.setattr(generations, "_write_srt", write_and_plant)
    single_track.restore_last_success(store.url)

    assert not (store.episode_chunks_dir / "chunk_009.json").exists()
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )


def test_replacement_requires_srt_in_the_new_generation(episode, monkeypatch):
    store, previous = episode
    monkeypatch.setattr(generations, "_write_srt", lambda cues, path: None)

    with pytest.raises(OSError):
        single_track.transcribe(store.url, RecordingBackend("new", "new"))

    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )


def test_oversized_settings_are_refused_before_audio_preparation(episode, monkeypatch):
    store, previous = episode
    backend = RecordingBackend("old", "unused")
    backend.prompt = "\U0001f600" * 5500
    prepare = audio.Audio.prepare_audio_for_transcription

    def unavailable(self):
        raise AssertionError("Preparation can discard transcripts of a changed source")

    monkeypatch.setattr(audio.Audio, "prepare_audio_for_transcription", unavailable)
    with pytest.raises(RuntimeError, match="Previous transcripts were preserved"):
        single_track.transcribe(store.url, backend)

    assert backend.calls == []
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )
    monkeypatch.setattr(audio.Audio, "prepare_audio_for_transcription", prepare)
    unchanged = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, unchanged)
    assert unchanged.calls == []


def test_chunk_digests_beyond_cache_limit_are_refused_before_writing(
    episode, monkeypatch
):
    store, previous = episode
    backend = RecordingBackend("new", "unused")
    settings = single_track._backend_settings_metadata(backend)
    limit = len(json.dumps(settings, sort_keys=True).encode()) + 10
    monkeypatch.setattr(single_track, "CONTROL_MAX_BYTES", limit)

    with pytest.raises(RuntimeError, match="No new transcript was written"):
        single_track.transcribe(store.url, backend)

    assert backend.calls == []
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )


def test_preflight_covers_configured_voxhelm_service_url(episode, monkeypatch):
    from podcast_transcript.backends import Voxhelm

    store, previous = episode
    backend = Voxhelm(
        api_base="https://voxhelm.example.test/v1",
        api_key="invented-key",
        model_name="m",
        language="en",
        prompt="p",
    )
    settings = single_track._backend_settings_metadata(backend)
    assert settings["service"] == backend.cache_service_identity
    without_service = {k: v for k, v in settings.items() if k != "service"}
    limit = len(json.dumps(without_service, sort_keys=True).encode()) + 5
    monkeypatch.setattr(single_track, "CONTROL_MAX_BYTES", limit)

    def unavailable(self):
        raise AssertionError("Preparation can discard transcripts of a changed source")

    monkeypatch.setattr(audio.Audio, "prepare_audio_for_transcription", unavailable)
    with pytest.raises(RuntimeError, match="Previous transcripts were preserved"):
        single_track.transcribe(store.url, backend)
    assert all(
        (store.podcast_dir / path).read_bytes() == data
        for path, data in previous.items()
    )


class FailingBackend(RecordingBackend):
    """Fail on the last of the two synthetic chunks until told otherwise."""

    fail = True

    def transcribe(self, audio_file, transcript_path):
        if self.fail and audio_file.name == "chunk_001.mp3":
            self.calls.append(audio_file)
            raise RuntimeError("synthetic rate limit")
        super().transcribe(audio_file, transcript_path)


def called(backend):
    names = [path.name for path in backend.calls]
    backend.calls.clear()
    return names


def current_files(store, previous):
    return {path: (store.podcast_dir / path).read_bytes() for path in previous}


def test_replacement_retry_transcribes_only_missing_chunks(episode):
    store, previous = episode
    backend = FailingBackend("new", "new")
    for expected in (["chunk_000.mp3", "chunk_001.mp3"], ["chunk_001.mp3"]):
        with pytest.raises(RuntimeError, match="synthetic rate limit"):
            single_track.transcribe(store.url, backend)
        assert called(backend) == expected
        assert current_files(store, previous) == previous

    # Using the published settings meanwhile keeps the finished work.
    published = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, published)
    assert called(published) == []

    # Another replacement can neither use nor discard it.
    other = RecordingBackend("other", "other")
    single_track.transcribe(store.url, other)
    assert called(other) == ["chunk_000.mp3", "chunk_001.mp3"]

    backend.fail = False
    paths = single_track.transcribe(store.url, backend)
    assert called(backend) == ["chunk_001.mp3"]
    assert paths["plain text"].read_text() == "new\nnew"
    assert json.loads(store.cache_metadata_path.read_text())["model"] == "new"
    assert not list(store.podcast_dir.glob(".replacement-*"))
    recovery = store.podcast_dir / ".previous-transcripts"
    assert json.loads((recovery / "cache.json").read_text())["model"] == "other"


def test_replacement_without_a_finished_chunk_leaves_no_staging(episode, monkeypatch):
    store, previous = episode
    backend = RecordingBackend("new", "new")

    def fail(chunk, target):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(backend, "transcribe", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        single_track.transcribe(store.url, backend)
    assert not list(store.podcast_dir.glob(".replacement-*"))
    assert current_files(store, previous) == previous


def test_resumed_replacement_rebuilds_everything_but_raw_chunks(episode, monkeypatch):
    store, _ = episode
    backend = RecordingBackend("new", "new")
    with monkeypatch.context() as patch:
        patch.setattr(
            single_track,
            "promote_transcripts",
            lambda *a: (_ for _ in ()).throw(OSError("synthetic full disk")),
        )
        with pytest.raises(OSError, match="synthetic full disk"):
            single_track.transcribe(store.url, backend)
    called(backend)
    [stage] = store.podcast_dir.glob(".replacement-*")
    (stage / store.output_path(".txt").name).write_text("edited")
    (stage / "chunks" / "chunk_999.json").write_text("{}")

    paths = single_track.transcribe(store.url, backend)

    assert called(backend) == []
    assert paths["plain text"].read_text() == "new\nnew"
    assert not (store.episode_chunks_dir / "chunk_999.json").exists()
    assert not stage.exists()


def test_finished_chunks_of_changed_audio_are_not_reused(episode, monkeypatch):
    store, _ = episode
    backend = FailingBackend("new", "new")
    with pytest.raises(RuntimeError, match="synthetic rate limit"):
        single_track.transcribe(store.url, backend)
    called(backend)

    prepare = audio.Audio.prepare_audio_for_transcription

    def changed(self):
        chunks = prepare(self)
        chunks[0].write_bytes(b"corrected audio")
        self._remove_cached_transcripts()
        return chunks

    monkeypatch.setattr(audio.Audio, "prepare_audio_for_transcription", changed)
    backend.fail = False
    single_track.transcribe(store.url, backend)
    assert called(backend) == ["chunk_000.mp3", "chunk_001.mp3"]
    assert not list(store.podcast_dir.glob(".replacement-*"))


def test_interrupted_publication_resumes_without_inference(episode, monkeypatch):
    store, previous = episode
    backend = RecordingBackend("new", "new")
    copy = generations.copy_file_atomic

    def fail(source, target, **kwargs):
        if target == store.output_path(".txt"):
            raise OSError("synthetic full disk")
        copy(source, target, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(generations, "copy_file_atomic", fail)
        with pytest.raises(OSError, match="synthetic full disk"):
            single_track.transcribe(store.url, backend)
    assert not store.cache_metadata_path.exists()
    called(backend)

    paths = single_track.transcribe(store.url, backend)

    assert called(backend) == []
    assert paths["plain text"].read_text() == "new\nnew"
    # The partly published files never replace the complete recovery copy.
    recovery = store.podcast_dir / ".previous-transcripts"
    assert all((recovery / p).read_bytes() == data for p, data in previous.items())
    single_track.restore_last_success(store.url)
    assert current_files(store, previous) == previous


def test_restore_twice_switches_between_both_generations(episode):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    newer = current_files(store, previous)
    assert newer != previous

    for expected in (previous, newer, previous):
        single_track.restore_last_success(store.url)
        assert current_files(store, previous) == expected

    assert {path.name for path in store.podcast_dir.glob(".*")} == {
        ".previous-transcripts"
    }


def test_restore_refuses_before_changes_when_current_cannot_be_kept(
    episode, monkeypatch
):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    before = {p: p.read_bytes() for p in store.podcast_dir.rglob("*") if p.is_file()}
    copy = generations.copy_file_atomic

    def fail(source, target, **kwargs):
        if any(part.startswith(".backup-") for part in target.parts):
            raise OSError("synthetic full disk")
        copy(source, target, **kwargs)

    monkeypatch.setattr(generations, "copy_file_atomic", fail)
    with pytest.raises(OSError, match="synthetic full disk"):
        single_track.restore_last_success(store.url)
    assert {
        p: p.read_bytes() for p in store.podcast_dir.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize("rename", [1, 2])
def test_interrupted_restore_keeps_both_generations(episode, monkeypatch, rename):
    """Stop before each rename that puts the newer transcripts into recovery."""
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    newer = current_files(store, previous)
    recovery = store.podcast_dir / ".previous-transcripts"
    replace = os.replace
    renames = []

    def interrupt(source, target):
        if recovery in (source, target):
            renames.append(target)
            if len(renames) == rename:
                raise KeyboardInterrupt
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            single_track.restore_last_success(store.url)
    assert current_files(store, previous) == previous

    # Neither a run in between nor its cleanup may drop the newer transcripts.
    single_track.transcribe(store.url, RecordingBackend("old", "unused"))
    seen = []
    for _ in range(2):
        single_track.restore_last_success(store.url)
        seen.append(current_files(store, previous))
    assert newer in seen and previous in seen


def test_restore_keeps_edited_exports_of_the_recovery_copy(episode):
    store, previous = episode
    text = store.output_path(".txt")
    text.write_text("corrected by hand")
    single_track.transcribe(store.url, RecordingBackend("new", "new"))

    single_track.restore_last_success(store.url)

    # Restore derives every export from DOTe, so the edit is not published.
    assert text.read_text() == "old transcript\nold transcript"
    [kept] = store.podcast_dir.glob(".previous-transcripts-*")
    assert (kept / text.name).read_text() == "corrected by hand"


def test_restore_stops_when_current_transcripts_cannot_be_read(episode, monkeypatch):
    import errno

    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    newer = current_files(store, previous)
    dote = store.output_path(".dote.json")
    blocks = safe_io.regular_file_blocks

    def failing(path, **kwargs):
        if path == dote:
            raise OSError(errno.EIO, "synthetic read error")
        return blocks(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(safe_io, "regular_file_blocks", failing)
        with pytest.raises(OSError, match="synthetic read error"):
            single_track.restore_last_success(store.url)
    assert current_files(store, previous) == newer


@pytest.mark.parametrize("damage", ["invalid", "missing"])
def test_restore_keeps_damaged_current_transcripts(episode, damage):
    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    dote = store.output_path(".dote.json")
    if damage == "invalid":
        dote.write_text("edited, but no longer JSON")
    else:
        dote.unlink()

    single_track.restore_last_success(store.url)

    assert current_files(store, previous) == previous
    [kept] = [
        path
        for path in store.podcast_dir.glob(".previous-transcripts*")
        if json.loads((path / "cache.json").read_text())["model"] == "new"
    ]
    assert "new" in (kept / "chunks" / "chunk_000.json").read_text()
    if damage == "invalid":
        assert (kept / dote.name).read_text() == "edited, but no longer JSON"
    else:
        # An incomplete copy never takes the place of a restorable one.
        assert kept.name != ".previous-transcripts"
        single_track.restore_last_success(store.url)
        assert current_files(store, previous) == previous


def test_interrupted_restore_of_edited_exports_still_switches_back(
    episode, monkeypatch
):
    store, previous = episode
    store.output_path(".txt").write_text("corrected by hand")
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    newer = current_files(store, previous)

    def interrupt(path):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(generations, "_set_recovery_aside", interrupt)
        with pytest.raises(KeyboardInterrupt):
            single_track.restore_last_success(store.url)

    for expected in (previous, newer):
        single_track.restore_last_success(store.url)
        assert current_files(store, previous) == expected
    [kept] = store.podcast_dir.glob(".previous-transcripts-*")
    assert (kept / store.output_path(".txt").name).read_text() == "corrected by hand"


@pytest.mark.parametrize("failing", ["chunk", "settings"])
def test_unreadable_stage_keeps_its_finished_chunks(episode, monkeypatch, failing):
    import errno

    store, _ = episode
    backend = FailingBackend("new", "new")
    with pytest.raises(RuntimeError, match="synthetic rate limit"):
        single_track.transcribe(store.url, backend)
    [stage] = store.podcast_dir.glob(".replacement-*")
    called(backend)
    stat, load = os.stat, staging.load_control_json

    def failing_stat(path, *args, **kwargs):
        if path == "chunks/chunk_000.json":
            raise OSError(errno.EIO, "synthetic read error")
        return stat(path, *args, **kwargs)

    def failing_load(path, **kwargs):
        if str(path) == "cache.json":
            raise RuntimeError("synthetic unreadable control file")
        return load(path, **kwargs)

    with monkeypatch.context() as patch:
        if failing == "chunk":
            patch.setattr(os, "stat", failing_stat)
        else:
            patch.setattr(staging, "load_control_json", failing_load)
        single_track.transcribe(store.url, RecordingBackend("old", "unused"))
    assert (stage / "chunks" / "chunk_000.json").is_file()

    backend.fail = False
    single_track.transcribe(store.url, backend)
    assert called(backend) == ["chunk_001.mp3"]


@pytest.mark.parametrize("name", ["srt", "manifest"])
def test_failing_file_check_does_not_pass_for_a_missing_file(
    episode, monkeypatch, name
):
    import errno
    from pathlib import Path

    store, previous = episode
    single_track.transcribe(store.url, RecordingBackend("new", "new"))
    recovery = store.podcast_dir / ".previous-transcripts"
    if name == "srt":
        failing = store.output_path(".srt")
        failing.write_text("corrected by hand")
    else:
        failing = store.podcast_dir / ".displaced-transcripts" / "recovery.json"
        store.output_path(".dote.json").unlink()

    def failing_check(check):
        def run(path, *args, **kwargs):
            if path == failing:
                raise OSError(errno.EIO, "synthetic read error")
            return check(path, *args, **kwargs)

        return run

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", failing_check(Path.lstat))
        # Used by os.path.lexists(), which hides the error.
        patch.setattr(os, "lstat", failing_check(os.lstat))
        with pytest.raises(OSError, match="synthetic read error"):
            single_track.restore_last_success(store.url)

    if name == "srt":
        assert failing.read_text() == "corrected by hand"
    # The valid recovery copy is still in place and can be restored.
    assert json.loads((recovery / "cache.json").read_text())["model"] == "old"
    single_track.restore_last_success(store.url)
    assert current_files(store, previous) == previous


def test_replacement_failure_keeps_generation_without_its_plain_text(
    episode, monkeypatch
):
    # podcast-pipeline deletes the cached plain text before every run.
    store, previous = episode
    store.output_path(".txt").unlink()
    replacement = RecordingBackend("new", "new transcript")
    infer = replacement.transcribe

    def fail(chunk, target):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(replacement, "transcribe", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        single_track.transcribe(store.url, replacement)
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )
    store.output_path(".txt").unlink()
    old = RecordingBackend("old", "unused")
    single_track.transcribe(store.url, old)
    assert old.calls == []

    store.output_path(".txt").unlink()
    monkeypatch.setattr(replacement, "transcribe", infer)
    paths = single_track.transcribe(store.url, replacement)
    assert paths["plain text"].read_text() == "new transcript\nnew transcript"
    single_track.restore_last_success(store.url)
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )


def test_unwritable_missing_export_keeps_the_generation(episode, monkeypatch):
    store, previous = episode
    text = store.output_path(".txt")
    text.unlink()

    def fail(*args):
        raise OSError("synthetic full disk")

    monkeypatch.setattr(generations, "_write_plaintext", fail)
    replacement = RecordingBackend("new", "new transcript")
    with pytest.raises(OSError, match="synthetic full disk"):
        single_track.transcribe(store.url, replacement)
    assert replacement.calls == []
    assert all(
        (store.podcast_dir / p).read_bytes() == data
        for p, data in previous.items()
        if store.podcast_dir / p != text
    )


@pytest.mark.parametrize("problem", ["unreadable", "invalid", "too-long"])
def test_missing_export_without_usable_dote_stops_before_changes(
    episode, monkeypatch, problem
):
    store, previous = episode
    store.output_path(".txt").unlink()
    dote = store.output_path(".dote.json")
    if problem == "invalid":
        dote.write_text("edited, but no longer JSON")
    before = {
        path: path.read_bytes()
        for path in (store.podcast_dir / name for name in previous)
        if path.exists()
    }
    replacement = RecordingBackend("new", "new transcript")
    with monkeypatch.context() as patch:
        if problem == "unreadable":
            open_file = os.open

            def failing(path, *args, **kwargs):
                if path == dote:
                    raise OSError("synthetic open failure")
                return open_file(path, *args, **kwargs)

            patch.setattr(os, "open", failing)
        elif problem == "too-long":
            patch.setattr(dote_assembly, "COMBINED_MAX_LINES", 1)
        with pytest.raises(ValueError, match="Correct or remove the cached"):
            single_track.transcribe(store.url, replacement)
    assert replacement.calls == []
    assert {path: path.read_bytes() for path in before} == before

    # Following the advice gives the episode up and transcribes it again.
    dote.unlink()
    paths = single_track.transcribe(store.url, replacement)
    assert paths["plain text"].read_text() == "new transcript\nnew transcript"


def test_processor_count_replaces_older_whisper_transcripts(
    episode, monkeypatch, tmp_path
):
    store, _ = episode
    model = tmp_path / "model.bin"
    model.write_bytes(b"synthetic model")
    calls = []

    def infer(self, chunk, target):
        calls.append(self.processors)
        if fail:
            raise RuntimeError("synthetic failure")
        text = f"{self.processors} parts"
        target.write_text(
            json.dumps({"segments": [{"start": 0, "end": 1, "text": text}]})
        )

    monkeypatch.setattr(backends.WhisperCpp, "transcribe", infer)
    fail = False
    text = store.output_path(".txt")
    single_track.transcribe(
        store.url, backends.WhisperCpp(model_name=str(model), processors=4)
    )
    # Caches from before the count was recorded do not name it.
    legacy = json.loads(store.cache_metadata_path.read_text())
    assert legacy.pop("processors") == 4
    store.cache_metadata_path.write_text(json.dumps(legacy))
    calls.clear()

    fail = True
    backend = backends.WhisperCpp(model_name=str(model))
    with pytest.raises(RuntimeError, match="synthetic failure"):
        single_track.transcribe(store.url, backend)
    assert text.read_text() == "4 parts\n4 parts"
    assert json.loads(store.cache_metadata_path.read_text()) == legacy

    fail = False
    calls.clear()
    for _ in range(2):
        single_track.transcribe(store.url, backend)
    assert calls == [1, 1]
    assert text.read_text() == "1 parts\n1 parts"
    kept = store.podcast_dir / ".previous-transcripts" / text.name
    assert kept.read_text() == "4 parts\n4 parts"


def test_restore_without_previous_transcripts_says_so(audio, mocker):
    mocker.patch.object(single_track.settings, "transcript_dir", audio.base_dir)
    with pytest.raises(RuntimeError, match="no previous transcripts to restore"):
        single_track.restore_last_success(audio.url)
