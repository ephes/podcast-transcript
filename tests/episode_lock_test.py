import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import podcast_transcript
from podcast_transcript import audio as audio_module, single_track
from podcast_transcript.audio import Audio
from podcast_transcript.safe_io import PublicationUncertainError
from podcast_transcript.single_track import transcribe
from single_track_test import RecordingBackend, _fake_prepare


@pytest.mark.parametrize("fail", [False, True])
def test_episode_generation_has_one_process_writer(tmp_path, monkeypatch, fail):
    """A second process cannot prepare/invalidate while a backend is working."""
    cache = tmp_path / "cache"
    entered = tmp_path / "entered"
    worker = tmp_path / "worker.py"
    worker.write_text("""
import json
import sys
from pathlib import Path
from podcast_transcript import audio as audio_module
from podcast_transcript.audio import Audio
from podcast_transcript.single_track import transcribe, settings
settings.transcript_dir = Path(sys.argv[1])
def prepare(self):
    self.episode_chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk = self.episode_chunks_dir / "chunk_000.mp3"
    chunk.write_bytes(b"audio")
    self.resampled_episode_path.write_bytes(b"resampled")
    self.chunks_manifest_path.write_text('["chunk_000.mp3"]')
    return [chunk]
Audio.prepare_audio_for_transcription = prepare
audio_module.get_audio_duration = lambda _: 1.0
class SyntheticBackend:
    model_name = "first"
    def transcribe(self, audio_file, transcript_path):
        Path(sys.argv[2]).write_text("entered")
        sys.stdin.readline()
        if sys.argv[3] == "fail":
            raise RuntimeError("synthetic failure")
        transcript_path.write_text(json.dumps({"segments": [{"start": 0, "end": 1, "text": "first"}]}))
try:
    transcribe("https://example.test/episode.mp3", SyntheticBackend())
except RuntimeError:
    sys.exit(3)
""")
    monkeypatch.setattr(
        "podcast_transcript.single_track.settings.transcript_dir", cache
    )
    monkeypatch.setattr(Audio, "prepare_audio_for_transcription", _fake_prepare)
    monkeypatch.setattr(audio_module, "get_audio_duration", lambda _: 1.0)
    child = subprocess.Popen(
        [
            sys.executable,
            str(worker),
            str(cache),
            str(entered),
            "fail" if fail else "ok",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15
        while not entered.exists():
            assert child.poll() is None, child.communicate(timeout=5)[1]
            assert time.monotonic() < deadline, "worker never reached backend"
            time.sleep(0.01)
        # Unrelated episode can finish while the first generation is held.
        other = transcribe(
            "https://example.test/other.mp3", RecordingBackend("other", "other")
        )
        assert other["plain text"].read_text() == "other"
        second = RecordingBackend("second", "second")
        with pytest.raises(RuntimeError, match="busy"):
            transcribe("https://example.test/episode.mp3", second)
        assert second.calls == []
        audio = Audio(base_dir=cache, url="https://example.test/episode.mp3")
        assert json.loads(audio.cache_metadata_path.read_text())["model"] == "first"
        assert not audio.output_path(".txt").exists()
        _, errors = child.communicate("release\n", timeout=15)
        assert child.returncode == (3 if fail else 0), errors
        if not fail:
            assert audio.output_path(".txt").read_text() == "first"
        paths = transcribe(audio.url, second)
        assert paths["plain text"].read_text() == "second"
        assert len(second.calls) == 1
        assert json.loads(audio.cache_metadata_path.read_text())["model"] == "second"
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)


@pytest.mark.parametrize("stage", ["preparation", "export"])
def test_episode_lock_released_on_pipeline_failure(mocker, tmp_path, stage):
    mocker.patch("podcast_transcript.single_track.settings.transcript_dir", tmp_path)
    mocker.patch.object(audio_module, "get_audio_duration", return_value=1.0)
    prepare = mocker.patch.object(
        Audio, "prepare_audio_for_transcription", _fake_prepare
    )
    if stage == "preparation":
        prepare = mocker.patch.object(
            Audio,
            "prepare_audio_for_transcription",
            side_effect=RuntimeError("synthetic failure"),
        )
    else:
        prepare = mocker.patch(
            "podcast_transcript.single_track._write_webvtt",
            side_effect=RuntimeError("synthetic failure"),
        )
    with pytest.raises(RuntimeError, match="synthetic failure"):
        transcribe("https://example.test/episode.mp3", RecordingBackend("m", "text"))
    mocker.stop(prepare)
    paths = transcribe(
        "https://example.test/episode.mp3", RecordingBackend("m", "text")
    )
    assert paths["plain text"].read_text() == "text"


@pytest.fixture
def fail_lock_release(monkeypatch):
    file_lock = single_track.FileLock

    def make_lock(*args, **kwargs):
        lock = file_lock(*args, **kwargs)
        release = lock.release

        def release_then_fail():
            release()
            raise OSError("synthetic release failure")

        monkeypatch.setattr(lock, "release", release_then_fail)
        return lock

    monkeypatch.setattr(single_track, "FileLock", make_lock)


def test_cli_reports_recovery_error_when_lock_release_fails(
    tmp_path, monkeypatch, capsys, caplog, fail_lock_release
):
    target = tmp_path / "transcript.txt"
    primary = PublicationUncertainError(target, target.parent)
    received = []

    def fail_publication(audio, backend):
        raise primary

    def record_error(url, backend):
        try:
            return transcribe(url, backend)
        except Exception as error:
            received.append(error)
            raise

    monkeypatch.setattr(single_track.settings, "transcript_dir", tmp_path)
    monkeypatch.setattr(single_track, "_transcribe_locked", fail_publication)
    monkeypatch.setattr(podcast_transcript, "transcribe", record_error)
    monkeypatch.setattr(
        podcast_transcript, "whisper_cpp_from_settings_and_args", lambda *_: None
    )
    monkeypatch.setattr(sys, "argv", ["transcribe", "https://example.test/audio.mp3"])

    with pytest.raises(SystemExit) as raised:
        podcast_transcript.transcribe_cli()

    assert raised.value.code == 1
    assert received == [primary]
    output = " ".join(capsys.readouterr().out.split())
    assert "Output was published" in output
    assert "Durability is uncertain" in output
    warning = "Could not release the episode cache lock."
    assert warning in primary.__notes__
    assert warning in output
    assert "synthetic release failure" not in output + caplog.text


def test_transcribe_returns_installed_paths_when_lock_release_fails(
    tmp_path, monkeypatch, caplog, fail_lock_release
):
    monkeypatch.setattr(single_track.settings, "transcript_dir", tmp_path)
    monkeypatch.setattr(Audio, "prepare_audio_for_transcription", _fake_prepare)
    monkeypatch.setattr(audio_module, "get_audio_duration", lambda _: 1.0)

    paths = transcribe(
        "https://example.test/episode.mp3", RecordingBackend("model", "transcript")
    )

    assert paths["plain text"].read_text() == "transcript"
    assert "Could not release the episode cache lock." in caplog.text


def test_episode_lock_never_falls_back_to_a_marker_lock(tmp_path):
    """Only an OS lock is released by process exit, so no soft fallback."""
    audio = SimpleNamespace(base_dir=tmp_path, cache_key="episode")
    created = []
    file_lock = single_track.FileLock

    def record(*args, **kwargs):
        created.append(file_lock(*args, **kwargs))
        return created[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(single_track, "FileLock", record)
        with single_track._episode_lock(audio):
            pass
    assert [lock.fallback_to_soft for lock in created] == [False]


def test_episode_lock_refuses_a_marker_only_platform(tmp_path, monkeypatch):
    """Without fcntl filelock exposes SoftFileLock as FileLock; refuse it."""
    from filelock import SoftFileLock

    audio = SimpleNamespace(base_dir=tmp_path, cache_key="episode")
    monkeypatch.setattr(single_track, "FileLock", SoftFileLock)
    entered = False
    with pytest.raises(RuntimeError, match="operating system file lock"):
        with single_track._episode_lock(audio):
            entered = True
    assert not entered
    assert not (tmp_path / ".locks" / "episode.lock").exists()
