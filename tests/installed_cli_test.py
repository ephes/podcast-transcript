"""Exercise the installed entry point without starting media or inference."""

from importlib.metadata import version
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import wave

import pytest


@pytest.mark.parametrize(
    "arguments, code, text",
    [
        (["--version"], 0, version("podcast-transcript")),
        (["--help"], 0, "--backend"),
        (["--processors", "0", "synthetic.mp3"], 2, "positive integer"),
    ],
)
def test_installed_cli(tmp_path, arguments, code, text):
    executable = shutil.which("transcribe")
    assert executable is not None, "install the project's CLI before testing"
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRANSCRIPT_", "GROQ_", "VOXHELM_"))
    }
    environment["TRANSCRIPT_BACKEND"] = "invalid"
    environment["PATH"] = str(tmp_path)
    environment["TRANSCRIPT_HOME"] = str(tmp_path / "home")
    environment["TRANSCRIPT_DIR"] = str(tmp_path / "cache")
    result = subprocess.run(
        [executable, *arguments],
        env=environment,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == code
    assert text in result.stdout + result.stderr
    assert not (tmp_path / "home").exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("release_failed", [False, True])
def test_sigint_during_transcription(tmp_path, release_failed):
    script = """
        import signal
        import sys
        import podcast_transcript as cli
        from podcast_transcript import config
        from podcast_transcript.single_track import _EPISODE_LOCK_RELEASE_WARNING

        # A shell starts background jobs, such as this test run, with SIGINT ignored.
        signal.signal(signal.SIGINT, signal.default_int_handler)

        def interrupted(source, backend):
            try:
                signal.raise_signal(signal.SIGINT)
            except KeyboardInterrupt as exc:
                if sys.argv[-1] == "lock-error":
                    exc.add_note(_EPISODE_LOCK_RELEASE_WARNING)
                raise

        config.check_ffmpeg = lambda: None
        cli.groq_from_settings = lambda settings: object()
        cli.transcribe = interrupted
        cli.transcribe_cli()
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(script),
            "--backend",
            "groq",
            "lock-error" if release_failed else "episode.wav",
        ],
        env={
            **os.environ,
            "TRANSCRIPT_HOME": str(tmp_path),
            "TRANSCRIPT_DIR": str(tmp_path / "out"),
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 130
    assert "Aborted." in result.stderr
    assert (
        "Could not release the episode cache lock." in result.stderr
    ) == release_failed
    assert "Traceback" not in result.stdout + result.stderr


@pytest.fixture
def running_whisper(tmp_path):
    """Start the real CLI and wait until its synthetic whisper-cli is running."""
    tools = tmp_path / "tools"
    tools.mkdir()
    pid_file = tmp_path / "whisper.pid"
    whisper = tools / "whisper-cli"
    whisper.write_text(
        f'#!/bin/sh\necho $$ > "{pid_file}.new"\n'
        f'mv "{pid_file}.new" "{pid_file}"\nexec sleep 60\n'
    )
    whisper.chmod(0o700)
    model = tmp_path / "home" / "whisper-cpp-models" / "ggml-large-v3.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"synthetic model")
    (tmp_path / "tmp").mkdir()
    source = tmp_path / "episode.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 16000)
    processes = []

    def start(prefix=""):
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"{prefix}\nfrom podcast_transcript import transcribe_cli\ntranscribe_cli()",
                "--backend",
                "whisper-cpp",
                str(source),
            ],
            env={
                **os.environ,
                "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
                "TMPDIR": str(tmp_path / "tmp"),
                "TRANSCRIPT_HOME": str(tmp_path / "home"),
                "TRANSCRIPT_DIR": str(tmp_path / "cache"),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        processes.append(process)
        deadline = time.monotonic() + 30
        while not pid_file.exists():
            assert process.poll() is None, process.communicate()
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return process, int(pid_file.read_text())

    yield start
    for process in processes:
        process.kill()
        process.communicate()
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_termination_stops_inference_and_removes_staging(
    running_whisper, tmp_path, name
):
    process, whisper = running_whisper()
    number = getattr(signal, name)

    process.send_signal(number)
    _, stderr = process.communicate(timeout=20)

    # The child is reaped before the CLI exits, so its PID no longer exists.
    with pytest.raises(ProcessLookupError):
        os.kill(whisper, 0)
    assert process.returncode == 128 + number
    assert "Aborted." in stderr
    assert "Traceback" not in stderr
    assert not list((tmp_path / "cache").rglob(".output-*"))
    assert not list((tmp_path / "tmp").iterdir())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ignored_hangup_stays_ignored(running_whisper):
    # nohup starts the command with SIGHUP ignored.
    process, whisper = running_whisper(
        "import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)"
    )
    # The first signal that is not ignored decides the exit code, and a pending
    # SIGHUP is handled before SIGTERM. No wait is needed to see it ignored.
    process.send_signal(signal.SIGHUP)
    os.kill(whisper, 0)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=20)
    assert process.returncode == 128 + signal.SIGTERM


def test_invalid_configured_backend_precedes_media_checks(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from podcast_transcript import transcribe_cli; transcribe_cli()",
            "--processors",
            "2",
            "episode.wav",
        ],
        env={
            **os.environ,
            "PATH": str(tmp_path),
            "TRANSCRIPT_HOME": str(tmp_path),
            "TRANSCRIPT_DIR": str(tmp_path / "out"),
            "TRANSCRIPT_BACKEND": "unsupported",
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 1
    assert (
        result.stderr.strip()
        == "TRANSCRIPT_BACKEND must be one of groq, mlx, voxhelm, whisper-cpp."
    )
    assert not result.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX printf and sh")
@pytest.mark.parametrize("closed_stderr", [False, True])
@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_json_output_contract(tmp_path, restore, fail, closed_stderr):
    script = """
        import ctypes
        import subprocess
        import sys
        from pathlib import Path
        import podcast_transcript as cli
        from podcast_transcript import config

        def run(source, *args):
            print("backend progress")
            # Native stdio stays buffered on a pipe until the process exits.
            ctypes.CDLL(None).printf(b"native progress\\n")
            subprocess.run([sys.executable, "-c", "print('child progress')"], check=True)
            if source == "fail":
                raise ValueError("synthetic failure")
            outputs = {"DOTe": Path("Grüße 1.json"), "WebVTT": Path("Folge 1.vtt")}
            for path in outputs.values():
                path.touch()
            return outputs

        config.check_ffmpeg = lambda: None
        cli.groq_from_settings = lambda settings: object()
        if "--restore-last-success" in sys.argv:
            cli.restore_last_success = run
        else:
            cli.transcribe = run
        cli.transcribe_cli()
    """
    args = ["--restore-last-success"] if restore else ["--backend", "groq"]
    command = [
        sys.executable,
        "-c",
        textwrap.dedent(script),
        "--json",
        *args,
        "fail" if fail else "episode.wav",
    ]
    if closed_stderr:
        command = ["sh", "-c", 'exec "$@" 2>&-', "sh", *command]
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={
            **os.environ,
            "TRANSCRIPT_HOME": str(tmp_path / "home"),
            "TRANSCRIPT_DIR": str(tmp_path / "cache"),
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    if not closed_stderr:
        for line in ("backend progress", "native progress", "child progress"):
            assert line in result.stderr
    if fail:
        assert result.returncode == 1
        assert result.stdout == ""
        if not closed_stderr:
            assert "synthetic failure" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        paths = json.loads(result.stdout)
        assert paths == {"DOTe": "Grüße 1.json", "WebVTT": "Folge 1.vtt"}
        assert all((tmp_path / path).is_file() for path in paths.values())
