"""Exercise the installed entry point without starting media or inference."""

from importlib.metadata import version
import json
import os
import shutil
import subprocess
import sys
import textwrap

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
