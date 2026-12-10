"""Exercise the installed entry point without starting media or inference."""

from importlib.metadata import version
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
    assert "Abgebrochen" in result.stderr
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
