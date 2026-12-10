"""Run the installed DOTe exporter with transcription tools and settings unavailable."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig

import pytest

from podcast_transcript import dote_export, single_track
from podcast_transcript.safe_io import PublicationUncertainError


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "corrected.dote.json"
    cue = {
        "startTime": "00:00:01,001",
        "endTime": "00:00:02,002",
        "speakerDesignation": "Jo",
        "text": "Café & Tee",
    }
    path.write_text(json.dumps({"lines": [cue]}))
    return path


@pytest.fixture
def export(tmp_path):
    executable = shutil.which("dote-export", path=sysconfig.get_path("scripts"))
    assert executable is not None, "install the project's CLI before testing"
    # A regular file cannot hold settings, models or transcript caches.
    unavailable = tmp_path / "unavailable"
    unavailable.touch()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRANSCRIPT_", "GROQ_", "VOXHELM_"))
    }
    env.update(PATH=str(tmp_path), TRANSCRIPT_HOME=str(unavailable))

    def run(*args):
        return subprocess.run(
            [executable, *args], env=env, capture_output=True, text=True, timeout=15
        )

    return run


@pytest.mark.parametrize(
    "fmt, converter",
    [
        ("podlove", single_track.convert_dote_to_podlove),
        ("vtt", single_track.convert_to_webvtt),
        ("srt", single_track.convert_to_srt),
        ("txt", single_track.convert_to_plaintext),
    ],
)
def test_export_matches_converter(tmp_path, source, export, fmt, converter):
    expected = tmp_path / "expected"
    target = tmp_path / "edited export"
    converter(source, expected)
    target.write_bytes(b"old")
    result = export(source, "--format", fmt, target)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(target)
    assert target.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("kind", ["invalid", "missing", "unknown-format", "directory"])
def test_export_file_errors(tmp_path, source, export, kind):
    target = tmp_path / "output"
    target.write_bytes(b"previous")
    if kind == "invalid":
        source.write_text('{"lines": null}')
    elif kind == "missing":
        source.unlink()
    destination = tmp_path if kind == "directory" else target
    fmt = "unknown" if kind == "unknown-format" else "txt"
    result = export(source, "--format", fmt, destination)
    assert result.returncode == (2 if kind == "unknown-format" else 1)
    assert (fmt if kind == "unknown-format" else str(source)) in result.stderr
    assert "Traceback" not in result.stderr
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "kind",
    [
        "same",
        "hardlink",
        "symlink",
        "missing-dir-dotdot",
        "missing-dir-dotdot-hardlink",
    ],
)
def test_export_refuses_source_alias(tmp_path, source, export, kind):
    original = source.read_bytes()
    target = tmp_path / "alias"
    if kind == "same":
        target = source
    elif kind == "missing-dir-dotdot":
        target = tmp_path / "new-directory" / ".." / source.name
    elif kind == "missing-dir-dotdot-hardlink":
        (tmp_path / "linked").hardlink_to(source)
        target = tmp_path / "new-directory" / ".." / "linked"
    elif kind == "hardlink":
        target.hardlink_to(source)
    else:
        target.symlink_to(source)
    result = export(source, "--format", "txt", target)
    assert result.returncode == 1
    assert "distinct from the source" in result.stderr
    if kind.startswith("missing-dir-dotdot"):
        assert not (tmp_path / "new-directory").exists()
    else:
        assert target.samefile(source)
    assert source.read_bytes() == original


def test_uncertain_publication_has_its_own_exit_status(
    tmp_path, source, monkeypatch, capsys
):
    target = tmp_path / "out.txt"

    def publish_then_fail_sync(dote_path, output_path):
        output_path.write_text("new")
        raise PublicationUncertainError(output_path, output_path.parent)

    monkeypatch.setattr(dote_export, "convert_to_plaintext", publish_then_fail_sync)
    monkeypatch.setattr(
        sys, "argv", ["dote-export", str(source), "--format", "txt", str(target)]
    )

    assert dote_export.export_cli() == 3
    assert "may not survive a crash" in capsys.readouterr().err
    assert target.read_text() == "new"


def test_export_refuses_case_alias_on_case_insensitive_volume(tmp_path, source, export):
    upper = tmp_path / source.name.upper()
    if not upper.exists():
        pytest.skip("case-sensitive file system")
    original = source.read_bytes()
    result = export(
        source, "--format", "txt", tmp_path / "new-directory" / ".." / upper.name
    )
    assert result.returncode == 1
    assert "distinct from the source" in result.stderr
    assert source.read_bytes() == original
