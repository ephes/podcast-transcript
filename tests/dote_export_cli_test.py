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
def run_cli(tmp_path):
    # A regular file cannot hold settings, models or transcript caches.
    unavailable = tmp_path / "unavailable"
    unavailable.touch()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRANSCRIPT_", "GROQ_", "VOXHELM_"))
    }
    env.update(PATH=str(tmp_path), TRANSCRIPT_HOME=str(unavailable))

    def run(command, *args):
        executable = shutil.which(command, path=sysconfig.get_path("scripts"))
        assert executable is not None, "install the project's CLI before testing"
        return subprocess.run(
            [executable, *args], env=env, capture_output=True, text=True, timeout=15
        )

    return run


@pytest.fixture
def export(run_cli):
    return lambda *args: run_cli("dote-export", *args)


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


def test_notes_keep_one_absolute_timestamp_per_cue(tmp_path, source, export):
    cues = [
        {"startTime": start, "endTime": start, "text": text, **speaker}
        for start, text, speaker in [
            ("00:59:59,999", "One more thing…", {"speakerDesignation": "Zoë"}),
            ("01:00:00,125", "Über den Fluss.\nWeiter?", {"speakerDesignation": "Zoë"}),
            ("01:00:00,125", "Ja!", {"speakerDesignation": ""}),
            ("01:00:01,000", "Danke.", {}),
            ("01:00:02,000", "Gern.", {"speakerDesignation": " Zoë\nLee "}),
            ("01:00:03,000", "Tschüss.", {"speakerDesignation": "\n"}),
        ]
    ]
    source.write_text(json.dumps({"lines": cues}))
    target = tmp_path / "notes.txt"
    result = export(source, "--format", "notes", target)
    assert result.returncode == 0, result.stderr
    assert target.read_text(encoding="utf-8") == (
        "[00:59:59.999] Zoë\nOne more thing…\n\n"
        "[01:00:00.125] Zoë\nÜber den Fluss.\nWeiter?\n\n"
        "[01:00:00.125]\nJa!\n\n"
        "[01:00:01.000]\nDanke.\n\n"
        "[01:00:02.000] Zoë Lee\nGern.\n\n"
        "[01:00:03.000]\nTschüss.\n"
    )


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


@pytest.fixture
def clip_source(source):
    rows = [
        ("08,000", "10,000", "Before"),
        ("09,000", "11,000", "Left"),
        ("11,100", "11,200", " "),
        ("11,500", "13,000", "Right"),
        ("11,999", "11,999", "Rounded"),
        ("12,000", "12,000", "At end"),
        ("12,000", "13,000", "After"),
    ]
    lines = [
        {"startTime": f"00:00:{start}", "endTime": f"00:00:{end}", "text": text}
        for start, end, text in rows
    ]
    source.write_text(json.dumps({"lines": lines}))
    return source


@pytest.mark.parametrize(
    "fmt, expected",
    [
        (
            "vtt",
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nLeft\n\n"
            "00:00:01.500 --> 00:00:02.000\nRight\n\n"
            "00:00:01.999 --> 00:00:02.000\nRounded\n",
        ),
        (
            "srt",
            "1\n00:00:00,000 --> 00:00:01,000\nLeft\n\n"
            "2\n00:00:01,500 --> 00:00:02,000\nRight\n\n"
            "3\n00:00:01,999 --> 00:00:02,000\nRounded\n",
        ),
    ],
)
def test_clip_subtitles(tmp_path, clip_source, export, fmt, expected):
    target = tmp_path / "out"
    result = export(clip_source, "--format", fmt, "--clip-ms", "10000", "12000", target)
    assert result.returncode == 0, result.stderr
    assert target.read_text() == expected


@pytest.mark.parametrize(
    "fmt, bounds",
    [
        ("vtt", ["-1", "2"]),
        ("srt", ["1", "1"]),
        ("srt", ["3", "2"]),
        ("vtt", ["1.5", "2"]),
        ("vtt", ["1"]),
        ("txt", ["0", "1"]),
        ("podlove", ["0", "1"]),
    ],
)
def test_invalid_clip_preserves_destination(tmp_path, clip_source, export, fmt, bounds):
    target = tmp_path / "out"
    target.write_bytes(b"previous")
    result = export(clip_source, "--format", fmt, target, "--clip-ms", *bounds)
    assert result.returncode == 2
    assert "--clip-ms" in result.stderr
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("fmt, expected", [("vtt", "WEBVTT\n"), ("srt", "")])
def test_clip_without_cues_writes_an_empty_export(
    tmp_path, clip_source, export, fmt, expected
):
    target = tmp_path / "out"
    result = export(clip_source, "--format", fmt, "--clip-ms", "20000", "30000", target)
    assert result.returncode == 0, result.stderr
    assert target.read_text() == expected


@pytest.mark.parametrize(
    "fmt, clip, field, value",
    [
        ("srt", [], "text", "Corrected"),
        ("vtt", ["--clip-ms", "1000", "3000"], "startTime", "00:00:01,010"),
    ],
)
def test_check_subtitles(tmp_path, source, export, fmt, clip, field, value):
    target = tmp_path / "subtitles" / fmt
    args = [source, "--format", fmt, *clip, target]

    def check(code, message):
        original = source.read_bytes()
        previous = target.read_bytes() if target.exists() else None
        result = export(*args, "--check")
        assert result.returncode == code, result.stderr
        assert result.stdout.strip() == f"{message}: {target}"
        assert source.read_bytes() == original
        if previous is None:
            assert not target.parent.exists()
        else:
            assert target.read_bytes() == previous

    check(5, "Missing")
    assert export(*args).returncode == 0
    check(0, "Up to date")
    transcript = json.loads(source.read_text())
    transcript["lines"][0][field] = value
    source.write_text(json.dumps(transcript))
    check(4, "Differs")
    assert export(*args).returncode == 0
    check(0, "Up to date")


def test_check_through_missing_directory_reports_missing(tmp_path, source, export):
    target = tmp_path / "absent" / ".." / source.name
    original = source.read_bytes()
    result = export(source, "--format", "srt", target, "--check")
    assert result.returncode == 5, result.stderr
    assert result.stdout.strip() == f"Missing: {target}"
    assert source.read_bytes() == original
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("fmt", ["txt", "podlove"])
def test_check_rejects_other_formats(tmp_path, source, export, fmt):
    target = tmp_path / "out"
    result = export(source, "--format", fmt, target, "--check")
    assert result.returncode == 2
    assert "--check requires" in result.stderr
    assert not target.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_check_with_write_and_search_only_tempdir(
    tmp_path, source, monkeypatch, capsys
):
    target = tmp_path / "out.vtt"
    dote_export.convert_to_webvtt(source, target)
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o300)
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    monkeypatch.setattr(
        sys,
        "argv",
        ["dote-export", str(source), "--format", "vtt", str(target), "--check"],
    )
    try:
        assert dote_export.export_cli() == 0
        assert "Up to date" in capsys.readouterr().out
    finally:
        scratch.chmod(0o700)


@pytest.mark.parametrize("fmt", ["vtt", "srt"])
@pytest.mark.parametrize("clipped", [False, True])
def test_subtitle_speaker_labels(tmp_path, source, export, fmt, clipped):
    rows = [
        ({"speakerDesignation": "A"}, "Hello & hi"),
        ({"speakerDesignation": " B\\Name\r\n\n <i>&{}\0 "}, "Second"),
        ({}, "Third"),
        ({"speakerDesignation": " \t"}, "Fourth"),
        ({"speakerDesignation": "Skipped"}, " "),
    ]
    source.write_text(
        json.dumps(
            {
                "lines": [
                    {
                        "startTime": f"00:00:0{i},000",
                        "endTime": f"00:00:0{i + 1},000",
                        **label,
                        "text": text,
                    }
                    for i, (label, text) in enumerate(rows)
                ]
            }
        )
    )
    target = tmp_path / "subtitles"
    args = [source, "--format", fmt, target]
    if clipped:
        args.extend(["--clip-ms", "500", "3500"])
    result = export(*args, "--speaker-labels")
    assert result.returncode == 0, result.stderr
    blocks = target.read_text(encoding="utf-8").rstrip("\n").split("\n\n")
    if fmt == "vtt":
        assert blocks.pop(0) == "WEBVTT"
        expected = [
            "<v A>Hello &amp; hi</v>",
            "<v B\\Name &lt;i&gt;&amp;{}�>Second</v>",
        ]
    else:
        expected = ["A: Hello & hi", "B＼Name ＜i＞&｛｝�: Second"]
    second_span = (
        "00:00:00.500 --> 00:00:01.500" if clipped else "00:00:01.000 --> 00:00:02.000"
    )
    if fmt == "srt":
        second_span = second_span.replace(".", ",")
    assert second_span in blocks[1].splitlines()
    assert [block.splitlines()[-1] for block in blocks] == [
        *expected,
        "Third",
        "Fourth",
    ]
    assert export(*args, "--speaker-labels", "--check").returncode == 0
    assert export(*args, "--check").returncode == 4


@pytest.mark.parametrize("fmt", ["podlove", "txt", "notes"])
def test_speaker_labels_require_subtitles(tmp_path, source, export, fmt):
    target = tmp_path / "out"
    result = export(source, "--format", fmt, target, "--speaker-labels")
    assert result.returncode == 2
    assert "--speaker-labels requires" in result.stderr
    assert not target.exists()


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [("vtt", "<v Host-- >Hello --> there</v>"), ("srt", "Host--: Hello --> there")],
)
def test_speaker_label_ending_in_hyphens_keeps_the_cue(tmp_path, export, fmt, expected):
    source = tmp_path / "hyphen.dote.json"
    source.write_text(
        json.dumps(
            {
                "lines": [
                    {
                        "startTime": "00:00:00,000",
                        "endTime": "00:00:01,000",
                        "speakerDesignation": "Host--",
                        "text": "Hello --> there",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    target = tmp_path / "subtitles"
    result = export(source, "--format", fmt, target, "--speaker-labels")
    assert result.returncode == 0, result.stderr
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[-1].replace("--&gt;", "-->") == expected
    if fmt == "vtt":
        assert sum("-->" in line for line in lines) == 1


@pytest.mark.parametrize("fmt, separator", [("srt", ","), ("vtt", ".")])
@pytest.mark.parametrize(
    "offset, start, end",
    [("+1500", "02.500", "03.500"), ("-1500", "00.000", "00.500")],
)
def test_offset_subtitles(tmp_path, source, export, fmt, separator, offset, start, end):
    cue = {"startTime": "00:00:01,000", "endTime": "00:00:02,000", "text": "Hi"}
    ending_at_cut = {
        "startTime": "00:00:00,000",
        "endTime": "00:00:01,500",
        "text": "Intro",
    }
    source.write_text(json.dumps({"lines": [ending_at_cut, cue]}))
    target = tmp_path / "out"
    args = [source, "--format", fmt, target]
    result = export(*args, "--offset-ms", offset)
    assert result.returncode == 0, result.stderr
    span = f"00:00:{start} --> 00:00:{end}".replace(".", separator)
    rendered = target.read_text()
    assert span in rendered
    assert ("Intro" in rendered) == (offset == "+1500")
    assert export(*args, "--offset-ms", offset, "--check").returncode == 0
    assert export(*args, "--check").returncode == 4


def test_offset_after_clip_preserves_visible_millisecond(tmp_path, clip_source, export):
    target = tmp_path / "out"
    args = [
        clip_source,
        "--format",
        "srt",
        "--offset-ms",
        "-1999",
        "--clip-ms",
        "10000",
        "12000",
        target,
    ]
    result = export(*args)
    assert result.returncode == 0, result.stderr
    assert target.read_text() == (
        "1\n00:00:00,000 --> 00:00:00,001\nRight\n\n"
        "2\n00:00:00,000 --> 00:00:00,001\nRounded\n"
    )
    assert export(*args, "--check").returncode == 0


@pytest.mark.parametrize("fmt", ["notes", "txt", "podlove"])
def test_offset_rejects_other_formats(tmp_path, source, export, fmt):
    target = tmp_path / "out"
    target.write_bytes(b"previous")
    result = export(source, "--format", fmt, target, "--offset-ms", "0")
    assert result.returncode == 2
    assert "--offset-ms requires" in result.stderr
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("duration, expected_status", [(2, 0), (1, 4)])
def test_reading_speed_threshold(source, run_cli, duration, expected_status):
    line = {
        "startTime": "00:00:01,000",
        "endTime": f"00:00:0{1 + duration},000",
        "text": "a" * 30,
    }
    source.write_text(json.dumps({"lines": [line]}))
    original = source.read_bytes()
    result = run_cli("dote-reading-speed", source, "--max-cps", "15")
    assert result.returncode == expected_status, result.stderr
    expected = (
        [
            "00:00:01.000  30.0 characters/s (30 characters in 1000 ms)",
            "Cues above limit: 1",
        ]
        if expected_status
        else ["Cues above limit: 0"]
    )
    assert result.stdout.splitlines() == expected
    assert source.read_bytes() == original


def test_reading_speed_normalized_text_and_minimum_duration(source, run_cli):
    lines = [
        {
            "startTime": f"00:00:0{i},000",
            "endTime": f"00:00:0{i},000",
            "text": text,
            "speakerDesignation": "Host",
        }
        for i, text in enumerate(["", " \t", "e\u0301 \r\n\u00a0&", "🐍"])
    ]
    source.write_text(json.dumps({"lines": lines}))
    result = run_cli("dote-reading-speed", source, "--max-cps", "999.5")
    assert result.returncode == 4, result.stderr
    assert result.stdout.splitlines() == [
        "00:00:02.000  3000.0 characters/s (3 characters in 1 ms)",
        "00:00:03.000  1000.0 characters/s (1 characters in 1 ms)",
        "Cues above limit: 2",
    ]


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf", "unknown"])
def test_reading_speed_requires_positive_finite_limit(source, run_cli, limit):
    result = run_cli("dote-reading-speed", source, "--max-cps", limit)
    assert result.returncode == 2
    assert "--max-cps" in result.stderr


def test_reading_speed_invalid_source(source, run_cli):
    source.write_text('{"lines": null}')
    result = run_cli("dote-reading-speed", source, "--max-cps", "15")
    assert result.returncode == 1
    assert str(source) in result.stderr
    assert result.stdout == ""
