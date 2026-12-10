"""Export a local DOTe transcript without starting the transcription pipeline."""

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from functools import partial
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, TextIO

from . import display_path
from .safe_io import (
    PublicationUncertainError,
    atomic_output,
    regular_file_blocks,
    write_complete,
    write_text_atomic,
)
from .transcript_validation import _format_timecode, _iter_dote_file_cues


class _ExportCue(NamedTuple):
    start_ms: int
    end_ms: int
    speaker: str
    text: str

    @property
    def subtitle_end_ms(self) -> int:
        # Rounded endpoints can coincide. Subtitles display these cues for 1 ms.
        return max(self.end_ms, self.start_ms + 1)


def _clip_subtitles(
    cues: Iterable[_ExportCue], start_ms: int, end_ms: int
) -> Iterator[_ExportCue]:
    for cue in cues:
        start = max(start_ms, cue.start_ms)
        end = min(end_ms, cue.subtitle_end_ms)
        if start < end:
            yield cue._replace(start_ms=start - start_ms, end_ms=end - start_ms)


def _offset_subtitles(
    cues: Iterable[_ExportCue], offset_ms: int
) -> Iterator[_ExportCue]:
    for cue in cues:
        end = cue.subtitle_end_ms + offset_ms
        if end > 0:
            yield cue._replace(start_ms=max(0, cue.start_ms + offset_ms), end_ms=end)


def _load_export_cues(
    dote_path: Path, *, max_lines: int | None = None
) -> tuple[_ExportCue, ...]:
    cues = _iter_dote_file_cues(dote_path, max_lines=max_lines)
    return tuple(
        _ExportCue(
            start_ms,
            end_ms,
            line.get("speakerDesignation", ""),
            line["text"],
        )
        for line, start_ms, end_ms in cues
    )


def _load_standalone_export_cues(
    dote_path: Path, output_path: Path
) -> tuple[_ExportCue, ...]:
    cues = _load_export_cues(dote_path)
    # realpath resolves symlinks of existing components and applies ".." after
    # missing ones as the later mkdir will, so "new/../source" is caught too.
    # File identity then also catches hardlinks and case-insensitive names.
    try:
        aliases_source = dote_path.samefile(os.path.realpath(output_path))
    except FileNotFoundError:
        aliases_source = False
    if aliases_source:
        raise ValueError("DOTe export requires a destination distinct from the source.")
    return cues


def convert_dote_to_podlove(dote_path: Path, podlove_path: Path) -> None:
    _write_podlove(_load_standalone_export_cues(dote_path, podlove_path), podlove_path)


def _write_podlove(cues: tuple[_ExportCue, ...], podlove_path: Path) -> None:
    transcripts = []
    for cue in cues:
        transcript = {
            "start": _format_timecode(cue.start_ms, separator="."),
            "start_ms": cue.start_ms,
            "end": _format_timecode(cue.end_ms, separator="."),
            "end_ms": cue.end_ms,
            "speaker": cue.speaker,
            "voice": "",  # assuming no voice data is available
            "text": cue.text,
        }
        transcripts.append(transcript)

    write_text_atomic(podlove_path, json.dumps({"transcripts": transcripts}))


def convert_to_webvtt(dote_path: Path, vtt_path: Path) -> None:
    """Converts DOTe format to WebVTT format."""
    _write_webvtt(_load_standalone_export_cues(dote_path, vtt_path), vtt_path)


def _timed_cue_text(cue: _ExportCue) -> str | None:
    """Cue text for timed text formats, or ``None`` when nothing is visible.

    A blank line ends a cue in WebVTT and SRT, so blank lines inside the text
    collapse and NUL characters are replaced.
    """
    text = cue.text.replace("\0", "\ufffd")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n(?:[ \t]*\n)+", "\n", text).strip("\n")
    return text if text.strip() else None


def _cue_span(cue: _ExportCue, *, separator: str) -> str:
    start_time = _format_timecode(cue.start_ms, separator=separator)
    end_time = _format_timecode(cue.subtitle_end_ms, separator=separator)
    return f"{start_time} --> {end_time}"


def _write_webvtt(cues: Iterable[_ExportCue], vtt_path: Path) -> None:
    _write_subtitles(_render_webvtt, cues, vtt_path)


def _subtitle_speaker(cue: _ExportCue) -> str:
    return " ".join(cue.speaker.replace("\0", "\ufffd").split())


def _render_webvtt(
    cues: Iterable[_ExportCue], target: TextIO, *, speaker_labels: bool = False
) -> None:
    write_complete(target.write, "WEBVTT\n")
    for cue in cues:
        text = _timed_cue_text(cue)
        if text is None:
            continue
        span = _cue_span(cue, separator=".")
        text = escape(text, quote=False)
        if speaker_labels and (speaker := _subtitle_speaker(cue)):
            label = escape(speaker, quote=False)
            # A label ending in "-" would form "-->" with the closing ">".
            # Parsers strip the annotation, so the space keeps the label intact.
            if label.endswith("-"):
                label += " "
            text = f"<v {label}>{text}</v>"
        write_complete(target.write, f"\n{span}\n{text}\n")


def convert_to_srt(dote_path: Path, srt_path: Path) -> None:
    """Converts DOTe format to SubRip (SRT) format."""
    _write_srt(_load_standalone_export_cues(dote_path, srt_path), srt_path)


def _write_srt(cues: Iterable[_ExportCue], srt_path: Path) -> None:
    _write_subtitles(_render_srt, cues, srt_path)


def _write_subtitles(
    render: Callable[[Iterable[_ExportCue], TextIO], None],
    cues: Iterable[_ExportCue],
    destination: Path,
) -> None:
    with atomic_output(destination) as temporary:
        with temporary.open("x", encoding="utf-8") as target:
            render(cues, target)


# Some SRT players interpret HTML tags, brace-delimited codes and backslash escapes.
_SRT_LABEL_PUNCTUATION = str.maketrans("<>{}\\", "＜＞｛｝＼")


def _render_srt(
    cues: Iterable[_ExportCue], target: TextIO, *, speaker_labels: bool = False
) -> None:
    number = 0
    for cue in cues:
        text = _timed_cue_text(cue)
        if text is None:
            continue
        # Any line that looks blank ends an SRT cue in common parsers.
        text = "\n".join(line for line in text.split("\n") if line.strip())
        if speaker_labels and (speaker := _subtitle_speaker(cue)):
            text = f"{speaker.translate(_SRT_LABEL_PUNCTUATION)}: {text}"
        number += 1
        separator = "\n" if number > 1 else ""
        span = _cue_span(cue, separator=",")
        write_complete(target.write, f"{separator}{number}\n{span}\n{text}\n")


def convert_to_plaintext(dote_path: Path, plaintext_path: Path) -> None:
    """Converts DOTe format to plain text."""
    _write_plaintext(
        _load_standalone_export_cues(dote_path, plaintext_path), plaintext_path
    )


def _write_plaintext(cues: tuple[_ExportCue, ...], plaintext_path: Path) -> None:
    with atomic_output(plaintext_path) as temporary:
        with temporary.open("x", encoding="utf-8", newline="") as target:
            for index, cue in enumerate(cues):
                if index and not cues[index - 1].text.endswith(("\r", "\n")):
                    write_complete(target.write, os.linesep)
                write_complete(target.write, cue.text)


def convert_to_notes(dote_path: Path, notes_path: Path) -> None:
    cues = _load_standalone_export_cues(dote_path, notes_path)
    with atomic_output(notes_path) as temporary:
        with temporary.open("x", encoding="utf-8", newline="") as target:
            for index, cue in enumerate(cues):
                if index:
                    write_complete(target.write, "\n")
                timestamp = _format_timecode(cue.start_ms, separator=".")
                # Keep the header on one line even if the designation has line breaks.
                speaker = " ".join(cue.speaker.split()) if cue.speaker else ""
                speaker = f" {speaker}" if speaker else ""
                write_complete(target.write, f"[{timestamp}]{speaker}\n")
                write_complete(target.write, cue.text)
                if not cue.text.endswith("\n"):
                    write_complete(target.write, "\n")


def _check_subtitles(
    render: Callable[[Iterable[_ExportCue], TextIO], None],
    cues: Iterable[_ExportCue],
    destination: Path,
) -> int:
    with TemporaryDirectory() as directory:
        rendered = Path(directory) / "expected"
        with rendered.open("x", encoding="utf-8") as scratch:
            render(cues, scratch)
        with rendered.open("rb") as expected:
            try:
                with closing(regular_file_blocks(destination)) as blocks:
                    # Read to the end so the stability check after the last block runs.
                    matches = True
                    for block in blocks:
                        matches = matches and expected.read(len(block)) == block
            except FileNotFoundError:
                print(f"Missing: {display_path(destination)}")
                return 5
            matches = matches and not expected.read(1)
    if matches:
        print(f"Up to date: {display_path(destination)}")
        return 0
    print(f"Differs: {display_path(destination)}")
    return 4


def reading_speed_cli() -> int:
    parser = argparse.ArgumentParser(
        description="Check subtitle reading speed in a DOTe transcript."
    )
    parser.add_argument("source", type=Path, help="Edited DOTe JSON file")
    parser.add_argument(
        "--max-cps",
        type=float,
        required=True,
        help="Maximum non-whitespace characters per second",
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_cps) or args.max_cps <= 0:
        parser.error("--max-cps must be positive and finite")
    try:
        cues = _load_export_cues(args.source)
    except (OSError, ValueError, RuntimeError) as exc:
        print(
            f"Cannot check {display_path(args.source)}: {display_path(exc)}",
            file=sys.stderr,
        )
        return 1

    violations = 0
    for cue in cues:
        text = _timed_cue_text(cue)
        if text is None:
            continue
        characters = sum(not char.isspace() for char in text)
        duration_ms = cue.subtitle_end_ms - cue.start_ms
        speed = characters * 1000 / duration_ms
        if speed > args.max_cps:
            start = _format_timecode(cue.start_ms, separator=".")
            print(
                f"{start}  {speed} characters/s ({characters} characters in {duration_ms} ms)"
            )
            violations += 1
    print(f"Cues above limit: {violations}")
    return 4 if violations else 0


def export_cli() -> int:
    converters = {
        "podlove": convert_dote_to_podlove,
        "vtt": convert_to_webvtt,
        "srt": convert_to_srt,
        "txt": convert_to_plaintext,
        "notes": convert_to_notes,
    }
    parser = argparse.ArgumentParser(description="Export a local DOTe JSON transcript.")
    parser.add_argument("source", type=Path, help="Edited DOTe JSON file")
    parser.add_argument("--format", required=True, choices=converters)
    parser.add_argument("destination", type=Path, help="File to write")
    parser.add_argument(
        "--clip-ms",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="VTT/SRT only: export from START (inclusive) to END (exclusive) in "
        "milliseconds, with timestamps relative to START",
    )
    parser.add_argument(
        "--offset-ms",
        type=int,
        metavar="MS",
        help="VTT/SRT only: shift timestamps by signed milliseconds after clipping",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare an existing SRT/VTT file byte for byte with this renderer's output.",
    )
    parser.add_argument(
        "--speaker-labels",
        action="store_true",
        help="Include DOTe speaker designations in VTT voice tags or SRT text prefixes.",
    )
    args = parser.parse_args()
    if args.speaker_labels and args.format not in {"vtt", "srt"}:
        parser.error("--speaker-labels requires --format vtt or srt")
    if args.offset_ms is not None and args.format not in {"vtt", "srt"}:
        parser.error("--offset-ms requires --format vtt or srt")
    if args.check and args.format not in {"vtt", "srt"}:
        parser.error("--check requires --format vtt or srt")
    if args.clip_ms is not None:
        if args.format not in {"vtt", "srt"}:
            parser.error("--clip-ms requires --format vtt or srt")
        start, end = args.clip_ms
        if not 0 <= start < end:
            parser.error("--clip-ms requires 0 <= START < END")
    try:
        if args.format not in {"vtt", "srt"}:
            converters[args.format](args.source, args.destination)
        else:
            # A check never writes, so it needs no guard against replacing the source.
            cues: Iterable[_ExportCue] = (
                _load_export_cues(args.source)
                if args.check
                else _load_standalone_export_cues(args.source, args.destination)
            )
            if args.clip_ms is not None:
                cues = _clip_subtitles(cues, start, end)
            if args.offset_ms:
                cues = _offset_subtitles(cues, args.offset_ms)
            render = partial(
                _render_webvtt if args.format == "vtt" else _render_srt,
                speaker_labels=args.speaker_labels,
            )
            if args.check:
                return _check_subtitles(render, cues, args.destination)
            _write_subtitles(render, cues, args.destination)
    except PublicationUncertainError as exc:
        # The export already replaced the destination; only its durability is unknown.
        print(
            f"Exported {display_path(args.destination)}, but it may not survive a crash: "
            f"{display_path(exc)}",
            file=sys.stderr,
        )
        return 3
    except (OSError, ValueError, RuntimeError) as exc:
        print(
            f"Cannot export {display_path(args.source)} to {display_path(args.destination)}: {display_path(exc)}",
            file=sys.stderr,
        )
        return 1
    print(display_path(args.destination))
    return 0
