"""Convert raw Whisper chunk transcripts and combine them into the episode DOTe."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from .dote_export import _ExportCue, _load_export_cues
from .json_input import load_control_json
from .progress import print_progress
from .safe_io import (
    atomic_output,
    durable_unlink,
    read_regular_bounded,
    write_bytes_atomic,
    write_complete,
)
from .transcript_validation import (
    DOTE_MAX_MILLISECONDS,
    _iter_dote_file_cues,
    _read_transcript,
    exact_seconds,
    format_dote_timecode,
    load_dote,
    load_whisper_transcript,
    seconds_to_milliseconds,
    validate_dote,
    validate_segments,
)

# Bound both object overhead and all serialized content (including unknown fields).
COMBINED_MAX_LINES = 250_000
COMBINED_MAX_BYTES = 64 * 1024 * 1024


def whisper_to_dote(input_data):
    """Convert the Whisper JSON to DOTe format."""

    validate_segments(input_data)
    output_data = {"lines": []}
    for item in input_data:
        start_ms = seconds_to_milliseconds(item["start"])
        end_ms = seconds_to_milliseconds(item["end"])
        line = {
            "startTime": format_dote_timecode(start_ms),
            "endTime": format_dote_timecode(end_ms),
            "speakerDesignation": "",
            "text": item["text"].strip(),
        }
        output_data["lines"].append(line)
    return output_data


def whisper_text_chunks_to_dote(raw_text_chunks: list[Path]) -> list[Path]:
    """Transform the raw Whisper text chunks to DOTe format."""
    paths, _ = prepare_dote_chunks(raw_text_chunks)
    return paths


def prepare_dote_chunks(
    raw_text_chunks: list[Path],
) -> tuple[list[Path], dict[Path, dict[str, str]]]:
    """Convert raw chunks whose DOTe is not proven current by its receipt.

    Return the DOTe paths and the receipts still to be written. The caller writes
    them only after every export is refreshed, so a missing receipt repeats that.
    """
    dote_paths = []
    pending_receipts = {}
    for chunk in raw_text_chunks:
        dote_path = chunk.with_suffix(".dote.json")
        dote_paths.append(dote_path)
        receipt_path = chunk.with_suffix(".dote.receipt.json")
        raw = _read_transcript(chunk, "Raw transcript")
        raw_digest = hashlib.sha256(raw).hexdigest()
        whisper_transcript = load_whisper_transcript(chunk, snapshot=raw)
        del raw
        try:
            cached = load_control_json(receipt_path, expected_type=dict)
        except FileNotFoundError:
            cached = None
        if (
            cached is not None
            and cached.get("raw_sha256") == raw_digest
            and dote_path.exists()
        ):
            dote = _read_transcript(dote_path, "DOTe transcript")
            if cached.get("dote_sha256") == hashlib.sha256(dote).hexdigest():
                load_dote(dote_path, snapshot=dote)
                del dote
                continue
            del dote
        print_progress(f"Converting {chunk.name} to DOTe format")
        dote_transcript = whisper_to_dote(whisper_transcript["segments"])
        payload = json.dumps(dote_transcript).encode("utf-8")
        durable_unlink(receipt_path)
        write_bytes_atomic(dote_path, payload)
        pending_receipts[receipt_path] = {
            "raw_sha256": raw_digest,
            "dote_sha256": hashlib.sha256(payload).hexdigest(),
        }
    return dote_paths, pending_receipts


def _json_size(data: object) -> int:
    return sum(
        len(part.encode("utf-8")) for part in json.JSONEncoder().iterencode(data)
    )


def _check_combined_budget(lines: int, size: int) -> None:
    if lines > COMBINED_MAX_LINES or size > COMBINED_MAX_BYTES:
        raise ValueError("Combined transcript exceeds episode line/byte limit.")


def combine_dote_chunks(
    dote_chunks: list[Path], output_path: Path, chunk_durations: list[float]
) -> None:
    """
    Combine the DOTe chunks into a single DOTe file.

    Each chunk's timestamps are shifted by the summed audio durations of the
    chunks before it. Using the audio duration (and not the end of the last
    line) keeps trailing silence or music in a chunk from pulling every later
    timestamp early.

    Whisper pads the last window of a chunk to 30 seconds and can place cues in
    that padding. Cues before another chunk therefore end with their own audio;
    empty ones that start after it are dropped.
    """
    if len(dote_chunks) != len(chunk_durations):
        raise ValueError(
            f"Got {len(dote_chunks)} DOTe chunks but {len(chunk_durations)} chunk durations"
        )
    if not dote_chunks:
        raise ValueError("Require at least one DOTe chunk to combine.")
    durations = []
    for position, duration in enumerate(chunk_durations, 1):
        try:
            durations.append(exact_seconds(duration))
        except ValueError:
            raise ValueError(
                f"Invalid chunk duration at position {position}."
            ) from None
    if len(dote_chunks) == 1:
        [source_dote_file] = dote_chunks
        try:
            snapshot = read_regular_bounded(
                source_dote_file,
                limit=COMBINED_MAX_BYTES,
                description=f"Combined transcript ({source_dote_file.name})",
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from None
        load_dote(source_dote_file, snapshot=snapshot, max_lines=COMBINED_MAX_LINES)
        print_progress(f"Copying {source_dote_file} to {output_path}")
        write_bytes_atomic(output_path, snapshot)
        return None

    print_progress(f"Combining {len(dote_chunks)} DOTe chunks into {output_path}")

    combined_lines: list[dict] = []
    size = _json_size({"lines": []})
    _check_combined_budget(0, size)
    # Keep decimal durations exact; round only the cumulative boundary.
    offset = Fraction(0)

    for position, (filename, chunk_duration) in enumerate(
        zip(dote_chunks, durations), 1
    ):
        offset_ms = round(offset * 1000)
        if offset_ms > DOTE_MAX_MILLISECONDS:
            raise ValueError(
                f"DOTe chunk offset at position {position} exceeds {DOTE_MAX_MILLISECONDS} milliseconds."
            )
        boundary_ms = (
            round((offset + chunk_duration) * 1000)
            if position < len(dote_chunks)
            else None
        )
        cues = _iter_dote_file_cues(
            filename, max_lines=COMBINED_MAX_LINES - len(combined_lines)
        )
        for cue_position, (line, start_ms, end_ms) in enumerate(cues, 1):
            start_ms += offset_ms
            end_ms += offset_ms
            if boundary_ms is not None:
                if start_ms >= boundary_ms and not line["text"].strip():
                    continue
                start_ms = min(start_ms, boundary_ms)
                end_ms = min(end_ms, boundary_ms)
            new_line = dict(line)
            try:
                new_line["startTime"] = format_dote_timecode(start_ms)
                new_line["endTime"] = format_dote_timecode(end_ms)
            except ValueError as exc:
                raise ValueError(
                    f"{filename.name}: Invalid DOTe line {cue_position}: {exc}"
                ) from None
            size += _json_size(new_line) + (2 if combined_lines else 0)
            _check_combined_budget(len(combined_lines) + 1, size)
            combined_lines.append(new_line)

        # Only a following chunk uses this cumulative duration.
        offset += chunk_duration

    combined = {"lines": combined_lines}
    validate_dote(combined)
    # Avoid a second episode-sized joined string after admission.
    with atomic_output(output_path) as temporary:
        with temporary.open("x", encoding="utf-8") as target:
            for piece in json.JSONEncoder().iterencode(combined):
                write_complete(target.write, piece)


def load_combined_cues(dote_path: Path) -> tuple[_ExportCue, ...]:
    """Read the cached combined DOTe of an episode for its derived exports."""
    try:
        return _load_export_cues(dote_path, max_lines=COMBINED_MAX_LINES)
    except ValueError as exc:
        raise ValueError(
            f"{exc} Correct or remove the cached combined DOTe and rerun."
        ) from None
