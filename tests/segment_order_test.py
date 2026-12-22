"""Transcript order is admitted consistently before any publication."""

import json

import pytest

from podcast_transcript import single_track
from podcast_transcript.transcript_validation import (
    format_dote_timecode,
    parse_dote_timecode,
    validate_segments,
    load_whisper_transcript,
)
from single_track_test import RecordingBackend


def raw(starts):
    return [
        {"start": start, "end": start + 10, "text": f"synthetic {i}"}
        for i, start in enumerate(starts)
    ]


def dote(starts):
    # Build directly so raw admission does not mask cached DOTe admission.
    return {
        "lines": [
            {
                "startTime": f"00:00:{start:02},000",
                "endTime": f"00:00:{start + 10:02},000",
                "speakerDesignation": str(i),
                "text": f"synthetic {i}",
            }
            for i, start in enumerate(starts)
        ]
    }


def test_raw_and_cached_raw_refuse_decreasing_starts(tmp_path):
    segments = raw([5, 1])
    with pytest.raises(ValueError, match="segment 2"):
        validate_segments(segments)
    path = tmp_path / "chunk_000.json"
    path.write_text(json.dumps({"segments": segments}))
    with pytest.raises(ValueError, match="chunk_000.json.*segment 2"):
        load_whisper_transcript(path)


@pytest.mark.parametrize(
    "converter",
    [
        single_track.convert_to_webvtt,
        single_track.convert_to_srt,
        single_track.convert_dote_to_podlove,
        single_track.convert_to_plaintext,
    ],
)
def test_dote_export_refuses_decreasing_starts_before_write(tmp_path, converter):
    source, target = tmp_path / "cached.dote.json", tmp_path / "export"
    source.write_text(json.dumps(dote([5, 1])))
    target.write_bytes(b"previous")
    with pytest.raises(ValueError, match="line 2"):
        converter(source, target)
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("starts", [[1, 1, 2], [1, 2, 3], []])
def test_equal_starts_and_overlaps_keep_text_and_speaker_order(tmp_path, starts):
    validate_segments(raw(starts))
    source, target = tmp_path / "source.dote.json", tmp_path / "out.json"
    source.write_text(json.dumps(dote(starts)))
    single_track.convert_dote_to_podlove(source, target)
    rows = json.loads(target.read_text())["transcripts"]
    assert [row["speaker"] for row in rows] == [str(i) for i in range(len(starts))]
    assert [row["text"] for row in rows] == [
        f"synthetic {i}" for i in range(len(starts))
    ]


def combine(tmp_path, chunks, durations):
    paths = []
    for index, lines in enumerate(chunks):
        path = tmp_path / f"chunk_{index:03}.dote.json"
        path.write_text(
            json.dumps(
                {
                    "lines": [
                        {
                            "startTime": format_dote_timecode(start),
                            "endTime": format_dote_timecode(end),
                            "speakerDesignation": "",
                            "text": text,
                        }
                        for start, end, text in lines
                    ]
                }
            )
        )
        paths.append(path)
    target = tmp_path / "combined.json"
    single_track.combine_dote_chunks(paths, target, durations)
    return [
        (
            parse_dote_timecode(line["startTime"]),
            parse_dote_timecode(line["endTime"]),
            line["text"],
        )
        for line in json.loads(target.read_text())["lines"]
    ]


def test_cues_past_the_end_of_a_chunk_do_not_reach_into_the_next(tmp_path):
    # Whisper pads the last window to 30 seconds and can place cues in it.
    assert combine(
        tmp_path,
        [
            [
                (0, 9_000, "first"),
                (9_000, 30_000, "last words"),
                (24_000, 30_000, " "),
                (25_000, 30_000, "after the audio"),
            ],
            [(500, 2_000, "second"), (2_500, 30_000, "end")],
        ],
        [10.0, 3.0],
    ) == [
        (0, 9_000, "first"),
        (9_000, 10_000, "last words"),
        (10_000, 10_000, "after the audio"),
        (10_500, 12_000, "second"),
        (12_500, 40_000, "end"),
    ]


def test_empty_cues_inside_the_chunk_audio_are_kept(tmp_path):
    lines = [(0, 1_000, "a"), (1_000, 2_000, ""), (2_000, 3_000, "b")]
    assert combine(tmp_path, [lines, []], [10, 10]) == lines


def test_episode_with_cues_past_the_chunk_audio_is_published(episode, monkeypatch):
    store, _ = episode  # Each chunk lasts 1.0006 seconds.
    backend = RecordingBackend("new", "unused")

    def infer(chunk, target):
        segments = [
            {"start": 0, "end": 1, "text": "words"},
            {"start": 24, "end": 30, "text": ""},
        ]
        target.write_text(json.dumps({"segments": segments}))

    monkeypatch.setattr(backend, "transcribe", infer)
    paths = single_track.transcribe(store.url, backend)
    assert paths["plain text"].read_text() == "words\nwords\n"


def test_invalid_backend_order_preserves_previous_generation(episode, monkeypatch):
    store, previous = episode
    backend = RecordingBackend("new", "unused")

    def infer(chunk, target):
        target.write_text(json.dumps({"segments": raw([5, 1])}))

    monkeypatch.setattr(backend, "transcribe", infer)
    with pytest.raises(ValueError, match="segment 2"):
        single_track.transcribe(store.url, backend)
    assert all(
        (store.podcast_dir / p).read_bytes() == value for p, value in previous.items()
    )


def test_raw_chunk_with_unpaired_surrogate_is_refused_before_dote(tmp_path):
    segments = raw([0, 1])
    segments[1]["text"] = "synthetic\ud800text"
    with pytest.raises(ValueError, match=r"^Invalid transcript segment 2: .*scalar"):
        validate_segments(segments)
    chunk = tmp_path / "chunk_000.json"
    chunk.write_text(json.dumps({"segments": segments}))
    with pytest.raises(
        ValueError, match=r"^chunk_000\.json: Invalid transcript segment 2: "
    ) as error:
        single_track.whisper_text_chunks_to_dote([chunk])
    assert "synthetic" not in str(error.value)
    assert not chunk.with_suffix(".dote.json").exists()


def test_raw_segment_text_keeps_paired_non_bmp_characters():
    segments = raw([0])
    segments[0]["text"] = "hello \U0001f30d"
    validate_segments(segments)


def test_cached_whisper_rejects_unpaired_surrogate_in_top_level_text(tmp_path):
    chunk = tmp_path / "chunk_000.json"
    chunk.write_text(json.dumps({"segments": raw([0]), "text": "synthetic\ud800"}))

    with pytest.raises(
        ValueError, match=r"^chunk_000\.json: .*top-level text.*Unicode scalar values"
    ) as error:
        load_whisper_transcript(chunk)

    assert "synthetic" not in str(error.value)


@pytest.mark.parametrize(
    "optional_fields", [{}, {"text": ""}, {"text": "hello \U0001f30d"}]
)
def test_cached_whisper_accepts_valid_optional_top_level_text(
    tmp_path, optional_fields
):
    chunk = tmp_path / "chunk_000.json"
    data = {"segments": raw([0]), **optional_fields}
    chunk.write_text(json.dumps(data))

    assert load_whisper_transcript(chunk) == data
