"""Transcript admission and cached timecodes, using synthetic artifacts only."""

import json
from types import SimpleNamespace

import httpx
import pytest

from podcast_transcript import (
    backends,
    dote_assembly,
    dote_export,
    single_track as track,
    transcript_validation,
)


INVALID_ENVELOPES = [
    [],
    None,
    {},
    {"text": "only"},
    {"segments": None},
    {"segments": {}},
    {"segments": [None]},
    {"segments": [{"start": 0, "end": 1}]},
    {"segments": [{"start": 0, "end": 1, "text": 42}]},
    {"segments": [], "text": []},
]


def backend(name):
    if name == "groq":
        return backends.Groq(api_key="fake", model_name=None, language="en", prompt="p")
    return backends.Voxhelm(
        api_base="https://voxhelm.test",
        api_key="fake",
        model_name=None,
        language=None,
        prompt=None,
    )


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
@pytest.mark.parametrize("invalid", INVALID_ENVELOPES)
def test_bad_success_never_published_then_retry_recovers(
    monkeypatch, tmp_path, name, invalid
):
    results = iter([invalid, {"segments": []}])
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, content=json.dumps(next(results)).encode()
                )
            ),
            **kw,
        ),
    )
    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"audio")
    out = chunk.with_suffix(".json")
    with pytest.raises(ValueError, match="Invalid transcript"):
        backend(name).transcribe(chunk, out)
    assert not out.exists()
    backend(name).transcribe(chunk, out)
    assert json.loads(out.read_text()) == {"segments": []}


@pytest.mark.parametrize("invalid", INVALID_ENVELOPES)
def test_invalid_raw_cache_is_rejected(monkeypatch, tmp_path, invalid):
    raw = tmp_path / "chunk.json"
    raw.write_text(json.dumps(invalid))

    def unexpected(*args):
        pytest.fail("cached data must be validated before proceeding")

    with pytest.raises(ValueError, match=r"chunk\.json.*Invalid transcript"):
        track.audio_chunks_to_text(
            SimpleNamespace(transcribe=unexpected), [raw.with_suffix(".mp3")]
        )
    assert not raw.with_suffix(".dote.json").exists()


def test_mlx_invalid_result_preserves_previous_transcript(fake_mlx, tmp_path):
    fake_mlx(
        """
        def transcribe(*args, **kwargs):
            return {"text": "only"}
        """
    )
    out = tmp_path / "chunk.json"
    out.write_text("old")
    with pytest.raises(ValueError, match="Invalid transcript"):
        backends.MLX(model_name=None).transcribe(tmp_path / "chunk.mp3", out)
    assert out.read_text() == "old"


@pytest.mark.parametrize(
    "start,end",
    [
        (True, 1),
        (0, False),
        ("0", 1),
        (0, "1"),
        (None, 1),
        (float("nan"), 1),
        (0, float("inf")),
        (-1, 1),
        (0, -1),
        (2, 1),
        (1e308, 1e308),
        (10**400, 10**400),
    ],
)
def test_segment_time_domain_prevents_dote_publication(tmp_path, start, end):
    raw = tmp_path / "chunk.json"
    raw.write_text(
        json.dumps({"segments": [{"start": start, "end": end, "text": "private"}]})
    )
    with pytest.raises(ValueError, match="segment 1") as error:
        track.whisper_text_chunks_to_dote([raw])
    assert len(str(error.value)) < 200
    assert "private" not in str(error.value)
    assert not raw.with_suffix(".dote.json").exists()
    with pytest.raises(ValueError, match="segment 1"):
        track.whisper_to_dote([{"start": start, "end": end, "text": "private"}])


def test_fractional_and_zero_length_segments(tmp_path):
    raw = tmp_path / "chunk.json"
    raw.write_text(
        json.dumps(
            {"segments": [{"start": 90000.0006, "end": 90000.0006, "text": " x "}]}
        )
    )
    [out] = track.whisper_text_chunks_to_dote([raw])
    line = json.loads(out.read_text())["lines"][0]
    assert line["startTime"] == line["endTime"] == "25:00:00,001"
    assert line["text"] == "x"


def dote(path, start, end, *, text="hello", speaker=""):
    path.write_text(
        json.dumps(
            {
                "lines": [
                    {
                        "startTime": start,
                        "endTime": end,
                        "text": text,
                        "speakerDesignation": speaker,
                    }
                ]
            }
        )
    )
    return path


def combine_one(source, out):
    track.combine_dote_chunks([source], out, [0])


def combine_multiple(source, out):
    track.combine_dote_chunks([source, source], out, [1, 1])


FORMAT_EXPORTERS = [
    track.convert_dote_to_podlove,
    track.convert_to_webvtt,
    track.convert_to_srt,
    track.convert_to_plaintext,
]
EXPORTERS = [combine_one, combine_multiple, *FORMAT_EXPORTERS]


@pytest.mark.parametrize("exporter", FORMAT_EXPORTERS)
@pytest.mark.parametrize(
    "alias_kind", ["same-path", "parent-component", "hard-link", "symlink"]
)
def test_standalone_export_rejects_source_alias(tmp_path, exporter, alias_kind):
    source = dote(tmp_path / "chunk.dote.json", "00:00:00,000", "00:00:01,000")
    original = source.read_bytes()

    distinct = tmp_path / "export"
    exporter(source, distinct)
    assert "hello" in distinct.read_text(encoding="utf-8")
    assert distinct.read_bytes() != original

    if alias_kind == "same-path":
        alias = source
    elif alias_kind == "parent-component":
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        alias = subdir / ".." / source.name
    else:
        alias = tmp_path / "alias"
        if alias_kind == "hard-link":
            alias.hardlink_to(source)
        else:
            alias.symlink_to(source)

    with pytest.raises(ValueError, match="destination distinct from the source"):
        exporter(source, alias)
    assert source.read_bytes() == original
    assert alias.samefile(source)


@pytest.mark.parametrize("exporter", EXPORTERS)
@pytest.mark.parametrize(
    "start,end",
    [
        ("00:99:00,000junk", "01:00:00,000"),
        ("00:00:60,000", "01:00:00,000"),
        ("00:60:00,000", "01:00:00,000"),
        ("00:00:00,1000", "01:00:00,000"),
        ("0:00:00,000", "01:00:00,000"),
        ("00:0:00,000", "01:00:00,000"),
        ("00:00:00,00", "01:00:00,000"),
        ("00:00:00,000\n", "01:00:00,000"),
        ("00:00:02,000", "00:00:01,000"),
        (None, "00:00:01,000"),
        ("00:00:00,000", "junk"),
    ],
)
def test_cached_timecode_rejected_before_each_publication(
    tmp_path, exporter, start, end
):
    source = dote(tmp_path / "chunk.dote.json", start, end)
    out = tmp_path / "out"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match=r"chunk\.dote\.json.*DOTe"):
        exporter(source, out)
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize("exporter", EXPORTERS)
def test_multiday_timecodes_supported_by_all_exports(tmp_path, exporter):
    source = dote(tmp_path / "chunk.dote.json", "125:00:00,001", "125:00:00,001")
    out = tmp_path / "out"
    exporter(source, out)
    assert out.exists()
    assert "hello" in out.read_text()


def test_podlove_reuses_validated_cue_times(tmp_path, monkeypatch, mocker):
    lines = []
    transcripts = []
    for index in range(512):
        start = f"000125:00:00,{index:03}"
        end = f"000125:00:00,{index + index % 2:03}"
        line = {"startTime": start, "endTime": end, "text": "Café &", "note": "ignored"}
        if index % 2:
            line["speakerDesignation"] = "Speaker A"
        lines.append(line)
        transcripts.append(
            {
                "start": f"125:00:00.{index:03}",
                "start_ms": 450_000_000 + index,
                "end": f"125:00:00.{index + index % 2:03}",
                "end_ms": 450_000_000 + index + index % 2,
                "speaker": line.get("speakerDesignation", ""),
                "voice": "",
                "text": "Café &",
            }
        )
    source = tmp_path / "chunk.dote.json"
    source.write_text(json.dumps({"lines": lines}))
    out = tmp_path / "out.podlove.json"
    parse = mocker.Mock(wraps=transcript_validation.parse_dote_timecode)
    monkeypatch.setattr(transcript_validation, "parse_dote_timecode", parse)

    track.convert_dote_to_podlove(source, out)

    expected = json.dumps({"transcripts": transcripts}).encode("utf-8")
    assert out.read_bytes() == expected
    assert parse.call_count == 2 * len(lines)

    lines[-1]["endTime"] = "invalid"
    source.write_text(json.dumps({"lines": lines}))
    write = mocker.spy(dote_export, "write_text_atomic")
    with pytest.raises(ValueError, match=r"chunk\.dote\.json.*Invalid DOTe"):
        track.convert_dote_to_podlove(source, out)
    write.assert_not_called()
    assert out.read_bytes() == expected


@pytest.mark.parametrize(
    "end",
    ["2501999792:59:00,992", "2501999793:00:00,000", "9" * 4300 + ":00:00,000"],
    ids=["one-millisecond-over", "next-hour", "4300-digit-hours"],
)
def test_dote_refuses_out_of_range_cue_before_podlove_export(tmp_path, end, mocker):
    source = dote(tmp_path / "chunk.dote.json", "00:00:00,000", end)
    out = tmp_path / "out.podlove.json"
    out.write_bytes(b"previous")
    write = mocker.spy(dote_export, "write_text_atomic")
    error = r"^chunk\.dote\.json: Invalid DOTe line 1: .*9007199254740991"

    with pytest.raises(ValueError, match=error):
        transcript_validation.load_dote(source)
    with pytest.raises(ValueError, match=error):
        track.convert_dote_to_podlove(source, out)
    write.assert_not_called()
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "milliseconds,timestamp",
    [
        (0, "00:00:00,000"),
        (450_000_001, "125:00:00,001"),
        (2**53 - 1, "2501999792:59:00,991"),
    ],
)
def test_format_dote_timecode_round_trips(milliseconds, timestamp):
    formatted = transcript_validation.format_dote_timecode(milliseconds)
    assert formatted == timestamp
    assert transcript_validation.parse_dote_timecode(formatted) == milliseconds


@pytest.mark.parametrize("milliseconds", [-1, True, 1.0, 2**53])
def test_format_dote_timecode_refuses_unrepresentable_values(milliseconds):
    with pytest.raises(ValueError, match="DOTe timecode"):
        transcript_validation.format_dote_timecode(milliseconds)


def test_webvtt_extends_zero_length_cue_at_dote_limit(tmp_path):
    timestamp = "2501999792:59:00,991"
    source = dote(tmp_path / "chunk.dote.json", timestamp, timestamp)
    out = tmp_path / "out.webvtt"

    track.convert_to_webvtt(source, out)

    assert "2501999792:59:00.991 --> 2501999792:59:00.992\n" in out.read_text()


@pytest.mark.parametrize(
    "timestamp,canonical,milliseconds",
    [
        ("125:00:00,001", "125:00:00.001", 450_000_001),
        ("0002501999792:59:00,991", "2501999792:59:00.991", 2**53 - 1),
    ],
)
def test_podlove_exports_in_range_millisecond_integers(
    tmp_path, timestamp, canonical, milliseconds
):
    source = dote(tmp_path / "chunk.dote.json", timestamp, timestamp)
    out = tmp_path / "out.podlove.json"

    track.convert_dote_to_podlove(source, out)

    [cue] = json.loads(out.read_bytes())["transcripts"]
    assert cue["start_ms"] == cue["end_ms"] == milliseconds
    assert cue["start"] == cue["end"] == canonical


def test_podlove_normalizes_equivalent_dote_timecodes(tmp_path):
    short = dote(tmp_path / "short.json", "00:01:02,003", "00:01:02,003")
    long = dote(tmp_path / "long.json", "00000:01:02,003", "0000:01:02,003")
    short_output = tmp_path / "short.podlove.json"
    long_output = tmp_path / "long.podlove.json"

    track.convert_dote_to_podlove(short, short_output)
    track.convert_dote_to_podlove(long, long_output)

    assert long_output.read_bytes() == short_output.read_bytes()
    [cue] = json.loads(long_output.read_bytes())["transcripts"]
    assert cue["start"] == cue["end"] == "00:01:02.003"
    assert cue["start_ms"] == cue["end_ms"] == 62_003


def test_raw_conversion_refuses_to_publish_out_of_range_dote_chunk(tmp_path):
    raw = tmp_path / "chunk.json"
    raw.write_text(
        json.dumps({"segments": [{"start": 0, "end": 10**13, "text": "synthetic"}]})
    )

    with pytest.raises(
        ValueError,
        match=r"chunk\.json: Invalid transcript segment 1: .*9007199254740991",
    ):
        track.whisper_text_chunks_to_dote([raw])
    assert not raw.with_suffix(".dote.json").exists()


@pytest.mark.parametrize("exporter", EXPORTERS)
@pytest.mark.parametrize(
    "fields", [{"text": "synthetic\ud800text"}, {"speaker": "synthetic\udfffname"}]
)
def test_dote_rejects_unpaired_surrogates_before_publication(
    tmp_path, exporter, fields, mocker
):
    source = dote(
        tmp_path / "chunk.dote.json", "00:00:00,000", "00:00:01,000", **fields
    )
    out = tmp_path / "out"
    out.write_bytes(b"previous")
    # Chunk assembly writes through dote_assembly, the format converters through dote_export.
    writers = [
        mocker.spy(module, name)
        for module in (dote_assembly, dote_export)
        for name in ("atomic_output", "write_bytes_atomic", "write_text_atomic")
        if hasattr(module, name)
    ]

    with pytest.raises(
        ValueError, match=r"^chunk\.dote\.json: Invalid DOTe line 1: .*\.$"
    ) as error:
        exporter(source, out)

    assert "synthetic" not in str(error.value)
    for writer in writers:
        writer.assert_not_called()
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize("exporter", EXPORTERS)
def test_dote_preserves_non_bmp_text_and_speaker_in_exports(tmp_path, exporter):
    text = "hello \U0001f30d"
    speaker = "voice \U0001f3a4"
    source = dote(
        tmp_path / "chunk.dote.json",
        "00:00:00,000",
        "00:00:01,000",
        text=text,
        speaker=speaker,
    )
    out = tmp_path / "out"

    exporter(source, out)

    rendered = out.read_text(encoding="utf-8")
    if exporter in (combine_one, combine_multiple):
        for line in json.loads(rendered)["lines"]:
            assert line["text"] == text
            assert line["speakerDesignation"] == speaker
    elif exporter is track.convert_dote_to_podlove:
        [line] = json.loads(rendered)["transcripts"]
        assert line["text"] == text
        assert line["speaker"] == speaker
    else:
        assert text in rendered.splitlines()


def test_whisper_cpp_invalid_times_preserve_raw_output(tmp_path):
    source = tmp_path / "cpp.json"
    source.write_text(
        json.dumps(
            {
                "transcription": [
                    {
                        "offsets": {"from": 0},
                        "timestamps": {"from": "00:00:02,000", "to": "00:00:01,000"},
                        "text": "private",
                    }
                ]
            }
        )
    )
    out = tmp_path / "raw.json"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match="segment 1"):
        backends.WhisperCpp().convert_output_format(source, out)
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize("exporter", EXPORTERS)
def test_dote_speaker_is_optional_but_must_be_string(tmp_path, exporter):
    source = dote(tmp_path / "chunk.dote.json", "00:00:00,000", "00:00:01,000")
    data = json.loads(source.read_text())
    del data["lines"][0]["speakerDesignation"]
    source.write_text(json.dumps(data))
    out = tmp_path / "out"
    exporter(source, out)
    original = out.read_bytes()
    if exporter is track.convert_dote_to_podlove:
        assert json.loads(original)["transcripts"][0]["speaker"] == ""
    data["lines"][0]["speakerDesignation"] = 42
    source.write_text(json.dumps(data))
    with pytest.raises(
        ValueError, match=r"chunk\.dote\.json.*line 1.*speakerDesignation"
    ):
        exporter(source, out)
    assert out.read_bytes() == original


def test_malformed_cache_errors_name_files(tmp_path):
    for name, load in [
        ("chunk_007.json", transcript_validation.load_whisper_transcript),
        ("chunk_007.dote.json", transcript_validation.load_dote),
    ]:
        path = tmp_path / name
        path.write_text("{")
        with pytest.raises(ValueError, match=name):
            load(path)


def test_whisper_admits_supplied_snapshot_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "raw.json"
    snapshot = b'{"segments":[]}'
    monkeypatch.setattr(
        transcript_validation, "LOCAL_TRANSCRIPT_MAX_BYTES", len(snapshot)
    )
    load = transcript_validation.load_whisper_transcript
    path.write_bytes(snapshot)
    expected = load(path)

    oversized = snapshot + b" "
    path.write_bytes(oversized)
    with pytest.raises(
        ValueError, match=r"Raw transcript \(chunk\.json\).*byte limit"
    ) as file_error:
        load(path, name="chunk.json")
    path.unlink()
    assert load(path, snapshot=snapshot) == expected

    class UndecodableSnapshot(bytes):
        def decode(self, *args, **kwargs):
            pytest.fail("oversized snapshot reached decoding")

    with pytest.raises(ValueError) as snapshot_error:
        load(path, name="chunk.json", snapshot=UndecodableSnapshot(oversized))
    assert str(snapshot_error.value) == str(file_error.value)


def test_cached_raw_transcript_refuses_symlink(tmp_path):
    target = tmp_path / "other.json"
    target.write_bytes(b'{"segments":[]}')
    raw = tmp_path / "chunk_000.json"
    raw.symlink_to(target)
    output = tmp_path / "episode.dote.json"
    output.write_bytes(b"previous")

    def unexpected(*args):
        pytest.fail("a refused raw cache must stop before transcription")

    with pytest.raises(ValueError, match=r"chunk_000\.json.*regular file"):
        track.audio_chunks_to_text(
            SimpleNamespace(transcribe=unexpected), [raw.with_suffix(".mp3")]
        )

    assert output.read_bytes() == b"previous"
    assert target.read_bytes() == b'{"segments":[]}'


def test_dote_admits_supplied_snapshot_before_cues(tmp_path, monkeypatch):
    path = tmp_path / "chunk.dote.json"
    snapshot = (
        b'{"lines":[{"text":"Cue","startTime":"00:00:00,000",'
        b'"endTime":"00:00:01,000"}]}'
    )
    monkeypatch.setattr(
        transcript_validation, "LOCAL_TRANSCRIPT_MAX_BYTES", len(snapshot)
    )
    load = transcript_validation.load_dote
    path.write_bytes(snapshot)
    expected = load(path, max_lines=1)

    oversized = snapshot + b" "
    path.write_bytes(oversized)
    with pytest.raises(ValueError, match=r"DOTe transcript .*byte limit") as file_error:
        load(path, max_lines=0)
    path.unlink()
    assert load(path, snapshot=snapshot, max_lines=1) == expected
    with pytest.raises(ValueError, match="episode line limit"):
        load(path, snapshot=snapshot, max_lines=0)

    def unexpected_parse(*args):
        pytest.fail("oversized snapshot reached JSON parsing")

    monkeypatch.setattr(transcript_validation, "loads_unique", unexpected_parse)
    with pytest.raises(ValueError) as snapshot_error:
        load(path, snapshot=oversized, max_lines=0)
    assert str(snapshot_error.value) == str(file_error.value)


def test_multichunk_dote_admits_bounded_files_before_json(tmp_path, monkeypatch):
    from podcast_transcript import transcript_validation

    first = tmp_path / "chunk_000.dote.json"
    second = tmp_path / "chunk_001.dote.json"
    output = tmp_path / "episode.dote.json"
    data = b'{ "lines": [] }\n'
    first.write_bytes(data)
    second.write_bytes(data + b" ")
    output.write_bytes(b"previous")
    monkeypatch.setattr(
        transcript_validation, "LOCAL_TRANSCRIPT_MAX_BYTES", len(data), raising=False
    )

    with pytest.raises(ValueError, match=r"chunk_001\.dote\.json.*byte limit"):
        track.combine_dote_chunks([first, second], output, [1, 1])
    assert output.read_bytes() == b"previous"

    track.combine_dote_chunks([first], output, [1])
    assert output.read_bytes() == data
