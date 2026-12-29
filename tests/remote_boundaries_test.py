"""Synthetic HTTP boundaries; no external services or platform-specific tools."""

import asyncio
import gzip
import json
import sys

import httpx
import pytest

import podcast_transcript
from podcast_transcript import backends
from podcast_transcript.audio import download, get_cache_source


def remote(name, base="https://voxhelm.example"):
    if name == "groq":
        return backends.Groq(api_key="fake", model_name=None, language="en", prompt="p")
    return backends.Voxhelm(
        api_base=base, api_key="fake", model_name=None, language=None, prompt=None
    )


def transport(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: async_client(transport=httpx.MockTransport(handler), **kw),
    )


@pytest.mark.parametrize(
    "base",
    [
        "https://EXAMPLE.com:443",
        "https://example.com/v1/",
        "https://example.com/custom/v1/",
        "http://example.com/custom",
    ],
)
def test_endpoint_and_identity_share_validated_prefix(base):
    backend = remote("voxhelm", base)
    assert (
        backend.transcription_url
        == backend.cache_service_identity + "/audio/transcriptions"
    )
    assert (
        remote("voxhelm").cache_service_identity
        == remote("voxhelm", "https://voxhelm.example/v1/").cache_service_identity
    )


@pytest.mark.parametrize(
    "base",
    [
        "ftp://example.com",
        "/v1",
        "https:///v1",
        "https://example.com/v1?x=1",
        "https://example.com/#f",
        "https://u:p@example.com",
        "https://example.com/?",
        "https://example.com/#",
    ],
)
def test_invalid_api_base_rejected_before_upload(base):
    with pytest.raises(ValueError, match="VOXHELM_API_BASE"):
        remote("voxhelm", base)


class Blocks(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, blocks):
        self.blocks = blocks
        self.closed = False

    def __iter__(self):
        yield from self.blocks

    def close(self):
        self.closed = True

    async def __aiter__(self):
        for block in self.blocks:
            yield block

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("status", [200, 429, 503])
@pytest.mark.parametrize(
    "length",
    ["101", "0" * 5000 + "101", "9" * 5000],
    ids=["decimal", "leading-zeroes", "huge-decimal"],
)
def test_remote_oversized_declared_length_skips_body(monkeypatch, status, length):
    monkeypatch.setattr(backends, "REMOTE_RESPONSE_MAX_BYTES", 100)

    class Unreadable(Blocks):
        async def __aiter__(self):
            pytest.fail("oversized response body was read")
            yield b""

    stream = Unreadable([])
    transport(
        monkeypatch,
        lambda req: httpx.Response(
            status, stream=stream, headers={"Content-Length": length}
        ),
    )
    with pytest.raises(RuntimeError, match="response.*byte limit"):
        backends.remote_response("Voxhelm", "https://example.test/transcribe")
    assert stream.closed


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
@pytest.mark.parametrize("status", [200, 503, 429])
@pytest.mark.parametrize(
    "encoding,length",
    [(None, None), (None, "1"), ("identity", "1"), (None, "101, 1")],
)
def test_remote_decoded_budget_closes_and_preserves(
    monkeypatch, tmp_path, name, status, encoding, length
):
    monkeypatch.setattr(backends, "REMOTE_RESPONSE_MAX_BYTES", 100, raising=False)
    data = b"x" * 101
    stream = Blocks([data])
    headers = {}
    if encoding:
        headers["Content-Encoding"] = encoding
    if length:
        headers["Content-Length"] = length
    transport(
        monkeypatch, lambda req: httpx.Response(status, stream=stream, headers=headers)
    )
    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"audio")
    out = tmp_path / "chunk.json"
    out.write_bytes(b"old transcript")
    with pytest.raises(RuntimeError, match="response.*byte limit"):
        remote(name).transcribe(chunk, out)
    assert out.read_bytes() == b"old transcript"
    assert stream.closed


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
def test_small_stream_and_bounded_error(monkeypatch, tmp_path, name):
    streams = [
        Blocks([json.dumps({"segments": []}).encode()]),
        Blocks([b"bad" + b"x" * 5000]),
    ]
    responses = iter(
        [httpx.Response(200, stream=streams[0]), httpx.Response(503, stream=streams[1])]
    )
    transport(monkeypatch, lambda req: next(responses))
    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"audio")
    out = tmp_path / "chunk.json"
    remote(name).transcribe(chunk, out)
    assert json.loads(out.read_text()) == {"segments": []}
    with pytest.raises(RuntimeError, match="status 503") as error:
        remote(name).transcribe(chunk, out)
    assert "bad" not in str(error.value)
    assert all(s.closed for s in streams)


PRIVATE_URL = "https://invented-user:invented-password@example.test/audio.mp3?key=invented-query#invented-fragment"


@pytest.mark.parametrize("outcome", ["success", "http", "redirect", "transport"])
def test_source_diagnostics_keep_original_request_private(
    monkeypatch, tmp_path, capsys, outcome
):
    calls = []

    def handler(req):
        calls.append(req)
        if outcome == "http":
            return httpx.Response(403)
        if outcome == "redirect":
            return httpx.Response(
                302,
                headers={"Location": "https://redirect.test/file?invented-redirect"},
            )
        if outcome == "transport":
            raise httpx.ReadError(f"failed {PRIVATE_URL}", request=req)
        return httpx.Response(200, content=b"audio")

    transport(monkeypatch, handler)
    monkeypatch.setattr(
        podcast_transcript, "whisper_cpp_from_settings_and_args", lambda *_: None
    )
    monkeypatch.setattr(sys, "argv", ["transcribe", PRIVATE_URL])

    def run(source, backend):
        assert source == PRIVATE_URL
        assert get_cache_source(source) == PRIVATE_URL
        download(source, tmp_path / "audio.mp3")
        return {}

    monkeypatch.setattr(podcast_transcript, "transcribe", run)
    with pytest.raises(SystemExit) as result:
        podcast_transcript.transcribe_cli()
    assert result.value.code == (0 if outcome == "success" else 1)
    assert calls[0].url.query == b"key=invented-query"
    assert calls[0].headers["Authorization"].startswith("Basic ")
    output = capsys.readouterr()
    for marker in (
        "invented-user",
        "invented-password",
        "invented-query",
        "invented-fragment",
        "invented-redirect",
    ):
        assert marker not in output.out + output.err


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
def test_error_stream_does_not_echo_decoded_body(monkeypatch, tmp_path, name):
    stream = Blocks([gzip.compress("synthétique".encode("latin-1"))])
    transport(
        monkeypatch,
        lambda req: httpx.Response(
            503,
            stream=stream,
            headers={
                "Content-Type": "text/plain; charset=iso-8859-1",
                "Content-Encoding": "gzip",
            },
        ),
    )
    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"audio")
    with pytest.raises(RuntimeError, match="Content-Encoding") as error:
        remote(name).transcribe(chunk, chunk.with_suffix(".json"))
    assert "synthétique" not in str(error.value)
    assert stream.closed


@pytest.mark.parametrize("encoding", ["gzip", "br", "identity, gzip"])
def test_source_rejects_final_encoding_before_decoding(monkeypatch, tmp_path, encoding):
    from podcast_transcript.audio import settings

    monkeypatch.setattr(settings, "transcript_source_max_bytes", "8")
    stream = Blocks([gzip.compress(b"x" * 100_000)])
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            stream=stream,
            headers={"Content-Encoding": encoding},
        )

    transport(monkeypatch, handler)

    def forbidden_decode(*args, **kwargs):
        pytest.fail("compressed source was passed to the decoder")

    monkeypatch.setattr(httpx.Response, "iter_bytes", forbidden_decode)
    target = tmp_path / "audio.mp3"
    target.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="Content-Encoding"):
        download("https://example.test/audio.mp3", target)
    assert requests[0].headers["Accept-Encoding"] == "identity"
    assert stream.closed
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
def test_remote_trickle_deadline_preserves_outputs_and_releases_lock(
    monkeypatch, tmp_path, name
):
    from podcast_transcript.audio import Audio
    from podcast_transcript import audio, prepared_audio, single_track
    from single_track_test import _fake_prepare

    monkeypatch.setattr(backends.settings, "transcript_http_read_timeout", "0.05")
    monkeypatch.setattr(single_track.settings, "transcript_dir", tmp_path)
    monkeypatch.setattr(Audio, "prepare_audio_for_transcription", _fake_prepare)
    monkeypatch.setattr(audio, "get_audio_duration", lambda _: 1.0)

    # Only arriving blocks take time, so a busy machine cannot use up the budget
    # before the response starts or while the retry runs.
    clock = 0.0
    monkeypatch.setattr(backends, "monotonic", lambda: clock)
    monkeypatch.setattr(asyncio.BaseEventLoop, "time", lambda self: clock)

    class Trickle(Blocks):
        received = 0

        async def __aiter__(self):
            nonlocal clock
            for block in self.blocks:
                clock += 0.01
                await asyncio.sleep(0)
                self.received += 1
                yield block

    stream = Trickle([b" "] * 30 + [b'{"segments": []}'])
    responses = iter(
        [
            httpx.Response(200, stream=stream),
            httpx.Response(
                200,
                json={"segments": [{"start": 0, "end": 1, "text": "retry result"}]},
            ),
        ]
    )
    transport(monkeypatch, lambda request: next(responses))
    backend = remote(name)
    url = "https://example.test/episode.mp3"
    audio = Audio(base_dir=tmp_path, url=url)
    audio.podcast_dir.mkdir(parents=True)
    chunks = _fake_prepare(audio)
    metadata = single_track.backend_cache_metadata(backend)
    metadata["chunk_sha256"] = prepared_audio.chunk_byte_provenance(audio, chunks)
    audio.cache_metadata_path.write_text(json.dumps(metadata))
    previous = audio.output_path(".txt")
    previous.write_text("previous completed transcript")
    with pytest.raises(RuntimeError, match="timed out.*ReadTimeout"):
        single_track.transcribe(url, backend)
    assert 0 < stream.received < len(stream.blocks)
    assert stream.closed
    assert previous.read_text() == "previous completed transcript"
    assert not (audio.episode_chunks_dir / "chunk_000.json").exists()
    # The failed request released the episode lock: a valid response can retry.
    paths = single_track.transcribe(url, backend)
    assert paths["plain text"].read_text() == "retry result"


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
@pytest.mark.parametrize(
    "expires_at,expected_frames",
    [("headers", 0), ("first_frame", 1), ("materialization", 2)],
)
def test_remote_elapsed_deadline_covers_synchronous_work(
    monkeypatch, tmp_path, name, expires_at, expected_frames
):
    clock = 0.0
    received = []
    monkeypatch.setattr(backends, "monotonic", lambda: clock, raising=False)
    monkeypatch.setattr(backends.settings, "transcript_http_read_timeout", "1")

    class Ready(Blocks):
        async def __aiter__(self):
            nonlocal clock
            for block in self.blocks:
                received.append(block)
                if expires_at == "first_frame":
                    clock = 1.0
                yield block

    stream = Ready([b'{"segments":', b"[]}"])
    response = httpx.Response(200, stream=stream)

    def handler(request):
        nonlocal clock
        if expires_at == "headers":
            clock = 1.0
        return response

    transport(monkeypatch, handler)
    if expires_at == "materialization":
        original_init = httpx.Response.__init__

        def materialize(self, *args, **kwargs):
            nonlocal clock
            original_init(self, *args, **kwargs)
            clock = 1.0

        monkeypatch.setattr(httpx.Response, "__init__", materialize)

    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"audio")
    output = chunk.with_suffix(".json")
    output.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="timed out.*ReadTimeout"):
        remote(name).transcribe(chunk, output)
    assert received == stream.blocks[:expected_frames]
    assert stream.closed
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
def test_sync_backend_still_works_inside_running_event_loop(
    monkeypatch, tmp_path, name
):
    transport(monkeypatch, lambda request: httpx.Response(200, json={"segments": []}))
    chunk = tmp_path / "audio.mp3"
    chunk.write_bytes(b"synthetic audio")
    output = chunk.with_suffix(".json")

    async def caller():
        remote(name).transcribe(chunk, output)

    asyncio.run(caller())
    assert json.loads(output.read_text()) == {"segments": []}


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
@pytest.mark.parametrize(
    "body",
    [
        b'{"segments":[],"segments":[],"text":"synthetic-private"}',
        b'{"segments":[],"text":"synthetic-private","text":"other"}',
        b'{"segments":[{"text":"synthetic-private","start":0,"start":1,"end":2}]}',
        b'{"segments":[{"text":"synthetic-private","start":0,"st\\u0061rt":1,"end":2}]}',
        b'{"segments":[],"extra":{"nested":{"key":"synthetic-private","key":0}}}',
        b'{"segments":',
        b'{"segments":[],"text":"\xff"}',
    ],
)
def test_remote_json_refusal_preserves_generation(
    episode, monkeypatch, name, body, capsys
):
    from podcast_transcript import single_track

    store, previous = episode
    stream = Blocks([body])
    transport(monkeypatch, lambda request: httpx.Response(200, stream=stream))
    with pytest.raises(RuntimeError, match="transcription.*JSON") as error:
        single_track.transcribe(store.url, remote(name))
    assert name.lower() in str(error.value).lower()
    assert "synthetic-private" not in str(error.value) + capsys.readouterr().out
    assert all(
        (store.podcast_dir / p).read_bytes() == data for p, data in previous.items()
    )
    assert stream.closed


def test_remote_requests_replace_all_accept_encoding_spellings(monkeypatch):
    headers = {
        "accept-encoding": "gzip",
        "AcCePt-EnCoDiNg": "br",
        "X-Synthetic": "preserved",
    }
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"segments": []})

    transport(monkeypatch, handler)
    backends.remote_response(
        "Voxhelm", "https://example.test/transcribe", headers=headers
    )

    [request] = requests
    assert request.headers.get_list("Accept-Encoding") == ["identity"]
    assert request.headers["X-Synthetic"] == "preserved"
    assert headers["accept-encoding"] == "gzip"


@pytest.mark.parametrize("name", ["groq", "voxhelm"])
@pytest.mark.parametrize(
    "status,headers",
    [(201, {}), (204, {}), (206, {}), (200, {"Content-Range": "bytes 0-15/32"})],
)
def test_remote_requires_complete_representation(
    monkeypatch, mocker, tmp_path, name, status, headers
):
    payload = {"segments": [{"start": 0, "end": 1, "text": "synthetic"}]}
    partial = Blocks([json.dumps(payload).encode()])
    responses = iter(
        [
            httpx.Response(status, headers=headers, stream=partial),
            httpx.Response(200, json=payload),
        ]
    )
    transport(monkeypatch, lambda request: next(responses))
    chunk = tmp_path / "audio.mp3"
    chunk.write_bytes(b"synthetic audio")
    output = chunk.with_suffix(".json")
    output.write_bytes(b"previous")
    write = mocker.spy(backends, "write_text_atomic")

    backend = remote(name)
    with pytest.raises(RuntimeError, match="HTTP 200 without Content-Range"):
        backend.transcribe(chunk, output)
    assert partial.closed
    assert output.read_bytes() == b"previous"
    write.assert_not_called()

    backend.transcribe(chunk, output)
    assert json.loads(output.read_bytes()) == payload
    assert write.call_count == 1
