"""
Transcriptions services
"""

import asyncio
import importlib.util
import io
import os
import re
import json

from .json_input import loads_unique
import math
import stat
import wave
import sys
import tempfile
import time

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from typing import Protocol, runtime_checkable

import httpx

from rich import print as rprint

from .config import private_mkdir, settings
from .input_admission import file_generation
from .transcript_validation import parse_dote_timecode, validate_whisper_transcript
from .safe_io import (
    LOCAL_TRANSCRIPT_MAX_BYTES,
    atomic_output,
    read_regular_bounded,
    run_checked,
    write_text_atomic,
)


HTTP_CONNECT_TIMEOUT = 10.0
HTTP_WRITE_TIMEOUT = 300.0
HTTP_POOL_TIMEOUT = 10.0
GROQ_MAX_ATTEMPTS = 10
REMOTE_RESPONSE_MAX_BYTES = 32 * 1024 * 1024
REMOTE_ERROR_MAX_CHARS = 2000


def _declared_response_is_oversized(headers: httpx.Headers) -> bool:
    # Transfer-Encoding takes precedence. Missing or ambiguous lengths leave
    # admission to the byte counter.
    if "Transfer-Encoding" in headers:
        return False
    length = headers.get("Content-Length", "").strip(" \t")
    if not length.isascii() or not length.isdecimal():
        return False
    length = length.lstrip("0")
    limit = str(REMOTE_RESPONSE_MAX_BYTES)
    # Compare decimal digits without converting an unbounded integer.
    return (len(length), length) > (len(limit), limit)


def remote_response(backend: str, url: str, **kwargs) -> httpx.Response:
    """Bound the complete request, including server computation and body transfer.

    Only identity-encoded bodies are accepted. httpx decoders inflate each
    received block in one call, so a small compressed block could allocate far
    more than the byte limit before it is counted. Refusing every other
    Content-Encoding before iteration leaves httpx with its identity decoder,
    so the counted bytes are exactly the received bytes.
    """
    headers = httpx.Headers(kwargs.pop("headers", None))
    headers["Accept-Encoding"] = "identity"

    async def receive(deadline: float) -> httpx.Response:
        def check_deadline() -> None:
            if monotonic() >= deadline:
                raise asyncio.TimeoutError

        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST", url, headers=headers, **kwargs
            ) as response:
                check_deadline()
                if response.is_success and (
                    response.status_code != httpx.codes.OK
                    or "Content-Range" in response.headers
                ):
                    raise RuntimeError(
                        f"{backend} transcription requires HTTP 200 without Content-Range "
                        f"(received status {response.status_code})."
                    )
                encoding = response.headers.get("Content-Encoding", "identity")
                if encoding.strip().lower() not in {"", "identity"}:
                    raise RuntimeError(
                        f"{backend} transcription response used an unsupported "
                        "Content-Encoding; identity is required."
                    )
                overflow = (
                    f"{backend} transcription response exceeded byte limit (32 MiB)."
                )
                if _declared_response_is_oversized(response.headers):
                    raise RuntimeError(overflow)
                body = bytearray()
                async for block in response.aiter_bytes():
                    check_deadline()
                    if len(body) + len(block) > REMOTE_RESPONSE_MAX_BYTES:
                        raise RuntimeError(overflow)
                    body.extend(block)
                check_deadline()
                response_headers = dict(response.headers)
                # Retain charset/rate-limit headers; the body is already complete.
                response_headers.pop("content-encoding", None)
                response_headers.pop("content-length", None)
                result = httpx.Response(
                    response.status_code,
                    headers=response_headers,
                    content=bytes(body),
                    request=response.request,
                )
        check_deadline()
        return result

    async def bounded_receive() -> httpx.Response:
        timeout = settings.http_read_timeout_seconds
        deadline = monotonic() + timeout
        try:
            return await asyncio.wait_for(receive(deadline), timeout)
        except asyncio.TimeoutError as exc:
            raise httpx.ReadTimeout(
                "Elapsed request deadline exceeded TRANSCRIPT_HTTP_READ_TIMEOUT"
            ) from exc

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(bounded_receive())
    # Keep the synchronous backend usable by callers already running an event loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(bounded_receive())).result()


def remote_json(response: httpx.Response, backend: str):
    """Decode bounded remote bytes without losing duplicate-member evidence."""
    try:
        return loads_unique(response.content)
    except (ValueError, UnicodeError, RecursionError):
        raise RuntimeError(
            f"{backend} transcription returned invalid or ambiguous JSON."
        ) from None


def http_timeout() -> httpx.Timeout:
    """
    Timeout for remote transcription uploads.

    Connect, write (per chunk sent) and pool waits are short. The read timeout
    is also the elapsed request budget (upload, computation and response) set
    with ``TRANSCRIPT_HTTP_READ_TIMEOUT`` (default 30 minutes).
    """
    return httpx.Timeout(
        connect=HTTP_CONNECT_TIMEOUT,
        write=HTTP_WRITE_TIMEOUT,
        read=settings.http_read_timeout_seconds,
        pool=HTTP_POOL_TIMEOUT,
    )


def timeout_error(backend: str, exc: httpx.TimeoutException) -> RuntimeError:
    kind = type(exc).__name__
    message = f"{backend} transcription request timed out ({kind})"
    if isinstance(exc, httpx.ReadTimeout):
        message += ". Raise TRANSCRIPT_HTTP_READ_TIMEOUT if the server needs longer."
    else:
        message += "."
    return RuntimeError(message)


@runtime_checkable
class TranscriptionBackend(Protocol):
    def transcribe(self, audio_file: Path, transcript_path: Path) -> None:
        pass


class Groq:
    """
    Transcribe an audio file using the Groq API.
    """

    def __init__(
        self, *, api_key: str, model_name: str | None, language: str, prompt: str
    ):
        self.api_key = api_key
        if model_name is None:
            model_name = "whisper-large-v3"
        self.model_name = self.validate_model(model_name)
        self.language = language
        self.prompt = prompt

    @staticmethod
    def validate_model(model_name: str) -> str:
        supported_models = [
            "whisper-large-v3",
            "whisper-large-v3-turbo",
            "distil-whisper-large-v3-en",
        ]
        if model_name not in set(supported_models):
            raise ValueError(
                f"Invalid model name: {model_name}. Supported models are {supported_models}."
            )
        return model_name

    @staticmethod
    def parse_duration(duration_str):
        total_seconds = 0
        # Find all matches of number and unit
        matches = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", duration_str)
        for value, unit in matches:
            value = float(value)
            if unit == "ms":
                total_seconds += value / 1000
            elif unit == "h":
                total_seconds += value * 3600
            elif unit == "m":
                total_seconds += value * 60
            elif unit == "s":
                total_seconds += value
        return total_seconds

    @staticmethod
    def sleep_until(end_time):
        """Don't just sleep but also check whether sufficient time has passed."""
        while True:
            now = time.monotonic()
            if now >= end_time:
                break
            time.sleep(min(10, end_time - now))  # Sleep in small increments

    @staticmethod
    def rate_limit_message(response: httpx.Response) -> str | None:
        """Return Groq's rate-limit message, or None if the body has none."""
        try:
            error = response.json()
        except (ValueError, UnicodeError, RecursionError):
            return None
        if not isinstance(error, dict):
            return None
        details = error.get("error")
        if not isinstance(details, dict):
            return None
        message = details.get("message")
        return message[:REMOTE_ERROR_MAX_CHARS] if isinstance(message, str) else None

    @staticmethod
    def http_error(response: httpx.Response) -> RuntimeError:
        return RuntimeError(
            f"Groq transcription failed with status {response.status_code}."
        )

    def transcribe(self, audio_file: Path, transcript_path: Path) -> None:
        """
        Convert an audio chunk to text using the Groq API. Use httpx instead of
        groq client to get the response in verbose JSON format. The groq client
        only provides the transcript text.
        """
        rprint("audio chunk to text: ", audio_file)
        with audio_file.open("rb") as f:
            audio_content = f.read()
        rprint("audio content size: ", len(audio_content))
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        upload_file = io.BytesIO(audio_content)
        upload_file.name = "audio.mp3"
        files = {"file": upload_file}
        data = {
            "model": self.model_name,
            "response_format": "verbose_json",
            "language": self.language,
            "prompt": self.prompt,
        }
        timeout = http_timeout()
        wait_budget = settings.http_read_timeout_seconds
        for attempt in range(1, GROQ_MAX_ATTEMPTS + 1):
            try:
                response = remote_response(
                    "Groq",
                    url,
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=timeout,
                )
            except httpx.TimeoutException as e:
                raise timeout_error("Groq", e) from None
            except httpx.HTTPError:
                raise RuntimeError(
                    "Groq transcription request failed (transport error)."
                ) from None
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError:
                if response.status_code == 429:
                    error_message = self.rate_limit_message(response) or ""
                    match = re.search(
                        r"Please try again in ((?:[0-9]+(?:\.[0-9]+)?(?:ms|h|m|s))+)(?![0-9a-z])",
                        error_message,
                    )
                    wait_seconds = self.parse_duration(match.group(1)) if match else 0
                    if attempt == GROQ_MAX_ATTEMPTS:
                        raise RuntimeError(
                            f"Groq rate limit still hit after {GROQ_MAX_ATTEMPTS} attempts; retry later."
                        ) from None
                    delay = wait_seconds + 2
                    if (
                        not math.isfinite(delay)
                        or wait_seconds <= 0
                        or delay > wait_budget
                    ):
                        raise RuntimeError(
                            "Groq rate limit (status 429) hit without a usable wait within TRANSCRIPT_HTTP_READ_TIMEOUT; retry later."
                        ) from None
                    wait_budget -= delay
                    rprint(
                        f"Groq rate limit: waiting {delay:g} seconds before retrying."
                    )
                    self.sleep_until(time.monotonic() + delay)
                    continue
                raise self.http_error(response) from None
            else:
                # Success
                json_transcript = remote_json(response, "Groq")
                break  # Exit the loop

        validate_whisper_transcript(json_transcript)
        write_text_atomic(transcript_path, json.dumps(json_transcript))


# Run the stdlib-only worker file without importing this package (no Settings
# side effects) and without the current directory on sys.path: "-c" puts it
# first unless safe-path mode (Python 3.11+) already omitted it, so drop it
# before any further import. Works on Python 3.10.
MLX_WORKER_PATH = Path(__file__).with_name("_mlx_worker.py")
MLX_WORKER_BOOTSTRAP = (
    "import sys\n"
    "if not getattr(sys.flags, 'safe_path', False): del sys.path[0]\n"
    "worker = sys.argv.pop(1)\n"
    "import runpy; runpy.run_path(worker, run_name='__main__')"
)


class MLX:
    """
    Transcribe an audio file using the MLX API.
    """

    def __init__(
        self,
        *,
        model_name: str | None,
        word_timestamps: bool = False,
        prompt: str | None = None,
        language: str | None = None,
    ):
        if model_name is None:
            model_name = "mlx-community/whisper-large-v3-mlx"
        # cannot validate model name because it could be a path to a local model
        self.model_name = model_name
        self.word_timestamps = word_timestamps
        self.prompt = prompt
        self.language = language

    def transcribe(self, audio_file: Path, transcript_path: Path) -> None:
        # Never import MLX here: inference runs in an owned worker process so a
        # stall is bounded by TRANSCRIPT_LOCAL_TRANSCRIPTION_TIMEOUT.
        if importlib.util.find_spec("mlx_whisper") is None:
            raise RuntimeError(
                'MLX backend dependencies are not installed. Install with: `pip install "podcast-transcript[mlx]"`.'
            )
        private_mkdir(transcript_path.parent)
        with tempfile.TemporaryDirectory(
            prefix=".mlx-", dir=transcript_path.parent
        ) as directory:
            params_path = Path(directory) / "params.json"
            result_path = Path(directory) / "result.json"
            # Parameters (including the prompt) stay out of the process list.
            params_path.write_text(
                json.dumps(
                    {
                        "audio": str(audio_file),
                        "model": self.model_name,
                        "word_timestamps": self.word_timestamps,
                        "prompt": self.prompt,
                        "language": self.language,
                        "result_max_bytes": LOCAL_TRANSCRIPT_MAX_BYTES,
                    }
                )
            )
            run_checked(
                [
                    sys.executable,
                    "-c",
                    MLX_WORKER_BOOTSTRAP,
                    str(MLX_WORKER_PATH),
                    str(params_path),
                    str(result_path),
                ],
                description="MLX transcription",
                timeout=settings.local_transcription_timeout_seconds,
            )
            raw = read_regular_bounded(
                result_path,
                limit=LOCAL_TRANSCRIPT_MAX_BYTES,
                description="MLX transcript output",
            )
        try:
            result = loads_unique(raw, finite_numbers=True)
        except (ValueError, UnicodeError, RecursionError):
            raise ValueError("Invalid MLX transcript JSON.") from None
        validate_whisper_transcript(result)
        write_text_atomic(transcript_path, json.dumps(result, indent=2))


class Voxhelm:
    """
    Transcribe an audio file using a Voxhelm OpenAI-compatible endpoint.
    """

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model_name: str | None,
        language: str | None,
        prompt: str | None,
    ):
        try:
            url = httpx.URL(api_base)
        except (httpx.InvalidURL, ValueError):
            raise ValueError(
                "Invalid VOXHELM_API_BASE: expected an HTTP(S) service prefix."
            ) from None
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or b"?" in url.raw_path
            or "#" in api_base
        ):
            raise ValueError(
                "Invalid VOXHELM_API_BASE: require HTTP(S), a host, and no credentials, query or fragment."
            )
        self.api_base = str(url).rstrip("/")
        path = url.raw_path.rstrip(b"/")
        if not path.endswith(b"/v1"):
            path += b"/v1"
        self._api_prefix = url.copy_with(raw_path=path)
        self.api_key = api_key
        self.model_name = model_name or "gpt-4o-mini-transcribe"
        self.language = language
        self.prompt = prompt

    @property
    def cache_service_identity(self) -> str:
        """The same validated, canonical API prefix used for requests."""
        return str(self._api_prefix)

    @property
    def transcription_url(self) -> str:
        return str(
            self._api_prefix.copy_with(
                raw_path=self._api_prefix.raw_path + b"/audio/transcriptions"
            )
        )

    def transcribe(self, audio_file: Path, transcript_path: Path) -> None:
        rprint("audio chunk to text: ", audio_file)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = {
            "model": self.model_name,
            "response_format": "verbose_json",
        }
        if self.language:
            data["language"] = self.language
        if self.prompt:
            data["prompt"] = self.prompt

        timeout = http_timeout()
        with audio_file.open("rb") as file_handle:
            files = {"file": (audio_file.name, file_handle)}
            try:
                response = remote_response(
                    "Voxhelm",
                    self.transcription_url,
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=timeout,
                )
            except httpx.TimeoutException as exc:
                raise timeout_error("Voxhelm", exc) from None
            except httpx.HTTPError:
                raise RuntimeError(
                    "Voxhelm transcription request failed (transport error)."
                ) from None
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError:
                raise RuntimeError(
                    f"Voxhelm transcription failed with status {response.status_code}."
                ) from None

        result = remote_json(response, "Voxhelm")
        validate_whisper_transcript(result)
        write_text_atomic(transcript_path, json.dumps(result))


class WhisperCpp:
    """
    Transcribe an audio file using the whisper-cpp library.
    """

    def __init__(
        self,
        *,
        model_name: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        processors: int = 4,
    ):
        if (
            isinstance(processors, bool)
            or not isinstance(processors, int)
            or processors < 1
        ):
            raise ValueError("processors must be a positive integer")
        if model_name is None:
            model_name = "ggml-large-v3.bin"
        self.model_name = model_name
        self.model_path = settings.whisper_cpp_models_dir / model_name
        self.language = language
        self.prompt = prompt
        self.processors = processors

    @staticmethod
    def valid_wav(path: Path) -> bool:
        """Validate WAV PCM and verify that the path still names that file."""
        try:
            with open(
                path,
                "rb",
                opener=lambda name, flags: os.open(
                    name, flags | getattr(os, "O_NONBLOCK", 0)
                ),
            ) as stream:
                descriptor = stream.fileno()
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    return False
                with wave.open(stream, "rb") as source:
                    if (
                        source.getnchannels(),
                        source.getframerate(),
                        source.getsampwidth(),
                        source.getcomptype(),
                    ) != (1, 16000, 2, "NONE"):
                        return False
                    remaining = source.getnframes() * 2
                    if remaining <= 0 or remaining > before.st_size:
                        return False
                    while remaining:
                        block = source.readframes(min(32768, remaining // 2))
                        if not block or len(block) % 2:
                            return False
                        remaining -= len(block)
                generation = file_generation(before)
                return generation == file_generation(
                    os.fstat(descriptor)
                ) and generation == file_generation(path.stat())
        except (OSError, EOFError, wave.Error):
            return False

    @staticmethod
    def convert_to_wav(input_path: Path, output_path: Path) -> None:
        """
        Convert an audio file to WAV format with specific parameters:
        - Sample rate: 16kHz
        - Channels: Mono (1 channel)
        - Codec: PCM 16-bit little-endian

        Args:
            input_path (Path): Path to the input audio file
            output_path (Path): Path where the output WAV file will be saved
        """
        rprint(f"Converting {input_path} to WAV format at {output_path}")
        with atomic_output(output_path) as tmp_path:
            run_checked(
                [
                    "ffmpeg",
                    "-i",
                    str(input_path),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_path),
                ],
                description=f"Converting {input_path} to WAV",
            )
            if not WhisperCpp.valid_wav(tmp_path):
                raise RuntimeError(
                    "Converted WAV is invalid; require nonempty 16kHz mono PCM16 audio."
                )

    def transcribe_wav(
        self,
        input_path: Path,
        output_path: Path,
    ) -> dict:
        """Publish validated whisper-cli JSON and return its Whisper projection.

        Args:
            input_path (Path): Path to the input audio file
            output_path (Path): Base path for the JSON transcript; whisper-cli
                appends ``.json`` to it.
        """
        rprint(f"Transcribing {input_path} to {output_path}")
        json_path = output_path.with_name(f"{output_path.name}.json")
        with atomic_output(json_path) as tmp_json_path:
            # whisper-cli appends ".json" to the -of base path
            tmp_base = tmp_json_path.with_suffix("")
            self.run_whisper_cli(input_path, tmp_base)
            try:
                result = self.read_native_transcript(tmp_json_path)
            except FileNotFoundError:
                raise RuntimeError(
                    f"Expected output was not created: {json_path}"
                ) from None
        return result

    def run_whisper_cli(self, input_path: Path, output_base: Path) -> None:
        args = [
            "whisper-cli",
            "-m",
            str(self.model_path),
            "-f",
            str(input_path),
            "-oj",  # Output JSON format
            "-of",
            str(output_base),
            "-p",
            str(self.processors),
        ]
        if self.language is not None:
            args.extend(["-l", self.language])
        if self.prompt is not None:
            args.extend(["--prompt", self.prompt])
        run_checked(
            args,
            description=f"whisper-cli transcription of {input_path}",
            timeout=settings.local_transcription_timeout_seconds,
        )

    @staticmethod
    def transform_transcription(input_data: dict) -> dict:
        """
        Transform transcription data the whisper-cpp JSON to original Whisper format.
        """

        def timestamp_to_seconds(timestamp):
            return parse_dote_timecode(timestamp) / 1000

        try:
            if not isinstance(input_data["transcription"], list):
                raise ValueError
            segments = []
            for idx, entry in enumerate(input_data["transcription"]):
                seek = entry["offsets"]["from"]
                if type(seek) is not int or seek < 0:
                    raise ValueError
                segment = {
                    "id": idx,
                    "seek": seek,
                    "start": timestamp_to_seconds(entry["timestamps"]["from"]),
                    "end": timestamp_to_seconds(entry["timestamps"]["to"]),
                    "text": entry["text"].strip(),
                }
                segments.append(segment)

            result = {"segments": segments}
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            raise ValueError(
                "Invalid native transcript: require native segments with nonnegative "
                "integer seek offsets and HH:MM:SS,mmm timestamps."
            ) from None
        validate_whisper_transcript(result)
        return result

    @classmethod
    def read_native_transcript(cls, input_path: Path) -> dict:
        """Read and validate bounded whisper-cli JSON, returning its Whisper projection."""
        raw = read_regular_bounded(
            input_path,
            limit=LOCAL_TRANSCRIPT_MAX_BYTES,
            description="Native transcript output",
        )
        try:
            cpp_transcript = loads_unique(raw)
        except (ValueError, UnicodeError, RecursionError):
            raise ValueError("Invalid native transcript JSON.") from None
        return cls.transform_transcription(cpp_transcript)

    def convert_output_format(self, input_path: Path, output_path: Path) -> None:
        result = self.read_native_transcript(input_path)
        write_text_atomic(output_path, json.dumps(result))

    def transcribe(self, audio_file: Path, transcript_path: Path) -> None:
        whisper_transcript_path = transcript_path.with_suffix(
            ".whisper-cpp"
        )  # .json is automatically appended
        if audio_file.suffix.lower() == ".wav" and self.valid_wav(audio_file):
            result = self.transcribe_wav(audio_file, whisper_transcript_path)
        else:
            with tempfile.TemporaryDirectory(prefix="whisper-cpp-") as directory:
                wav_file = Path(directory) / "audio.wav"
                self.convert_to_wav(audio_file, wav_file)
                result = self.transcribe_wav(wav_file, whisper_transcript_path)
        write_text_atomic(transcript_path, json.dumps(result))
