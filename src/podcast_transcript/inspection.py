"""Read-only CLI inspection of an episode cache or transcription configuration."""

import argparse
import importlib.util
import shutil
import sys
from urllib.parse import unquote

import httpx

from . import check_mlx_model, check_whisper_tools, display_path, effective_settings
from .config import (
    CONFIGURATION_KEYS,
    DEFAULT_MODELS,
    DEFAULT_PROCESSORS,
    Settings,
    check_ffmpeg,
    storage_roots,
)
from .episode_paths import RECOVERY_DIRECTORY, TRANSCRIPT_OUTPUT_LABELS, EpisodePaths
from .json_input import load_control_json


def show_cache(source: str) -> int:
    # Only the two storage roots affect cache lookup. A broken .env must not
    # prevent an operator from finding an existing publication.
    _, root = storage_roots()
    episode = EpisodePaths(base_dir=root, url=source)
    print(f"Episode directory: {display_path(episode.podcast_dir)}")
    if episode.podcast_dir.is_symlink():
        print("Episode directory is a symlink.", file=sys.stderr)
        return 1
    found = False
    for suffix, label in TRANSCRIPT_OUTPUT_LABELS.items():
        path = episode.output_path(suffix)
        if not path.is_symlink() and path.is_file():
            print(f"{label}: {display_path(path)}")
            found = True
    previous = episode.podcast_dir / RECOVERY_DIRECTORY
    print(
        "Previous transcripts:",
        display_path(previous)
        if not previous.is_symlink() and previous.is_dir()
        else "none",
    )
    try:
        metadata = load_control_json(episode.cache_metadata_path, expected_type=dict)
    except FileNotFoundError:
        pass
    except RuntimeError as error:
        print(error, file=sys.stderr)
    else:
        for name in ("backend", "model", "language"):
            value = metadata.get(name)
            print(
                f"{name}: {display_path(value) if isinstance(value, str) else 'unknown'}"
            )
    return 0 if found else 1


def show_config(args: argparse.Namespace) -> int:
    try:
        settings = effective_settings(Settings(create_dirs=False), args)
    except RuntimeError as error:
        # Dotenv admission errors identify the failed check, never the value.
        print(display_path(error), file=sys.stderr)
        return 1
    backend = settings.transcript_backend
    if backend not in DEFAULT_MODELS:
        print("Unsupported TRANSCRIPT_BACKEND.", file=sys.stderr)
        return 1
    model = settings.transcript_model_name
    if not model:
        model = DEFAULT_MODELS[backend]
        settings.sources["TRANSCRIPT_MODEL_NAME"] = "default"
    # Include keys a later source overrode: an earlier value is still secret.
    keys = settings.secret_values | {
        key for key in (settings.groq_api_key, settings.voxhelm_api_key) if key
    }

    # Diagnostics may already show a path as an escaped string literal.
    forms = {form for key in keys for form in (key, repr(key)[1:-1])}

    def show(value: object) -> str:
        shown = str(value)
        # Withhold the whole value: partial replacement of overlapping or
        # encoded keys could leave a recoverable remainder.
        if any(form in text for form in forms for text in (shown, unquote(shown))):
            return "[redacted]"
        return display_path(shown)

    for name in sorted(CONFIGURATION_KEYS | {"TRANSCRIPT_HOME", "TRANSCRIPT_DIR"}):
        value = getattr(settings, name.lower())
        if name.endswith("_API_KEY"):
            value = "set" if value else "not set"
        elif name == "VOXHELM_API_BASE" and value:
            # Even a misconfigured endpoint may contain credentials or tokens.
            try:
                url = httpx.URL(value)
                if url.userinfo or url.query or url.fragment:
                    value = "[redacted URL]"
            except (ValueError, httpx.InvalidURL):
                value = "[invalid URL]"
        elif name == "TRANSCRIPT_MODEL_NAME":
            value = model
        print(
            f"{name} = {show(value) if value is not None else 'not set'} ({settings.sources.get(name, 'default')})"
        )
    for name, attribute in (
        ("TRANSCRIPT_HTTP_READ_TIMEOUT", "http_read_timeout_seconds"),
        ("TRANSCRIPT_MEDIA_TIMEOUT", "media_timeout_seconds"),
        (
            "TRANSCRIPT_LOCAL_TRANSCRIPTION_TIMEOUT",
            "local_transcription_timeout_seconds",
        ),
        ("TRANSCRIPT_SOURCE_MAX_BYTES", "source_max_bytes"),
        ("TRANSCRIPT_SOURCE_TOTAL_TIMEOUT", "source_total_timeout_seconds"),
    ):
        try:
            getattr(settings, attribute)
        except ValueError:
            print(f"Invalid value for {name}.", file=sys.stderr)
            return 1
    if backend == "whisper-cpp":
        print(
            f"processors = {args.processors or DEFAULT_PROCESSORS} ({'flag' if args.processors else 'default'})"
        )
    try:
        check_ffmpeg()
        if shutil.which("ffprobe") is None:
            raise RuntimeError("ffprobe was not found on PATH.")
        if backend == "whisper-cpp":
            check_whisper_tools(settings.whisper_cpp_models_dir / model)
        elif backend == "mlx":
            if importlib.util.find_spec("mlx_whisper") is None:
                raise RuntimeError("MLX backend dependencies are not installed.")
            check_mlx_model(model)
    except RuntimeError as error:
        # The diagnostic may quote the model path as an escaped literal whose
        # escaping depends on the whole path, so check the raw path instead.
        model_path = (
            settings.whisper_cpp_models_dir / model
            if backend == "whisper-cpp"
            else model
        )
        hidden = backend in {"whisper-cpp", "mlx"} and show(model_path) == "[redacted]"
        print(f"Tool preflight: {'[redacted]' if hidden else show(error)}")
        return 1
    print("Tool preflight: OK")
    return 0
