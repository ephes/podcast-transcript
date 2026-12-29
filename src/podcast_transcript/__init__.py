from __future__ import annotations

import argparse
import json
import os
import signal
import importlib.util
from rich.console import Console
from rich.text import Text

from contextlib import contextmanager, suppress
from copy import copy
import importlib
from importlib.metadata import PackageNotFoundError, version
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import backends
    from .config import Settings


def __getattr__(name: str):
    # Keep package-level imports available without loading the transcription
    # modules (and their shared settings) while argparse handles early exits.
    if name in {"settings", "Settings"}:
        from . import config

        return getattr(config, name)
    if name in {"transcribe", "restore_last_success"}:
        from . import single_track

        return getattr(single_track, name)
    if name in {"safe_display_source", "safe_diagnostic"}:
        from . import audio

        return getattr(audio, name)
    # Submodules such as ``backends`` stay reachable as package attributes.
    # Only plain identifiers name a direct submodule; dotted or private names
    # must not import anything.
    if (
        name.isidentifier()
        and not name.startswith("_")
        and importlib.util.find_spec(f"{__name__}.{name}")
    ):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)


class PackageVersionAction(argparse.Action):
    """Print the installed package version, looked up only when requested."""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, **kwargs):
        kwargs.setdefault("help", "show the installed version and exit")
        super().__init__(
            option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs
        )

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            installed = version("podcast-transcript")
        except PackageNotFoundError:
            installed = "unknown (package metadata not found)"
        sys.stdout.write(f"{parser.prog} {installed}\n")
        parser.exit()


def display_path(path: object) -> str:
    """Show a path on one line, as a string literal when it is not printable."""
    shown = str(path)
    return shown if shown.isprintable() else repr(shown)


def groq_from_settings(my_settings: Settings) -> backends.Groq:
    from . import backends

    # Only the Groq backend needs this key, so it is checked here instead of
    # at startup, before any network request.
    if not my_settings.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Set it in the environment or in the .env "
            "file in TRANSCRIPT_HOME to use --backend groq."
        )
    return backends.Groq(
        api_key=my_settings.groq_api_key,
        model_name=my_settings.transcript_model_name,
        language=my_settings.transcript_language,
        prompt=my_settings.transcript_prompt,
    )


def mlx_from_settings(my_settings: Settings) -> backends.MLX:
    from . import backends

    backend = backends.MLX(
        model_name=my_settings.transcript_model_name,
        language=my_settings.transcript_language,
        prompt=my_settings.transcript_prompt,
    )
    check_mlx_model(backend.model_name)
    return backend


def check_mlx_model(model_name: str) -> None:
    # Hugging Face names never start like this. MLX looks up any other missing
    # name there, so only these are known to be local.
    if not model_name.startswith(("~", "/", ".")):
        return
    path = Path(os.path.expanduser(model_name))
    if not path.exists():
        raise RuntimeError(
            f"The MLX model directory {display_path(model_name)} does not exist."
        )
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(
            f"Expected an MLX model directory, not a file or link, at {display_path(model_name)}."
        )


def voxhelm_from_settings(my_settings: Settings) -> backends.Voxhelm:
    from . import backends

    if not my_settings.voxhelm_api_base:
        raise ValueError("VOXHELM_API_BASE is not set.")
    if not my_settings.voxhelm_api_key:
        raise ValueError("VOXHELM_API_KEY is not set.")
    return backends.Voxhelm(
        api_base=my_settings.voxhelm_api_base,
        api_key=my_settings.voxhelm_api_key,
        model_name=my_settings.transcript_model_name,
        language=my_settings.transcript_language,
        prompt=my_settings.transcript_prompt,
    )


def whisper_cpp_from_settings_and_args(
    my_settings: Settings, args: argparse.Namespace
) -> backends.WhisperCpp:
    from . import backends
    from .config import DEFAULT_PROCESSORS

    backend = backends.WhisperCpp(
        model_name=my_settings.transcript_model_name,
        language=my_settings.transcript_language,
        prompt=my_settings.transcript_prompt,
        processors=DEFAULT_PROCESSORS if args.processors is None else args.processors,
    )
    check_whisper_tools(backend.model_path)
    return backend


def check_whisper_tools(model_path: Path) -> None:
    if shutil.which("whisper-cli") is None:
        raise RuntimeError(
            "whisper-cli was not found on PATH. Install whisper.cpp to use --backend whisper-cpp."
        )
    if not model_path.exists():
        raise RuntimeError(
            f"The whisper-cpp model file {display_path(model_path)} does not exist. "
            "Select another one with --model or download it from "
            "https://huggingface.co/ggerganov/whisper.cpp"
        )
    if model_path.is_symlink() or not model_path.is_file():
        raise RuntimeError(
            f"Expected a regular whisper-cpp model file at {display_path(model_path)}."
        )


def positive_processors(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "processors must be a positive integer"
        ) from None
    if count < 1:
        raise argparse.ArgumentTypeError("processors must be a positive integer")
    return count


def print_output_path(
    console: Console, label: str, path: object, label_style: str = ""
) -> None:
    """Print a label followed by an output path that stays copyable.

    A printable path is rendered literally: no Rich markup, emoji codes or
    highlighting are applied, the label style does not extend to the path and
    Rich inserts no line breaks, so the exact path appears on stdout even for
    names like ``[bold]Mix[/bold]``. A path with characters that cannot be
    shown on one line as they are (tabs, line breaks, escape sequences,
    undecodable bytes) is printed as a Python string literal instead.
    """
    text = Text()
    text.append(label, style=label_style)
    text.append(" ")
    text.append(display_path(path))
    console.print(text, soft_wrap=True)


def effective_settings(settings: Settings, args: argparse.Namespace) -> Settings:
    result = copy(settings)
    result.sources = settings.sources.copy()
    for flag, key in (
        ("backend", "TRANSCRIPT_BACKEND"),
        ("model", "TRANSCRIPT_MODEL_NAME"),
        ("language", "TRANSCRIPT_LANGUAGE"),
        ("prompt", "TRANSCRIPT_PROMPT"),
    ):
        value = getattr(args, flag)
        if value is not None:
            setattr(result, key.lower(), value)
            result.sources[key] = "flag"
    return result


def _divert_stdout_to_stderr() -> int:
    """Send all later stdout to stderr and return a private descriptor for the result.

    fd 1 stays redirected until the process exits, so Python, native and
    child-process output, including buffers flushed at exit, goes to stderr.
    """
    sys.stdout.flush()
    try:
        os.fstat(2)
    except OSError:
        # Closed stderr: os.dup(1) would take fd 2 and keep fd 1 on stdout.
        null = os.open(os.devnull, os.O_WRONLY)
        if null != 2:
            os.dup2(null, 2)
            os.close(null)
        os.set_inheritable(2, True)
        sys.stderr = open(2, "w", errors="backslashreplace", closefd=False)
    result_fd = os.dup(1)  # Not inherited by child processes.
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return result_fd


class _Terminated(KeyboardInterrupt):
    """A termination signal, unwound like Ctrl-C so owned commands are stopped."""

    def __init__(self, number: int):
        super().__init__()
        self.number = number


@contextmanager
def _termination_as_interrupt():
    """Raise for SIGTERM and SIGHUP instead of dying without any cleanup."""
    numbers = [
        getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
    ]
    # Leave a signal alone that the caller ignores (nohup) or handles itself.
    numbers = [n for n in numbers if signal.getsignal(n) == signal.SIG_DFL]

    def terminate(number, frame):
        # A closing terminal can send several signals. Later ones must not
        # interrupt the cleanup that the first one started.
        for each in numbers:
            signal.signal(each, signal.SIG_IGN)
        raise _Terminated(number)

    try:
        for number in numbers:
            signal.signal(number, terminate)
    except ValueError:
        numbers = []  # Only the main thread can install handlers.
    try:
        yield
    finally:
        for number in numbers:
            signal.signal(number, signal.SIG_DFL)


def transcribe_cli():
    # Initialize the argument parser
    parser = argparse.ArgumentParser(
        description="Transcribe audio from a local file path or an HTTP(S) URL."
    )

    parser.add_argument(
        "--version",
        action=PackageVersionAction,
    )
    parser.add_argument(
        "--language", help="Transcription language (overrides TRANSCRIPT_LANGUAGE)."
    )
    parser.add_argument(
        "--model", help="Backend model (overrides TRANSCRIPT_MODEL_NAME)."
    )
    parser.add_argument(
        "--prompt",
        help="Transcription prompt, e.g. names and vocabulary (overrides TRANSCRIPT_PROMPT).",
    )
    parser.add_argument(
        "mp3_url",
        metavar="source",
        nargs="?",
        type=str,
        help="Local file path or HTTP(S) URL of the audio to transcribe.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--refresh-source",
        action="store_true",
        help="Download the HTTP(S) source again and rebuild if its bytes changed.",
    )
    modes.add_argument(
        "--show-cache",
        action="store_true",
        help="List published transcripts for the source and exit.",
    )
    modes.add_argument(
        "--show-config",
        action="store_true",
        help="Show effective settings and check local tools, then exit.",
    )
    modes.add_argument(
        "--restore-last-success",
        action="store_true",
        help=(
            "Restore the previous complete transcripts locally without transcription. "
            "Complete current transcripts are kept: run it again to switch back."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write one JSON object mapping formats to output paths on success.",
    )
    backend_choices = ("groq", "mlx", "voxhelm", "whisper-cpp")
    parser.add_argument(
        "--backend",
        choices=backend_choices,
        help=(
            "Overrides TRANSCRIPT_BACKEND. Choose 'groq' for Groq-based transcription, "
            "'mlx' for MLX-based local transcription, 'voxhelm' for a remote "
            "Voxhelm service, or 'whisper-cpp' for whisper-cpp based local "
            "transcription (default)."
        ),
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress transcription progress lines."
    )
    parser.add_argument(
        "--processors",
        type=positive_processors,
        help=(
            "Positive integer number of parts whisper-cpp cuts the audio into and transcribes "
            "at the same time, on the CPU or the GPU (default 1). Higher values are faster "
            "but often produce wrong or invented text at the cuts. Only applies to the "
            "whisper-cpp backend."
        ),
    )
    args = parser.parse_args()
    mp3_url = args.mp3_url
    if args.show_config and mp3_url is not None:
        parser.error("--show-config takes no source")
    if not args.show_config and mp3_url is None:
        parser.error("a source is required")
    if args.refresh_source:
        from .episode_paths import is_url

        try:
            remote = is_url(mp3_url)
        except ValueError:
            remote = False
        if not remote:
            parser.error("--refresh-source requires an HTTP(S) URL")
    if args.json and (args.show_cache or args.show_config):
        parser.error("--json applies only to transcription and --restore-last-success")
    if args.show_cache or args.show_config:
        from .inspection import show_cache, show_config

        try:
            status = show_cache(mp3_url) if args.show_cache else show_config(args)
        except (RuntimeError, ValueError, OSError):
            sys.exit("Inspection failed. Check the configuration and cache paths.")
        sys.exit(status)

    try:
        # Everything below needs the settings, the error report included.
        from .runtime import settings as _settings  # noqa: F401
    except (RuntimeError, OSError) as error:
        sys.exit(f"Invalid configuration: {display_path(error)}")

    result_fd = _divert_stdout_to_stderr() if args.json else None
    console = Console(stderr=args.json)
    try:
        with _termination_as_interrupt():
            paths = _run(args, backend_choices, console)

        if result_fd is not None:
            with open(result_fd, "w", encoding="utf-8") as result:
                result.write(
                    json.dumps({name: str(path) for name, path in paths.items()}) + "\n"
                )
        elif args.restore_last_success:
            for name, path in paths.items():
                print_output_path(console, f"Restored {name}:", path)
            console.print("Last-success restore complete!", style="green")
        else:
            for name, path in paths.items():
                print_output_path(
                    console, f"Transcript in {name} format saved to:", path, "green"
                )
            console.print("[green]Transcription complete![/green]")
        sys.exit(0)
    except KeyboardInterrupt as exc:
        from .single_track import _EPISODE_LOCK_RELEASE_WARNING

        # The terminal may be gone after SIGHUP.
        with suppress(OSError):
            print("Aborted.", file=sys.stderr)
            if _EPISODE_LOCK_RELEASE_WARNING in getattr(exc, "__notes__", ()):
                print(_EPISODE_LOCK_RELEASE_WARNING, file=sys.stderr)
        sys.exit(128 + exc.number if isinstance(exc, _Terminated) else 130)
    except Exception as e:
        from .audio import safe_diagnostic
        from .single_track import _EPISODE_LOCK_RELEASE_WARNING

        console.print(
            f"Error during transcription: {safe_diagnostic(str(e))}",
            style="red",
            markup=False,
            emoji=False,
            soft_wrap=True,
        )
        if _EPISODE_LOCK_RELEASE_WARNING in getattr(e, "__notes__", ()):
            console.print(_EPISODE_LOCK_RELEASE_WARNING, style="yellow", markup=False)
        exit(1)


def _run(args: argparse.Namespace, backend_choices: tuple[str, ...], console: Console):
    mp3_url = args.mp3_url
    from .progress import print_progress, quiet_progress
    from .audio import safe_display_source
    from .config import check_ffmpeg
    from . import restore_last_success, settings, transcribe

    if args.restore_last_success:
        return restore_last_success(mp3_url)
    backend_name = args.backend or settings.transcript_backend
    if backend_name not in backend_choices:
        print(
            f"TRANSCRIPT_BACKEND must be one of {', '.join(backend_choices)}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not args.quiet:
        print_progress(
            f"Starting transcription for: {safe_display_source(mp3_url)}",
            style="blue",
        )
    check_ffmpeg()
    run_settings = effective_settings(settings, args)
    if args.processors is not None and backend_name != "whisper-cpp":
        print(
            "--processors only applies to whisper-cpp and will be ignored.",
            file=sys.stderr,
        )
    backend: backends.TranscriptionBackend
    if backend_name == "mlx":
        if importlib.util.find_spec("mlx_whisper") is None:
            console.print("MLX backend dependencies are not installed.", style="red")
            console.print(
                'Install them with: pip install "podcast-transcript[mlx]" '
                'or uv tool install "podcast-transcript[mlx]".',
                markup=False,
                soft_wrap=True,
            )
            console.print(
                'In a checkout of this repo: uv pip install -e ".[mlx]" '
                "or uv sync (or uv sync --extra mlx).",
                markup=False,
                soft_wrap=True,
            )
            console.print(
                'Or run without installing: uvx --from "podcast-transcript[mlx]" transcribe --backend mlx <audio_source>',
                markup=False,
                soft_wrap=True,
            )
            console.print("Note: MLX runs on macOS on Apple Silicon.", style="dim")
            exit(1)
        backend = mlx_from_settings(run_settings)
    elif backend_name == "voxhelm":
        backend = voxhelm_from_settings(run_settings)
    elif backend_name == "groq":
        backend = groq_from_settings(run_settings)
    else:
        backend = whisper_cpp_from_settings_and_args(run_settings, args)
    token = quiet_progress.set(args.quiet)
    try:
        if args.refresh_source:
            return transcribe(mp3_url, backend, refresh_source=True)
        return transcribe(mp3_url, backend)
    finally:
        quiet_progress.reset(token)


if __name__ == "__main__":
    transcribe_cli()
