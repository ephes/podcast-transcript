import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

import podcast_transcript
from podcast_transcript import groq_from_settings, voxhelm_from_settings
from podcast_transcript.config import Settings


@pytest.fixture
def whisper_files(tmp_path, monkeypatch):
    from podcast_transcript import settings

    monkeypatch.setattr(settings, "transcript_home", tmp_path)
    install_whisper_files(settings, tmp_path, monkeypatch)


def install_whisper_files(settings, tmp_path, monkeypatch, model="ggml-large-v3.bin"):
    executable = tmp_path / "whisper-cli"
    executable.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    settings.whisper_cpp_models_dir.mkdir(exist_ok=True)
    (settings.whisper_cpp_models_dir / model).write_bytes(b"synthetic model")


def test_cli_mlx_missing_deps_shows_actionable_message(monkeypatch, capsys):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transcribe",
            "--backend",
            "mlx",
            "https://example.com/audio.mp3",
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        podcast_transcript.transcribe_cli()

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    normalized = " ".join(combined.split())
    assert "podcast-transcript[mlx]" in normalized
    assert "uv sync" in normalized
    assert "--extra" in normalized
    # A command broken over two lines cannot be copied.
    for command in (
        'uv tool install "podcast-transcript[mlx]"',
        'uvx --from "podcast-transcript[mlx]" transcribe --backend mlx',
    ):
        assert command in combined


@pytest.mark.parametrize("value", [None, ""])
def test_groq_from_settings_requires_api_key(tmp_path, monkeypatch, value):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path))
    if value is None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GROQ_API_KEY", value)

    settings = Settings()

    with pytest.raises(ValueError, match="GROQ_API_KEY is not set"):
        groq_from_settings(settings)


def test_cli_groq_without_key_fails_before_transcription(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings()
    monkeypatch.setattr(podcast_transcript, "settings", settings)
    calls = []
    monkeypatch.setattr(
        podcast_transcript, "transcribe", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--backend", "groq", "synthetic.wav"]
    )

    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()

    assert error.value.code == 1
    assert calls == []
    output = " ".join(capsys.readouterr().out.split())
    assert "GROQ_API_KEY is not set" in output
    assert "--backend groq" in output


def test_cli_help_does_not_warn_about_groq_key(tmp_path):
    # Exercise package import and argument parsing in a fresh interpreter.
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRANSCRIPT_", "GROQ_", "VOXHELM_"))
    }
    environment["PATH"] = str(tmp_path)
    environment["TRANSCRIPT_HOME"] = str(tmp_path / "home")
    environment["TRANSCRIPT_DIR"] = str(tmp_path / "out")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.argv = ['transcribe', '--help']; "
            "import podcast_transcript; podcast_transcript.transcribe_cli()",
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )

    assert result.returncode == 0
    assert not (tmp_path / "home").exists()
    assert not (tmp_path / "out").exists()
    assert "--backend" in result.stdout
    assert "GROQ_API_KEY" not in result.stdout + result.stderr
    assert "warning" not in (result.stdout + result.stderr).lower()


def test_voxhelm_from_settings_requires_api_base(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.delenv("VOXHELM_API_BASE", raising=False)
    monkeypatch.setenv("VOXHELM_API_KEY", "secret-token")

    settings = Settings()

    with pytest.raises(ValueError, match="VOXHELM_API_BASE is not set"):
        voxhelm_from_settings(settings)


def test_voxhelm_from_settings_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setenv("VOXHELM_API_BASE", "https://voxhelm.example")
    monkeypatch.delenv("VOXHELM_API_KEY", raising=False)

    settings = Settings()

    with pytest.raises(ValueError, match="VOXHELM_API_KEY is not set"):
        voxhelm_from_settings(settings)


@pytest.mark.parametrize(
    "backend_name", [None, "whisper-cpp", "groq", "mlx", "voxhelm"]
)
@pytest.mark.parametrize("custom", [False, True])
def test_cli_successful_backend_dispatch(
    tmp_path, monkeypatch, capsys, backend_name, custom
):
    from podcast_transcript import backends

    # Use real settings/factories with invented values; native MLX is never imported.
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if backend_name == "groq":
        monkeypatch.setenv("GROQ_API_KEY", "invented-groq-key")
    monkeypatch.setenv("VOXHELM_API_BASE", "https://voxhelm.example.test/v1")
    monkeypatch.setenv("VOXHELM_API_KEY", "invented-voxhelm-key")
    for key in ("TRANSCRIPT_MODEL_NAME", "TRANSCRIPT_LANGUAGE", "TRANSCRIPT_PROMPT"):
        monkeypatch.delenv(key, raising=False)
    if custom and backend_name is not None:
        # Exercise env-only selection for Voxhelm and CLI precedence for the others.
        monkeypatch.setenv("TRANSCRIPT_BACKEND", "voxhelm")
    if custom:
        monkeypatch.setenv("TRANSCRIPT_MODEL_NAME", "env-model")
        monkeypatch.setenv("TRANSCRIPT_LANGUAGE", "fr")
        monkeypatch.setenv("TRANSCRIPT_PROMPT", "Synthetic vocabulary")
    settings = Settings()
    monkeypatch.setattr(podcast_transcript, "settings", settings)
    monkeypatch.setattr(backends, "settings", settings)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    source = tmp_path / "local audio.wav"
    source.write_bytes(b"synthetic source")
    args = ["transcribe", str(source)]
    if backend_name is not None and not (custom and backend_name == "voxhelm"):
        args.extend(["--backend", backend_name])
    if custom:
        args.extend(
            [
                "--processors",
                "7",
                "--model",
                "whisper-large-v3-turbo",
                "--language",
                "de",
                "--prompt",
                "CLI vocabulary",
            ]
        )
    monkeypatch.setattr(sys, "argv", args)
    selected = backend_name or "whisper-cpp"
    expected_types = {
        "whisper-cpp": backends.WhisperCpp,
        "groq": backends.Groq,
        "mlx": backends.MLX,
        "voxhelm": backends.Voxhelm,
    }
    default_models = {
        "whisper-cpp": "ggml-large-v3.bin",
        "groq": "whisper-large-v3",
        "mlx": "mlx-community/whisper-large-v3-mlx",
        "voxhelm": "gpt-4o-mini-transcribe",
    }
    if selected == "whisper-cpp":
        install_whisper_files(
            settings,
            tmp_path,
            monkeypatch,
            "whisper-large-v3-turbo" if custom else default_models[selected],
        )
    paths = {
        name: tmp_path / filename
        for name, filename in [
            ("DOTe", "out.dote.json"),
            ("podlove", "out.podlove.json"),
            ("WebVTT", "out.webvtt"),
            ("SRT", "out.srt"),
            ("plain text", "out.txt"),
        ]
    }
    calls = []

    def fake_transcribe(url, backend):
        calls.append(url)
        assert url == str(source)
        assert type(backend) is expected_types[selected]
        assert backend.model_name == (
            "whisper-large-v3-turbo" if custom else default_models[selected]
        )
        assert backend.language == ("de" if custom else "en")
        from podcast_transcript.single_track import backend_cache_metadata

        metadata = backend_cache_metadata(backend)
        assert metadata["language"] == ("de" if custom else "en")
        assert metadata["model"] == backend.model_name
        assert backend.prompt == ("CLI vocabulary" if custom else "podcast-transcript")
        assert metadata["prompt"] == backend.prompt
        if selected == "whisper-cpp":
            assert backend.processors == (7 if custom else 1)
            assert (
                backend.model_path
                == settings.whisper_cpp_models_dir / backend.model_name
            )
            assert settings.groq_api_key is None
        elif selected == "groq":
            assert backend.api_key == "invented-groq-key"
        elif selected == "voxhelm":
            assert backend.api_base == "https://voxhelm.example.test/v1"
            assert backend.api_key == "invented-voxhelm-key"
        else:
            assert backend.word_timestamps is False
            assert settings.groq_api_key is None
        for path in paths.values():
            path.write_text("synthetic output")
        return paths

    monkeypatch.setattr(podcast_transcript, "transcribe", fake_transcribe)
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    assert settings.transcript_language == ("fr" if custom else "en")
    assert settings.transcript_prompt == (
        "Synthetic vocabulary" if custom else "podcast-transcript"
    )
    assert calls == [str(source)]
    captured = capsys.readouterr()
    assert ("--processors" in captured.err) == (custom and selected != "whisper-cpp")
    output = captured.out
    assert "Transcription complete!" in output
    if selected != "groq":
        assert "GROQ_API_KEY" not in output
    for name, path in paths.items():
        assert name in output
        assert "".join(str(path).split()) in "".join(output.split())


def test_cli_pipeline_failure_exits_one(whisper_files, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["transcribe", "synthetic.wav"])
    calls = []

    def fail(url, backend):
        calls.append(url)
        raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(podcast_transcript, "transcribe", fail)
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 1
    assert calls == ["synthetic.wav"]
    output = capsys.readouterr().out
    assert "synthetic pipeline failure" in output
    assert "Transcription complete" not in output


def test_cli_help_describes_local_and_http_audio(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["transcribe", "--help"])
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    output = " ".join(capsys.readouterr().out.lower().split())
    assert "local file path" in output
    assert "http(s) url" in output
    assert "source" in output


@pytest.mark.parametrize("value", ["-1", "0"])
def test_processors_rejected_before_backend_or_pipeline(
    mocker, monkeypatch, capsys, value
):
    factory = mocker.patch.object(
        podcast_transcript, "whisper_cpp_from_settings_and_args"
    )
    pipeline = mocker.patch.object(podcast_transcript, "transcribe")
    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--processors", value, "synthetic.wav"]
    )
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 2
    assert "positive integer" in capsys.readouterr().err
    factory.assert_not_called()
    pipeline.assert_not_called()


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_whisper_constructor_requires_positive_integer(value):
    from podcast_transcript.backends import WhisperCpp

    with pytest.raises(ValueError, match="positive integer"):
        WhisperCpp(processors=value)


@pytest.mark.parametrize("args,expected", [([], 1), (["--processors", "4"], 4)])
def test_processor_count_reaches_whisper_argv(
    whisper_files, mocker, monkeypatch, tmp_path, args, expected
):
    from podcast_transcript import backends

    command = mocker.patch.object(backends, "run_checked")

    def pipeline(source, backend):
        backend.run_whisper_cli(tmp_path / "synthetic.wav", tmp_path / "output")
        return {}

    mocker.patch.object(podcast_transcript, "transcribe", side_effect=pipeline)
    monkeypatch.setattr(sys, "argv", ["transcribe", "synthetic.wav", *args])
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    argv = command.call_args.args[0]
    assert argv[argv.index("-p") + 1] == str(expected)


_LITERAL_OUTPUT_NAMES = [
    ("DOTe", "episode.dote.json"),
    ("podlove", "episode.podlove.json"),
    ("WebVTT", "episode.webvtt"),
    ("SRT", "episode.srt"),
    ("plain text", "episode.txt"),
]


def _literal_output_paths(tmp_path):
    # Rich markup, an emoji code, spaces and umlauts in a path long enough to
    # exceed Rich's default 80-column width when stdout is not a terminal.
    target = (
        tmp_path
        / "[bold]Mix[/bold] Übergröße :cat: [red]"
        / "a very long directory name with spaces für Größenprüfung"
    )
    target.mkdir(parents=True)
    paths = {}
    for name, filename in _LITERAL_OUTPUT_NAMES:
        path = target / filename
        path.write_text("synthetic output")
        paths[name] = path
    return paths


def test_cli_success_prints_literal_output_paths(
    whisper_files, tmp_path, monkeypatch, capsys
):
    paths = _literal_output_paths(tmp_path)
    source = tmp_path / "local audio.wav"
    source.write_bytes(b"synthetic source")
    monkeypatch.setattr(sys, "argv", ["transcribe", str(source)])
    monkeypatch.setattr(podcast_transcript, "transcribe", lambda url, backend: paths)
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    for name, path in paths.items():
        assert f"Transcript in {name} format saved to: {path}" in lines
    assert "Transcription complete!" in lines


def test_cli_restore_prints_literal_output_paths(tmp_path, monkeypatch, capsys):
    paths = _literal_output_paths(tmp_path)
    calls = []

    def fake_restore(url):
        calls.append(url)
        return paths

    monkeypatch.setattr(
        sys, "argv", ["transcribe", "synthetic.wav", "--restore-last-success"]
    )
    monkeypatch.setattr(podcast_transcript, "restore_last_success", fake_restore)
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    assert calls == ["synthetic.wav"]
    lines = capsys.readouterr().out.splitlines()
    for name, path in paths.items():
        assert f"Restored {name}: {path}" in lines
    assert "Last-success restore complete!" in lines


@pytest.mark.parametrize(
    "dirname", ["tab\there", "line\nbreak", "carriage\rreturn", "esc\x1b[31mred"]
)
def test_cli_escapes_unprintable_output_paths(
    whisper_files, tmp_path, monkeypatch, capsys, dirname
):
    path = tmp_path / dirname / "episode.txt"
    monkeypatch.setattr(sys, "argv", ["transcribe", "synthetic.wav"])
    monkeypatch.setattr(
        podcast_transcript, "transcribe", lambda url, backend: {"plain text": path}
    )
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"Transcript in plain text format saved to: {str(path)!r}" in lines


def test_output_path_style_ends_with_label():
    from io import StringIO

    from rich.console import Console

    buffer = StringIO()
    console = Console(
        file=buffer, force_terminal=True, color_system="standard", no_color=False
    )
    podcast_transcript.print_output_path(
        console, "Transcript in DOTe format saved to:", "/out/[bold]x.json", "green"
    )
    output = buffer.getvalue()
    label_end = output.index("saved to:") + len("saved to:")
    reset = output.index("\x1b[0m", label_end)
    assert output[reset:] == "\x1b[0m /out/[bold]x.json\n"


@pytest.mark.parametrize("missing", ["ffmpeg", "whisper-cli", "model"])
def test_cli_preflight_stops_before_source_access(
    tmp_path, monkeypatch, capsys, missing
):
    from podcast_transcript import settings

    monkeypatch.setattr(settings, "transcript_home", tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    for command in {"ffmpeg", "whisper-cli"} - {missing}:
        (tmp_path / command).touch(mode=0o700)
    monkeypatch.setattr(
        podcast_transcript, "transcribe", lambda *_: pytest.fail("pipeline started")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["transcribe", "--model", "selected.bin", "https://example.test/a.mp3"],
    )
    with pytest.raises(SystemExit) as result:
        podcast_transcript.transcribe_cli()
    assert result.value.code == 1
    expected = (
        str(settings.whisper_cpp_models_dir / "selected.bin")
        if missing == "model"
        else missing
    )
    assert expected in capsys.readouterr().out


def test_cli_version_without_package_metadata(monkeypatch, capsys):
    def missing(_name):
        raise podcast_transcript.PackageNotFoundError("podcast-transcript")

    monkeypatch.setattr(podcast_transcript, "version", missing)
    monkeypatch.setattr(sys, "argv", ["transcribe", "--version"])
    with pytest.raises(SystemExit) as result:
        podcast_transcript.transcribe_cli()
    assert result.value.code == 0
    assert "unknown" in capsys.readouterr().out


def test_package_exposes_backends_lazily():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import podcast_transcript, sys; "
            "assert 'podcast_transcript.backends' not in sys.modules; "
            "assert getattr(podcast_transcript, 'config.missing', None) is None; "
            "assert 'podcast_transcript.config' not in sys.modules; "
            "print(podcast_transcript.backends.WhisperCpp.__name__)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "WhisperCpp"


def test_cli_model_preflight_shows_unprintable_path_literally(
    tmp_path, monkeypatch, capsys
):
    from podcast_transcript import settings

    monkeypatch.setattr(settings, "transcript_home", tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    for command in ("ffmpeg", "whisper-cli"):
        (tmp_path / command).touch(mode=0o700)
    monkeypatch.setattr(
        podcast_transcript, "transcribe", lambda *_: pytest.fail("pipeline started")
    )
    model = ":smile:\nmodel.bin"
    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--model", model, "https://example.test/a.mp3"]
    )
    with pytest.raises(SystemExit) as result:
        podcast_transcript.transcribe_cli()
    assert result.value.code == 1
    output = capsys.readouterr().out
    assert repr(str(settings.whisper_cpp_models_dir / model)) in output


def test_cli_prompt_changes_backend_prompt_and_cache_identity(
    episode, monkeypatch, capsys
):
    import json

    from podcast_transcript import config
    from single_track_test import RecordingBackend

    store, _ = episode
    backends = []

    def recording_backend(run_settings):
        backend = RecordingBackend("old", "prompted transcript")
        backend.prompt = run_settings.transcript_prompt
        backends.append(backend)
        return backend

    monkeypatch.setattr(config, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(podcast_transcript, "groq_from_settings", recording_backend)

    def run(*options):
        argv = ["transcribe", "--backend", "groq", *options, store.url]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as error:
            podcast_transcript.transcribe_cli()
        assert error.value.code == 0, capsys.readouterr().out
        return backends[-1]

    unchanged = run()
    assert unchanged.prompt == "podcast-transcript"
    assert unchanged.calls == []

    prompted = run("--prompt", "Wagtail, Django")
    assert prompted.prompt == "Wagtail, Django"
    assert len(prompted.calls) == 2
    assert json.loads(store.cache_metadata_path.read_text())["prompt"] == (
        "Wagtail, Django"
    )
    assert "prompted transcript" in store.output_path(".txt").read_text()

    cached = run("--prompt", "Wagtail, Django")
    assert cached.calls == []


@pytest.mark.parametrize("message", ["Mix [/] [bold]x[/bold].wav :smile:" * 5, "a\nb"])
def test_print_progress_keeps_one_literal_line(message, capsys):
    from podcast_transcript.progress import print_progress

    print_progress(message)
    assert (
        capsys.readouterr().out
        == (message if message.isprintable() else repr(message)) + "\n"
    )


def inspect_cli(*arguments):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from podcast_transcript import transcribe_cli; transcribe_cli()",
            *arguments,
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_show_cache_reports_fake_publication(episode, monkeypatch, tmp_path):
    store, _ = episode
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    previous = store.podcast_dir / ".previous-transcripts"
    previous.mkdir()
    result = inspect_cli("--show-cache", store.url)
    assert result.returncode == 0, result.stderr
    for suffix in (".srt", ".dote.json", ".txt", ".webvtt", ".podlove.json"):
        assert f": {store.output_path(suffix)}\n" in result.stdout
    assert str(previous) in result.stdout
    assert "backend: RecordingBackend" in result.stdout
    assert "model: old" in result.stdout
    assert "language: en" in result.stdout
    assert "prompt" not in result.stdout


@pytest.mark.parametrize(
    "arguments,status",
    [
        (
            [
                "--show-cache",
                "https://example.invalid/audio?token=synthetic-query-token",
            ],
            1,
        ),
        (["--show-config"], 1),
        (["--show-cache"], 2),
        ([], 2),
        (["--show-config", "--restore-last-success"], 2),
        (["--show-config", "unwanted.wav"], 2),
    ],
)
def test_inspection_without_store(tmp_path, monkeypatch, arguments, status):
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "")
    result = inspect_cli(*arguments)
    assert result.returncode == status
    assert not list(tmp_path.iterdir())
    assert "synthetic-query-token" not in result.stdout + result.stderr
    if arguments == ["--show-config"]:
        assert "ggml-large-v3.bin (default)" in result.stdout
        assert "ffmpeg" in result.stdout


def test_show_config_sources_and_secrets(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "TRANSCRIPT_BACKEND=groq\nTRANSCRIPT_LANGUAGE=fr\nTRANSCRIPT_PROMPT=vocabulary\nGROQ_API_KEY=dotenv-secret\n"
    )
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("TRANSCRIPT_LANGUAGE", "de")
    monkeypatch.setenv("TRANSCRIPT_MODEL_NAME", "")
    monkeypatch.setenv("VOXHELM_API_BASE", "https://example.test/?key=query-secret")
    monkeypatch.setenv("PATH", str(tmp_path))
    for tool in ("ffmpeg", "ffprobe"):
        (tmp_path / tool).touch(mode=0o700)
    result = inspect_cli("--show-config", "--prompt", "flag vocabulary")
    assert result.returncode == 0, result.stderr
    for line in (
        "TRANSCRIPT_BACKEND = groq (.env)",
        "TRANSCRIPT_MODEL_NAME = whisper-large-v3 (default)",
        "TRANSCRIPT_LANGUAGE = de (environment)",
        "TRANSCRIPT_PROMPT = flag vocabulary (flag)",
        "GROQ_API_KEY = set (.env)",
        "VOXHELM_API_KEY = not set (default)",
        "Tool preflight: OK",
    ):
        assert line in result.stdout.splitlines()
    for secret in ("dotenv-secret", "query-secret"):
        assert secret not in result.stdout + result.stderr
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(
    ("dotenv", "message"),
    [
        (
            "GROQ_API_KEY=first-token\nGROQ_API_KEY=second-token",
            "Duplicate dotenv key: GROQ_API_KEY.",
        ),
        (
            "TRANSCRIPT_MEDIA_TIMEOUT=invalid",
            "Invalid value for TRANSCRIPT_MEDIA_TIMEOUT.",
        ),
    ],
)
def test_show_config_identifies_invalid_setting(tmp_path, monkeypatch, dotenv, message):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    (tmp_path / ".env").write_text(dotenv)
    result = inspect_cli("--show-config")
    assert result.returncode == 1
    assert message in result.stderr
    for secret in ("first-token", "second-token"):
        assert secret not in result.stdout + result.stderr


def test_show_config_redacts_overridden_and_encoded_keys(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "GROQ_API_KEY=overridden-secret\nTRANSCRIPT_PROMPT=about overridden-secret\n"
    )
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "current-secret")
    monkeypatch.setenv("VOXHELM_API_BASE", "https://example.test/%63urrent-secret/v1")
    result = inspect_cli("--show-config")
    output = result.stdout + result.stderr
    assert "TRANSCRIPT_PROMPT = [redacted] (.env)" in result.stdout.splitlines()
    assert "VOXHELM_API_BASE = [redacted] (environment)" in result.stdout.splitlines()
    for secret in ("overridden-secret", "urrent-secret"):
        assert secret not in output


def test_show_config_withholds_values_with_overlapping_or_escaped_keys(
    tmp_path, monkeypatch
):
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_\n")
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_private-suffix")
    monkeypatch.setenv("VOXHELM_API_KEY", "back\\slash-key")
    monkeypatch.setenv("TRANSCRIPT_PROMPT", "about gsk_private-suffix")
    monkeypatch.setenv("TRANSCRIPT_MODEL_NAME", "tab\tback\\slash-key.bin")
    monkeypatch.setenv("PATH", str(tmp_path))
    for tool in ("ffmpeg", "ffprobe", "whisper-cli"):
        (tmp_path / tool).touch(mode=0o700)
    for seed in ("0", "1", "2", "3"):
        monkeypatch.setenv("PYTHONHASHSEED", seed)
        result = inspect_cli("--show-config", "--backend", "whisper-cpp")
        lines = result.stdout.splitlines()
        assert "TRANSCRIPT_PROMPT = [redacted] (environment)" in lines
        assert "TRANSCRIPT_MODEL_NAME = [redacted] (environment)" in lines
        assert "Tool preflight: [redacted]" in lines
        for secret in ("private-suffix", "slash-key"):
            assert secret not in result.stdout + result.stderr


def test_show_config_preflight_checks_raw_model_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("VOXHELM_API_KEY", "quote'key")
    monkeypatch.setenv("TRANSCRIPT_MODEL_NAME", "a\"b\tquote'key.bin")
    monkeypatch.setenv("PATH", str(tmp_path))
    for tool in ("ffmpeg", "ffprobe", "whisper-cli"):
        (tmp_path / tool).touch(mode=0o700)
    result = inspect_cli("--show-config", "--backend", "whisper-cpp")
    assert result.returncode == 1
    assert "Tool preflight: [redacted]" in result.stdout.splitlines()
    assert "key" not in (result.stdout + result.stderr).replace("_API_KEY", "")


def test_cli_interrupt_while_reporting_restore(monkeypatch, capsys):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["transcribe", "--restore-last-success", "source"])
    monkeypatch.setattr(
        podcast_transcript, "restore_last_success", lambda _: {"txt": "out.txt"}
    )
    monkeypatch.setattr(podcast_transcript, "print_output_path", interrupted)
    with pytest.raises(SystemExit) as error:
        podcast_transcript.transcribe_cli()
    assert error.value.code == 130
    assert "Aborted." in capsys.readouterr().err


@pytest.mark.parametrize("mode", [["--show-config"], ["--show-cache", "source.wav"]])
def test_json_rejects_inspection_modes(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path / "home"))
    result = inspect_cli("--json", *mode)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--json applies only to" in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["local.mp3"],
        ["--show-config"],
        ["--show-cache", "https://example.test/a"],
        ["--restore-last-success", "https://example.test/a"],
    ],
)
def test_refresh_requires_url_transcription(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["transcribe", "--refresh-source", *args])
    with pytest.raises(SystemExit) as exc:
        podcast_transcript.transcribe_cli()
    assert exc.value.code == 2


def test_cli_refresh_source(monkeypatch, mocker, whisper_files):
    url = "https://example.test/audio.mp3"
    monkeypatch.setattr(sys, "argv", ["transcribe", "--refresh-source", url])
    mocker.patch("podcast_transcript.config.check_ffmpeg")
    pipeline = mocker.patch.object(podcast_transcript, "transcribe", return_value={})
    with pytest.raises(SystemExit) as exc:
        podcast_transcript.transcribe_cli()
    assert exc.value.code == 0
    pipeline.assert_called_once_with(url, mocker.ANY, refresh_source=True)


@pytest.mark.parametrize(
    ("dotenv", "directory", "message"),
    [
        (
            "GROQ_API_KEY=first-token\nGROQ_API_KEY=second-token",
            "out",
            "Duplicate dotenv key: GROQ_API_KEY.",
        ),
        ("", "file/out", "file"),
    ],
)
@pytest.mark.parametrize("arguments", [[], ["--json"], ["--restore-last-success"]])
def test_unusable_configuration_is_reported_in_one_line(
    tmp_path, monkeypatch, dotenv, directory, message, arguments
):
    (tmp_path / "file").touch()
    (tmp_path / ".env").write_text(dotenv)
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / directory))
    result = inspect_cli(*arguments, "episode.mp3")
    assert result.returncode == 1
    assert result.stdout == ""
    (line,) = result.stderr.splitlines()
    assert line.startswith("Invalid configuration: ")
    assert message in line
    assert "-token" not in line


def test_missing_whisper_model_names_the_download(tmp_path, monkeypatch):
    from podcast_transcript import check_whisper_tools

    monkeypatch.setattr(shutil, "which", lambda name: name)
    model = tmp_path / "ggml-large-v3.bin"
    with pytest.raises(RuntimeError, match="does not exist") as error:
        check_whisper_tools(model)
    assert str(model) in str(error.value)
    assert "https://huggingface.co/ggerganov/whisper.cpp" in str(error.value)
    # A link to an existing file is a different problem.
    (tmp_path / "real.bin").touch()
    model.symlink_to("real.bin")
    with pytest.raises(RuntimeError, match="Expected a regular"):
        check_whisper_tools(model)


@pytest.fixture
def mlx_cli(tmp_path, monkeypatch, fake_mlx):
    fake_mlx("")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRANSCRIPT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRANSCRIPT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for tool in ("ffmpeg", "ffprobe"):
        (tmp_path / tool).touch(mode=0o700)
    (tmp_path / "file").touch()
    (tmp_path / "model").mkdir()
    (tmp_path / "link").symlink_to("model")

    def run(*arguments):
        return inspect_cli("--backend", "mlx", *arguments)

    return run


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("~/missing", "~/missing does not exist"),
        ("./missing", "./missing does not exist"),
        ("../missing", "../missing does not exist"),
        ("/missing-model/weights", "/missing-model/weights does not exist"),
        ("~/file", "Expected an MLX model directory"),
        ("./link", "Expected an MLX model directory"),
    ],
)
def test_unusable_local_mlx_model_is_reported_before_the_source(
    tmp_path, mlx_cli, model, message
):
    preflight = mlx_cli("--show-config", "--model", model)
    assert preflight.returncode == 1
    assert message in preflight.stdout.splitlines()[-1]
    run = mlx_cli("--model", model, "missing-source.mp3")
    assert run.returncode == 1
    assert message in " ".join((run.stdout + run.stderr).split())
    assert not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize("model", ["", "org/name", "name", "~/model", "./model"])
def test_mlx_preflight_accepts_hub_names_and_model_directories(mlx_cli, model):
    result = mlx_cli("--show-config", "--model", model)
    assert result.returncode == 0, result.stdout
    assert result.stdout.splitlines()[-1] == "Tool preflight: OK"


def test_mlx_preflight_withholds_a_model_path_containing_a_key(monkeypatch, mlx_cli):
    monkeypatch.setenv("VOXHELM_API_KEY", "quote'key")
    result = mlx_cli("--show-config", "--model", "./a\"b\tquote'key")
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == "Tool preflight: [redacted]"
    assert "key" not in (result.stdout + result.stderr).replace("_API_KEY", "")
