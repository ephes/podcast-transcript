import logging
import os
import socket
import subprocess
import sys
import time
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from podcast_transcript import commands, safe_io
from podcast_transcript.audio import resample_audio
from podcast_transcript.commands import run_checked


@pytest.fixture
def failing_cleanup_log():
    messages = []

    class FailingHandler(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())
            raise RuntimeError("synthetic logging failure")

    handler = FailingHandler()
    safe_io.logger.addHandler(handler)
    try:
        yield messages
    finally:
        safe_io.logger.removeHandler(handler)
        handler.close()


def test_copy_cleanup_preserves_source_error(tmp_path, mocker, failing_cleanup_log):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"replacement")
    target.write_bytes(b"previous")
    descriptors = {}
    close_attempts = []
    real_open, real_close = os.open, os.close
    source_error = OSError("synthetic source read failure")
    budget = safe_io.TranscriptWorkBudget()
    mocker.patch.object(budget, "charge", side_effect=source_error)

    def open_owned(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if path == source or flags & os.O_EXCL:
            descriptors[descriptor] = "input" if path == source else "output"
        return descriptor

    def close_owned(descriptor):
        real_close(descriptor)
        if descriptor in descriptors:
            close_attempts.append(descriptors.pop(descriptor))
            raise OSError("synthetic descriptor close failure")

    mocker.patch.object(os, "open", side_effect=open_owned)
    mocker.patch.object(os, "close", side_effect=close_owned)
    with pytest.raises(OSError) as raised:
        safe_io.copy_file_atomic(source, target, budget=budget)

    assert raised.value is source_error
    assert close_attempts == ["input", "output"]
    assert failing_cleanup_log == [
        "Could not close the transcript input descriptor.",
        "Could not close the staged transcript output descriptor.",
    ]
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".output-*"))


def test_command_cleanup_preserves_timeout(mocker, failing_cleanup_log):
    stdout, stderr = BytesIO(b"partial stdout"), BytesIO(b"bounded diagnostic")
    process = mocker.MagicMock(pid=123, returncode=None, stdout=stdout, stderr=stderr)
    process.__enter__.return_value = process
    mocker.patch.object(subprocess, "Popen", return_value=process)
    clock = mocker.patch.object(time, "monotonic", return_value=100)

    def observe_running_child(*args):
        clock.return_value = 110
        return None

    mocker.patch.object(
        commands,
        "os",
        SimpleNamespace(
            name="posix",
            waitid=observe_running_child,
            P_PID=1,
            WEXITED=2,
            WNOWAIT=4,
            WNOHANG=8,
        ),
    )
    retire = mocker.patch.object(
        commands,
        "_kill_owned_tree",
        side_effect=OSError("synthetic retirement failure"),
    )
    join = mocker.spy(threading.Thread, "join")

    with pytest.raises(
        RuntimeError, match="synthetic timed out after 10 seconds: bounded diagnostic"
    ):
        commands.capture_checked(["synthetic"], description="synthetic", timeout=10)

    retire.assert_called_once_with(process)
    process.__exit__.assert_called_once()
    assert stdout.closed and stderr.closed
    assert (
        len(
            {
                call.args[0]
                for call in join.call_args_list
                if call.kwargs.get("timeout") == 0.2
            }
        )
        == 2
    )
    assert failing_cleanup_log == ["Could not complete owned command tree cleanup."]


@pytest.mark.parametrize("failed_worker", [1, 2])
def test_capture_retires_child_when_drain_worker_construction_fails(
    monkeypatch, failed_worker
):
    retire_before_exit = []

    class BoundedExitPopen(subprocess.Popen):
        def __exit__(self, *args):
            retire_before_exit.append(self.returncode is not None)
            if self.returncode is None:
                self.kill()
            return super().__exit__(*args)

    construct_thread = threading.Thread
    constructor_error = RuntimeError("synthetic thread constructor failure")
    attempts = 0

    def construct_drain_worker(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == failed_worker:
            raise constructor_error
        return construct_thread(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", BoundedExitPopen)
    monkeypatch.setattr(threading, "Thread", construct_drain_worker)

    with pytest.raises(RuntimeError) as raised:
        commands.capture_checked(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            description="synthetic",
            timeout=10,
        )

    assert raised.value is constructor_error
    assert retire_before_exit == [True]


@pytest.mark.parametrize(
    "read_fails, deadline_elapsed, diagnostic",
    [
        (False, False, r"output could not be read \(pipe close failed\)$"),
        (True, False, "output could not be read$"),
        (False, True, "timed out after 10 seconds:"),
    ],
    ids=["close", "read-before-close", "timeout-before-close-fault"],
)
@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_capture_reports_pipe_close_faults(
    monkeypatch, read_fails, deadline_elapsed, diagnostic
):
    monotonic = time.monotonic
    popen = subprocess.Popen
    expired = threading.Event()

    class FailingPipe(BytesIO):
        def read(self, size=-1):
            if read_fails:
                raise OSError("synthetic pipe read failure")
            return super().read(size)

        def close(self):
            if not self.closed:
                super().close()
                if deadline_elapsed:
                    expired.set()
                raise OSError("synthetic pipe close failure")

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        process.stdout.close()
        process.stdout = FailingPipe(b"complete stdout")
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(
        time, "monotonic", lambda: monotonic() + (20 if expired.is_set() else 0)
    )

    with pytest.raises(RuntimeError, match=f"synthetic {diagnostic}"):
        commands.capture_checked(
            [sys.executable, "-c", "pass"], description="synthetic", timeout=10
        )


# A descendant that lives until the test closes its connection. The operating system
# closes the connection when the descendant is killed.
CONNECTED_CHILD = """
import socket, sys
from pathlib import Path
connection = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
Path(sys.argv[2]).write_text("ready")
connection.recv(1)
"""


@pytest.fixture
def child_server():
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)
        yield server


def assert_child_was_killed(server):
    """Read the end of the child's connection; a surviving child would time out."""
    connection, _ = server.accept()
    with connection:
        connection.settimeout(10)
        assert connection.recv(1) == b""


@pytest.mark.parametrize("interrupt", [False, True])
def test_media_abort_kills_owned_child_tree_and_preserves_output(
    tmp_path, monkeypatch, child_server, expire_commands_when, interrupt
):
    # A portable Python helper stands in for ffmpeg, with a child inheriting stderr.
    helper = tmp_path / "helper.py"
    ready = tmp_path / "ready"
    port = child_server.getsockname()[1]
    helper.write_text("""
import subprocess, sys
from pathlib import Path
sys.stderr.buffer.write(b'x' * 5000000)
sys.stderr.flush()
Path(sys.argv[1]).write_bytes(b"partial")
child = subprocess.Popen([sys.executable, "-c", *sys.argv[2:]])
child.wait()
""")
    output = tmp_path / "final.mp3"
    output.write_bytes(b"previous good audio")
    popen = subprocess.Popen
    processes = []

    def launch(cmd, **kwargs):
        if cmd[0] != "ffmpeg":
            return popen(cmd, **kwargs)
        process = popen(
            [
                sys.executable,
                str(helper),
                cmd[-1],
                CONNECTED_CHILD,
                str(port),
                str(ready),
            ],
            **kwargs,
        )
        processes.append(process)
        if interrupt:
            join = threading.Thread.join

            def interrupted(*args, **kw):
                deadline = time.monotonic() + 10
                while not ready.exists():
                    assert time.monotonic() < deadline, "helper child did not start"
                    time.sleep(0.01)
                monkeypatch.setattr(threading.Thread, "join", join)
                raise KeyboardInterrupt

            monkeypatch.setattr(threading.Thread, "join", interrupted)
        return process

    monkeypatch.setattr("podcast_transcript.commands.subprocess.Popen", launch)
    if not interrupt:
        monkeypatch.setattr(
            "podcast_transcript.config.settings.transcript_media_timeout", 1.0
        )
        expire_commands_when(ready.exists, 1)
    error = KeyboardInterrupt if interrupt else RuntimeError
    with pytest.raises(error, **({} if interrupt else {"match": "timed out"})):
        resample_audio(tmp_path / "input.mp3", output)
    assert ready.exists(), "fault must happen after the child was acquired"
    assert_child_was_killed(child_server)
    assert processes[0].poll() is not None  # direct child was reaped
    assert output.read_bytes() == b"previous good audio"
    assert sorted(p.name for p in tmp_path.glob("*.mp3")) == ["final.mp3"]


def test_run_checked_success_and_bounded_failure():
    run_checked([sys.executable, "-c", "pass"], description="Synthetic helper")
    with pytest.raises(RuntimeError) as error:
        run_checked(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.buffer.write(b'x'*10000+b'\\xff'); sys.exit(7)",
            ],
            description="Synthetic helper",
        )
    assert "exit code 7" in str(error.value)
    assert len(str(error.value)) < 3000
    assert "\ufffd" in str(error.value)


@pytest.mark.parametrize("value", [0, -1, "nan", "inf", "bad"])
@pytest.mark.parametrize(
    "attribute", ["transcript_media_timeout", "transcript_local_transcription_timeout"]
)
def test_invalid_command_budgets_fail_before_spawn(monkeypatch, value, attribute):
    from podcast_transcript.config import settings
    from podcast_transcript.backends import WhisperCpp

    monkeypatch.setattr(settings, attribute, value)

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("invalid command budget reached subprocess")

    monkeypatch.setattr(subprocess, "Popen", unexpected_spawn)
    with pytest.raises(ValueError, match="positive finite seconds"):
        if attribute == "transcript_media_timeout":
            run_checked(["synthetic-helper"], description="Invalid budget")
        else:
            WhisperCpp().run_whisper_cli(Path("synthetic.wav"), Path("synthetic.json"))


def test_whisper_cli_uses_separate_transcription_budget(mocker, tmp_path):
    from podcast_transcript.config import settings
    from podcast_transcript.backends import WhisperCpp

    mocker.patch.object(settings, "transcript_media_timeout", 10)
    mocker.patch.object(settings, "transcript_local_transcription_timeout", 100)
    run = mocker.patch("podcast_transcript.backends.run_checked")
    WhisperCpp(processors=3).run_whisper_cli(
        tmp_path / "input.wav", tmp_path / "output"
    )
    assert run.call_args.kwargs["timeout"] == 100
    assert run.call_args.args[0][0] == "whisper-cli"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group ownership")
@pytest.mark.parametrize("status", [0, 7])
def test_completed_leader_retires_pipe_detached_descendants(
    tmp_path, monkeypatch, child_server, expire_commands_when, status
):
    import signal

    ready = tmp_path / "ready"
    port = child_server.getsockname()[1]
    parent = (
        "import subprocess,sys,time; from pathlib import Path; "
        "subprocess.Popen([sys.executable,'-c',*sys.argv[1:]], "
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        "\nwhile not Path(sys.argv[3]).exists(): time.sleep(0.01)\n"
        f"sys.exit({status})"
    )
    # An unrelated owned-by-test process must not receive the command's group signal.
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
    )
    killpg = os.killpg
    signaled = []

    def signal_owned(group, sig):
        signaled.append(group)
        assert group != os.getpgrp()
        assert group != unrelated.pid
        return killpg(group, sig)

    monkeypatch.setattr(os, "killpg", signal_owned)
    expire_commands_when(lambda: False, 0)  # The command budget never runs out.
    try:
        args = [sys.executable, "-c", parent, CONNECTED_CHILD, str(port)]
        args.append(str(ready))
        if status:
            with pytest.raises(RuntimeError, match="exit code 7"):
                commands.capture_checked(args, description="Synthetic tree", timeout=5)
        else:
            assert (
                commands.capture_checked(args, description="Synthetic tree", timeout=5)
                == b""
            )
        assert ready.exists()
        assert_child_was_killed(child_server)
        assert signaled
        assert unrelated.poll() is None
    finally:
        killpg(unrelated.pid, signal.SIGKILL)
        unrelated.wait()


def test_copy_refuses_source_rewritten_between_blocks(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"abcdefgh")
    target.write_bytes(b"previous completed transcript")
    before = source.stat()
    read = os.read
    rewritten = False

    def read_then_rewrite(descriptor, size):
        nonlocal rewritten
        block = read(descriptor, size)
        if block and not rewritten:
            rewritten = True
            source.write_bytes(b"12345678")
            os.utime(
                source, ns=(before.st_atime_ns, before.st_mtime_ns - 1_000_000_000)
            )
        return block

    monkeypatch.setattr(safe_io, "COPY_BUFFER_BYTES", 4)
    monkeypatch.setattr(os, "read", read_then_rewrite)
    with pytest.raises(OSError, match="changed during read"):
        safe_io.copy_file_atomic(source, target)
    assert rewritten
    assert target.read_bytes() == b"previous completed transcript"
    assert not list(tmp_path.glob(".output-*"))


@pytest.mark.parametrize("use_budget", [False, True])
def test_copy_stops_after_first_byte_beyond_admitted_size(
    tmp_path, monkeypatch, use_budget
):
    source, target = tmp_path / "source", tmp_path / "target"
    original = b"abcdefghij"
    source.write_bytes(original)
    target.write_bytes(b"previous")
    budget = safe_io.TranscriptWorkBudget() if use_budget else None
    read, write = os.read, os.write
    reads, writes = [], []

    def read_then_grow(descriptor, size):
        block = read(descriptor, size)
        reads.append(len(block))
        if len(reads) == 1:
            with source.open("ab") as stream:
                stream.write(b"x" * 100)
        return block

    def record_write(descriptor, data):
        writes.extend(data)
        return write(descriptor, data)

    monkeypatch.setattr(safe_io, "COPY_BUFFER_BYTES", 4)
    monkeypatch.setattr(os, "read", read_then_grow)
    monkeypatch.setattr(os, "write", record_write)
    with pytest.raises(OSError, match="changed during read"):
        safe_io.copy_file_atomic(source, target, budget=budget)

    assert reads == [4, 4, 3]
    assert bytes(writes) == original[:8]
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".output-*"))
