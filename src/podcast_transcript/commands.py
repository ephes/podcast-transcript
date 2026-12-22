"""Run ffmpeg, ffprobe and local transcription tools as owned process groups.

Every command has a finite time budget and bounded diagnostics. It is stopped with
all its children when it fails, times out or the caller is interrupted. Failures
raise exceptions that carry the end of the tool's stderr.
"""

import errno
import math
import os
import select
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from .config import settings
from .safe_io import _warn_cleanup_failure

STDERR_TAIL_LINES = 20
STDERR_TAIL_CHARS = 2000


def _kill_owned_tree(process: subprocess.Popen) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Some sandboxes refuse signaling an already-exited leader. Reap
            # that child, but do not suppress a real failure to stop a live one.
            if process.poll() is None:
                raise
        process.wait()
    else:
        # Windows has no killpg; taskkill /T is its process-tree API.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


class _Head:
    """Keep a complete stream of at most ``limit`` bytes; more is an overflow."""

    def __init__(self, limit: int):
        self.limit = limit
        self.data = bytearray()
        self.overflow = threading.Event()
        self.truncated = threading.Event()  # Never set: an overflow is an error.

    def add(self, block: bytes) -> None:
        remaining = self.limit - len(self.data)
        self.data.extend(block[:remaining])
        if len(block) > remaining:
            self.overflow.set()

    def tail(self) -> bytes:
        return bytes(self.data[-STDERR_TAIL_CHARS:])


class _Tail:
    """Keep the last ``limit`` bytes of a stream in blocks, readable at any time."""

    def __init__(self, limit: int):
        self.limit = limit
        self.retained = 0
        self.blocks: deque[bytes | memoryview] = deque()
        self.lock = threading.Lock()
        self.overflow = threading.Event()  # Never set: older output is dropped.
        self.truncated = threading.Event()

    def add(self, block: bytes) -> None:
        with self.lock:
            self.blocks.append(block)
            self.retained += len(block)
            if self.retained > self.limit:
                self.truncated.set()
            while self.retained > self.limit:
                oldest = self.blocks[0]
                excess = self.retained - self.limit
                if len(oldest) <= excess:
                    self.blocks.popleft()
                    self.retained -= len(oldest)
                else:
                    self.blocks[0] = memoryview(oldest)[excess:]
                    self.retained = self.limit

    def tail(self) -> bytes:
        # A timeout reads diagnostics while the drain thread is still active.
        with self.lock:
            remaining = STDERR_TAIL_CHARS
            parts = []
            for block in reversed(self.blocks):
                parts.append(memoryview(block)[-remaining:])
                remaining -= len(parts[-1])
                if remaining == 0:
                    break
            return b"".join(reversed(parts))


def _drain(
    stream, output: _Head | _Tail, stop: threading.Event, failures: list[str]
) -> None:
    try:
        while not stop.is_set():
            block = stream.read(8192)
            if not block:
                break
            output.add(block)
    except OSError:
        if not stop.is_set():
            failures.append("output could not be read")
    finally:
        try:
            stream.close()
        except OSError:
            if not stop.is_set():
                failures.append("output could not be read (pipe close failed)")


def _diagnostic(stderr: _Head | _Tail) -> str:
    lines = stderr.tail().decode("utf-8", errors="replace").strip().splitlines()
    dropped = stderr.truncated.is_set() or len(lines) > STDERR_TAIL_LINES
    text = "\n".join(lines[-STDERR_TAIL_LINES:])
    return ("[stderr truncated]\n" if dropped else "") + text


def _observe_exit_with_kqueue(
    process: subprocess.Popen, check: Callable[[], float]
) -> None:
    """Observe an exit without waitpid where waitid is unavailable."""
    if sys.platform == "linux":
        raise RuntimeError("Could not observe owned command exit without waitid.")
    with closing(select.kqueue()) as queue:
        changes = [
            select.kevent(
                process.pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
        ]
        while True:
            remaining = check()
            # ESRCH at registration means the owned, still-unreaped child
            # already exited before registration.
            registering = bool(changes)
            try:
                events = queue.control(changes, 1, min(0.05, remaining))
            except OSError as exc:
                if registering and exc.errno == errno.ESRCH:
                    return
                raise
            changes = []
            if not events:
                continue
            [observed] = events
            if (
                observed.ident != process.pid
                or observed.filter != select.KQ_FILTER_PROC
            ):
                continue
            if observed.flags & select.KQ_EV_ERROR:
                if registering and observed.data == errno.ESRCH:
                    return
                raise RuntimeError("Could not observe owned command exit.")
            if observed.fflags & select.KQ_NOTE_EXIT:
                return


def _wait_and_retire(process: subprocess.Popen, check: Callable[[], float]) -> None:
    """Wait for the exit, then stop what is left of the process group and reap it.

    ``check`` raises when a limit is exceeded and returns the remaining seconds.
    """
    if os.name != "posix":
        while True:
            remaining = check()
            try:
                process.wait(timeout=min(0.05, remaining))
                return
            except subprocess.TimeoutExpired:
                pass
    # Observe exit without consuming the leader's identity. Even a
    # successful leader can leave pipe-detached children in its group.
    if hasattr(os, "waitid"):
        options = os.WEXITED | os.WNOWAIT | os.WNOHANG
        while os.waitid(os.P_PID, process.pid, options) is None:
            time.sleep(min(0.01, check()))
    else:
        _observe_exit_with_kqueue(process, check)
    _kill_owned_tree(process)


def run_checked(
    cmd: list[str],
    *,
    description: str,
    timeout: float | None = None,
    output_limit: tuple[Path, int] | None = None,
) -> None:
    """Run a command and discard its stdout. The default budget is the media timeout."""
    capture_checked(
        cmd,
        description=description,
        timeout=settings.media_timeout_seconds if timeout is None else timeout,
        stdout_limit=None,
        stderr_limit=STDERR_TAIL_CHARS,
        stderr_tail=True,
        output_limit=output_limit,
    )


def _check_limits(
    timeout: float,
    stdout_limit: int | None,
    stderr_limit: int,
    output_limit: tuple[Path, int] | None,
) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Command timeout must be positive finite seconds")
    limits = [("stderr", stderr_limit)]
    if stdout_limit is not None:
        limits.insert(0, ("stdout", stdout_limit))
    if output_limit is not None:
        limits.append(("output", output_limit[1]))
    for name, limit in limits:
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"Command {name} limit must be positive integer bytes")


def capture_checked(
    cmd: list[str],
    *,
    description: str,
    timeout: float,
    stdout_limit: int | None = 64 * 1024,
    stderr_limit: int = 64 * 1024,
    stderr_tail: bool = False,
    output_limit: tuple[Path, int] | None = None,
) -> bytes:
    """Capture tool results with positive byte caps, or discard stdout with None."""
    _check_limits(timeout, stdout_limit, stderr_limit, output_limit)
    stdout = None if stdout_limit is None else _Head(stdout_limit)
    stderr = _Tail(stderr_limit) if stderr_tail else _Head(stderr_limit)
    stop = threading.Event()
    failures: list[str] = []

    def check_output_limit() -> None:
        if output_limit is None:
            return
        path, maximum = output_limit
        try:
            info = path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"{description} output must be a regular file")
        if info.st_size >= maximum:
            raise RuntimeError(f"{description} reached output byte limit")

    def check_overflow() -> None:
        if stderr.overflow.is_set() or (stdout and stdout.overflow.is_set()):
            raise RuntimeError(f"{description} output exceeded byte limit")

    def remaining_seconds() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return remaining

    def check_limits() -> float:
        check_output_limit()
        return remaining_seconds()

    threads: list[threading.Thread] = []
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if stdout is None else subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        start_new_session=os.name == "posix",
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    ) as process:
        try:
            remaining_seconds()
            for stream, output in ((process.stdout, stdout), (process.stderr, stderr)):
                if stream is None or output is None:
                    continue
                thread = threading.Thread(
                    target=_drain, args=(stream, output, stop, failures), daemon=True
                )
                try:
                    thread.start()
                finally:
                    if thread.ident is not None:
                        threads.append(thread)
            # Keep the leader unreaped until pipe EOF. Its PID cannot be reused
            # while cleanup may still need to signal descendants holding a pipe.
            while True:
                check_output_limit()
                check_overflow()
                active = [thread for thread in threads if thread.is_alive()]
                if not active:
                    break
                active[0].join(timeout=min(0.05, remaining_seconds()))
            check_overflow()
            if failures:
                remaining_seconds()
                raise RuntimeError(f"{description} {failures[0]}")
            _wait_and_retire(process, check_limits)
            check_limits()
        except BaseException as exc:
            stop.set()
            if process.returncode is None:
                try:
                    _kill_owned_tree(process)
                except Exception:
                    _warn_cleanup_failure(
                        "Could not complete owned command tree cleanup."
                    )
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError(
                    f"{description} timed out after {timeout:g} seconds: "
                    f"{_diagnostic(stderr)}"
                ) from None
            raise
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=0.2)

    if process.returncode:
        raise RuntimeError(
            f"{description} failed with exit code {process.returncode}: "
            f"{_diagnostic(stderr)}"
        )
    return b"" if stdout is None else bytes(stdout.data)
