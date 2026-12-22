"""
Helpers that make pipeline steps fail closed.

These helpers stage files in a private directory beside the final output and
rename them into place after writing succeeds. They report directory sync
failures after rename separately from failures before publication. Failed
subprocesses raise exceptions that carry the tool's stderr.
"""

import math
import errno
import hashlib
import logging
import select
import os
import signal
import stat
import subprocess
import sys
import tempfile

from collections import deque
from collections.abc import Callable, Iterator, Generator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from time import monotonic
from typing import TypeVar

from .directories import private_mkdir, sync_directory as sync_directory
from .input_admission import file_generation
from .input_admission import read_regular_bounded as read_regular_bounded

logger = logging.getLogger(__name__)

STDERR_TAIL_LINES = 20
STDERR_TAIL_CHARS = 2000


def _warn_cleanup_failure(message: str) -> None:
    """Keep a failing log handler from masking the active error."""
    with suppress(Exception):
        logger.warning(message)


class PublicationUncertainError(OSError):
    """The replacement became visible, and the destination directory sync failed."""

    def __init__(self, target: Path, directory: Path) -> None:
        self.target = target
        self.directory = directory
        super().__init__(
            f"Output was published at {target}. "
            f"Durability is uncertain after directory sync failed for {directory}."
        )


class RetirementUncertainError(OSError):
    """The file was unlinked, and its parent directory sync failed."""

    def __init__(self, target: Path, *, already_absent: bool = False) -> None:
        self.target = target
        self.directory = target.parent
        self.already_absent = already_absent
        state = (
            "File was already absent at" if already_absent else "File was retired at"
        )
        super().__init__(
            f"{state} {target}. "
            f"Durability is uncertain after directory sync failed for {self.directory}."
        )


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """
    Yield a temporary path to write to and move it to ``path`` on success.

    The destination directory entry is synced before staging. Errors before rename
    leave ``path`` untouched. A missing temporary file
    raises ``RuntimeError``. A destination directory sync failure after rename
    raises ``PublicationUncertainError`` with the new output already visible at
    ``path``. A failure syncing the retired staging name is logged separately.
    """
    private_mkdir(path.parent)
    # Tools may create their output with ambient permissions. A private staging
    # directory protects those bytes before publication, even in a shared parent.
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    with tempfile.TemporaryDirectory(prefix=".output-", dir=path.parent) as directory:
        # The directory supplies uniqueness. A single-byte stem keeps the
        # media suffix for tools like ffmpeg without lengthening the filename.
        tmp_path = Path(directory) / f"_{path.suffix}"
        yield tmp_path
        if not tmp_path.exists() and not tmp_path.is_symlink():
            raise RuntimeError(f"Expected output was not created: {path}")
        if not tmp_path.is_symlink():
            tmp_path.chmod(mode)
        durable_replace(tmp_path, path)


def _sync_regular_descriptor(
    descriptor: int, *, expected_generation: tuple[int, ...] | None = None
) -> None:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError("Publication requires a regular file or symlink.")
    if expected_generation is not None and file_generation(info) != expected_generation:
        raise RuntimeError("Staged output changed before publication.")
    os.fsync(descriptor)


def sync_file(path: Path) -> None:
    """Sync an admitted regular artifact before its completion is recorded."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        _sync_regular_descriptor(descriptor)
    finally:
        os.close(descriptor)


def _replace_staged(source: Path, target: Path, generation: tuple[int, ...]) -> None:
    try:
        current = source.lstat()
    except FileNotFoundError:
        raise RuntimeError("Staged output changed before publication.") from None
    if file_generation(current) != generation:
        raise RuntimeError("Staged output changed before publication.")
    os.replace(source, target)


def durable_replace(source: Path, target: Path) -> None:
    """Persist data before its name; symlinks publish only a directory entry.

    A symlink's target must already be durable. Never open a staged symlink:
    short-audio links are relative to their final parent, not the staging one.

    Raise ``PublicationUncertainError`` if the destination directory sync fails
    after rename. Once it succeeds, report a separate source directory sync
    failure as a cleanup warning.
    """
    staged = source.lstat()
    generation = file_generation(staged)
    if stat.S_ISLNK(staged.st_mode):
        _replace_staged(source, target, generation)
    else:
        flags = (
            os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        descriptor = os.open(source, flags)
        try:
            _sync_regular_descriptor(descriptor, expected_generation=generation)
            if os.name != "nt":
                _replace_staged(source, target, generation)
        except BaseException:
            with suppress(OSError):
                os.close(descriptor)
            raise
        if os.name == "nt":
            # Windows CRT descriptors prevent renaming the open file.
            os.close(descriptor)
            _replace_staged(source, target, generation)
        else:
            # Closing the read-only pin cannot undo the publication.
            try:
                os.close(descriptor)
            except OSError:
                _warn_cleanup_failure(
                    "Could not close the staged publication descriptor."
                )
    try:
        sync_directory(target.parent)
    except OSError as exc:
        raise PublicationUncertainError(target, target.parent) from exc
    if source.parent != target.parent:
        try:
            sync_directory(source.parent)
        except OSError:
            _warn_cleanup_failure(
                f"Output is durable at {target}. Retirement of staged file {source} "
                f"is uncertain after directory sync failed for {source.parent}."
            )


def durable_unlink(path: Path) -> None:
    """Retire a completion marker before changing the data it describes."""
    try:
        path.unlink()
    except FileNotFoundError:
        # A previous attempt may have unlinked the marker without syncing it.
        if path.parent.exists():
            try:
                sync_directory(path.parent)
            except OSError as exc:
                raise RetirementUncertainError(path, already_absent=True) from exc
    else:
        try:
            sync_directory(path.parent)
        except OSError as exc:
            raise RetirementUncertainError(path) from exc


LOCAL_TRANSCRIPT_MAX_BYTES = 64 * 1024 * 1024


@contextmanager
def _output_descriptor(path: Path) -> Iterator[int]:
    """Own a staged output descriptor until writing and cleanup finish."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        yield descriptor
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            _warn_cleanup_failure(
                "Could not close the staged transcript output descriptor."
            )
        raise
    else:
        os.close(descriptor)


_OutputData = TypeVar("_OutputData", str, bytes)


def write_complete(write: Callable[[_OutputData], int], data: _OutputData) -> None:
    """Refuse a staged write that did not accept all characters or bytes."""
    if write(data) != len(data):
        raise OSError("Incomplete output write.")


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that a crash never leaves a partial file."""
    with atomic_output(path) as tmp_path, _output_descriptor(tmp_path) as descriptor:
        with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as file:
            write_complete(file.write, text)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` exactly to ``path`` so that a crash never leaves a partial file."""
    with atomic_output(path) as tmp_path, _output_descriptor(tmp_path) as descriptor:
        with os.fdopen(descriptor, "wb", closefd=False) as file:
            write_complete(file.write, data)


COPY_BUFFER_BYTES = 1024 * 1024


TRANSCRIPT_WORK_MAX_ENTRIES = 100_000
TRANSCRIPT_WORK_MAX_BYTES = 64 * 1024**3
TRANSCRIPT_WORK_TIMEOUT_SECONDS = 3600.0


class TranscriptWorkBudgetError(RuntimeError):
    """The transcript inventory could not be processed within its work limits."""


class TranscriptWorkBudget:
    """Aggregate enumeration, hash and copy work for one promotion/restore pass."""

    def __init__(self):
        self.remaining = TRANSCRIPT_WORK_MAX_BYTES
        self.entries = 0
        self.deadline = monotonic() + TRANSCRIPT_WORK_TIMEOUT_SECONDS

    def check(self) -> None:
        if monotonic() >= self.deadline:
            raise TranscriptWorkBudgetError(
                "Transcript work exceeded elapsed limit; split the episode."
            )

    def admit_entry(self) -> None:
        self.check()
        self.entries += 1
        if self.entries > TRANSCRIPT_WORK_MAX_ENTRIES:
            raise TranscriptWorkBudgetError(
                "Transcript work exceeded directory entry limit; narrow the inventory."
            )

    def charge(self, size: int) -> None:
        self.check()
        self.remaining -= size
        if self.remaining < 0:
            raise TranscriptWorkBudgetError(
                "Transcript work exceeded byte limit; split the episode."
            )


def regular_file_blocks(
    path: Path,
    *,
    budget: TranscriptWorkBudget | None = None,
    expected_generation: tuple[int, ...] | None = None,
) -> Generator[bytes, None, None]:
    """Read bounded blocks from a stable regular file of the expected generation."""
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise OSError("Transcript copy requires a regular file.")
        if (
            expected_generation is not None
            and file_generation(before) != expected_generation
        ):
            raise OSError("Transcript source changed before read.")
        consumed = 0
        while True:
            size = min(COPY_BUFFER_BYTES, before.st_size - consumed + 1)
            if budget is not None:
                budget.check()
                size = min(size, budget.remaining + 1)
            block = os.read(descriptor, size)
            if budget is not None:
                budget.charge(len(block))
            if not block:
                break
            consumed += len(block)
            if consumed > before.st_size:
                raise OSError("Transcript source changed during read.")
            yield block
        if (
            file_generation(before) != file_generation(os.fstat(descriptor))
            or consumed != before.st_size
        ):
            raise OSError("Transcript source changed during read.")
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            _warn_cleanup_failure("Could not close the transcript input descriptor.")
        raise
    else:
        os.close(descriptor)


def regular_file_digest(
    path: Path, *, budget: TranscriptWorkBudget | None = None
) -> str:
    """SHA-256 of a stable regular file, read within a transcript work budget."""
    digest = hashlib.sha256()
    for block in regular_file_blocks(path, budget=budget or TranscriptWorkBudget()):
        digest.update(block)
    return digest.hexdigest()


def copy_file_atomic(
    source: Path,
    target: Path,
    *,
    budget: TranscriptWorkBudget | None = None,
    expected_generation: tuple[int, ...] | None = None,
) -> None:
    """Copy exact bytes with bounded memory into the owned durable writer."""
    with atomic_output(target) as temporary:
        with _output_descriptor(temporary) as descriptor:
            with closing(
                regular_file_blocks(
                    source, budget=budget, expected_generation=expected_generation
                )
            ) as blocks:
                for block in blocks:
                    remaining = memoryview(block)
                    while remaining:
                        if budget is not None:
                            budget.check()
                        written = os.write(descriptor, remaining)
                        if budget is not None:
                            budget.check()
                        if written <= 0:
                            raise OSError("Transcript copy made no write progress.")
                        remaining = remaining[written:]
        if budget is not None:
            budget.check()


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


def run_checked(
    cmd: list[str],
    *,
    description: str,
    timeout: float | None = None,
    output_limit: tuple[Path, int] | None = None,
) -> None:
    """Run an owned process group with a finite budget and bounded diagnostics."""
    if timeout is None:
        from .config import settings

        timeout = settings.media_timeout_seconds
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Command timeout must be positive finite seconds")

    capture_checked(
        cmd,
        description=description,
        timeout=timeout,
        stdout_limit=None,
        stderr_limit=STDERR_TAIL_CHARS,
        stderr_tail=True,
        output_limit=output_limit,
    )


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
    import threading
    import time

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Command timeout must be positive finite seconds")
    if stdout_limit is not None and (
        type(stdout_limit) is not int or stdout_limit <= 0
    ):
        raise ValueError("Command stdout limit must be positive integer bytes")
    if type(stderr_limit) is not int or stderr_limit <= 0:
        raise ValueError("Command stderr limit must be positive integer bytes")
    if output_limit is not None and (
        type(output_limit[1]) is not int or output_limit[1] <= 0
    ):
        raise ValueError("Command output limit must be positive integer bytes")

    def check_output_limit():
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

    buffers = [bytearray(), bytearray()]
    tail_blocks: deque[bytes | memoryview] = deque()
    tail_lock = threading.Lock()
    overflow = threading.Event()
    stop = threading.Event()
    truncated = threading.Event()
    failures: list[str] = []

    def diagnostic_tail():
        if stderr_tail:
            # Timeout can read diagnostics while the drain thread is still active.
            with tail_lock:
                remaining = STDERR_TAIL_CHARS
                parts = []
                for block in reversed(tail_blocks):
                    parts.append(memoryview(block)[-remaining:])
                    remaining -= len(parts[-1])
                    if remaining == 0:
                        break
                raw = b"".join(reversed(parts))
        else:
            raw = bytes(buffers[1][-STDERR_TAIL_CHARS:])
        text = raw.decode("utf-8", errors="replace")
        lines = text.strip().splitlines()
        dropped = truncated.is_set() or len(lines) > STDERR_TAIL_LINES
        text = "\n".join(lines[-STDERR_TAIL_LINES:])
        return ("[stderr truncated]\n" if dropped else "") + text

    def drain(stream, buffer, limit, keep_tail):
        retained = 0
        try:
            while not stop.is_set():
                block = stream.read(8192)
                if not block:
                    break
                if keep_tail:
                    with tail_lock:
                        tail_blocks.append(block)
                        retained += len(block)
                        if retained > limit:
                            truncated.set()
                        while retained > limit:
                            oldest = tail_blocks[0]
                            excess = retained - limit
                            if len(oldest) <= excess:
                                tail_blocks.popleft()
                                retained -= len(oldest)
                            else:
                                tail_blocks[0] = memoryview(oldest)[excess:]
                                retained = limit
                else:
                    remaining = limit - len(buffer)
                    buffer.extend(block[:remaining])
                    if len(block) > remaining:
                        overflow.set()
        except OSError:
            if not stop.is_set():
                failures.append("output could not be read")
        finally:
            try:
                stream.close()
            except OSError:
                if not stop.is_set():
                    failures.append("output could not be read (pipe close failed)")

    threads: list[threading.Thread] = []
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if stdout_limit is not None else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        bufsize=0,
        start_new_session=os.name == "posix",
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    ) as process:
        try:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd, timeout)
            for stream, buffer, limit, keep_tail in zip(
                (process.stdout, process.stderr),
                buffers,
                (stdout_limit, stderr_limit),
                (False, stderr_tail),
            ):
                if stream is None:
                    continue
                thread = threading.Thread(
                    target=drain, args=(stream, buffer, limit, keep_tail), daemon=True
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
                if overflow.is_set():
                    raise RuntimeError(f"{description} output exceeded byte limit")
                active = [thread for thread in threads if thread.is_alive()]
                if not active:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                active[0].join(timeout=min(0.05, remaining))
            if overflow.is_set():
                raise RuntimeError(f"{description} output exceeded byte limit")
            if failures:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                raise RuntimeError(f"{description} {failures[0]}")
            if os.name == "posix":
                # Observe exit without consuming the leader's identity. Even a
                # successful leader can leave pipe-detached children in its group.
                if hasattr(os, "waitid"):
                    while (
                        os.waitid(
                            os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG
                        )
                        is None
                    ):
                        check_output_limit()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd, timeout)
                        time.sleep(min(0.01, remaining))
                elif sys.platform != "linux":
                    # When waitid is unavailable, kqueue observes exit
                    # without waitpid; ESRCH at registration means the owned,
                    # still-unreaped child already exited before registration.
                    with closing(select.kqueue()) as queue:
                        event = select.kevent(
                            process.pid,
                            filter=select.KQ_FILTER_PROC,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                            fflags=select.KQ_NOTE_EXIT,
                        )
                        changes = [event]
                        while True:
                            check_output_limit()
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise subprocess.TimeoutExpired(cmd, timeout)
                            registering = bool(changes)
                            try:
                                events = queue.control(changes, 1, min(0.05, remaining))
                            except OSError as exc:
                                if registering and exc.errno == errno.ESRCH:
                                    break
                                raise
                            changes = []
                            if not events:
                                continue
                            observed = events[0]
                            if (
                                observed.ident != process.pid
                                or observed.filter != select.KQ_FILTER_PROC
                            ):
                                continue
                            if observed.flags & select.KQ_EV_ERROR:
                                if registering and observed.data == errno.ESRCH:
                                    break
                                raise RuntimeError(
                                    "Could not observe owned command exit."
                                )
                            if observed.fflags & select.KQ_NOTE_EXIT:
                                break
                else:
                    raise RuntimeError(
                        "Could not observe owned command exit without waitid."
                    )
                _kill_owned_tree(process)
            else:
                while True:
                    check_output_limit()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    try:
                        process.wait(timeout=min(0.05, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
            check_output_limit()
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd, timeout)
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
                tail = diagnostic_tail()
                raise RuntimeError(
                    f"{description} timed out after {timeout:g} seconds: {tail}"
                ) from None
            raise
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=0.2)

    if process.returncode:
        tail = diagnostic_tail()
        raise RuntimeError(
            f"{description} failed with exit code {process.returncode}: {tail}"
        )
    return bytes(buffers[0])
