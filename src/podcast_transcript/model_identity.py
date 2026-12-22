"""Fingerprint a local model file or directory for the transcript cache."""

import hashlib
import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

MODEL_MAX_BYTES = 64 * 1024**3
MODEL_HASH_TIMEOUT_SECONDS = 3600.0
MODEL_MAX_ENTRIES = 100_000
MODEL_DIRECTORY_DESCRIPTORS_SUPPORTED = (
    hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.scandir in os.supports_fd
)


class ModelBudget:
    """One budget for enumeration and all reads in a model identity pass."""

    def __init__(self):
        self.remaining = MODEL_MAX_BYTES
        self.deadline = monotonic() + MODEL_HASH_TIMEOUT_SECONDS
        self.entries = 0

    def check(self):
        if monotonic() >= self.deadline:
            raise RuntimeError("Local model exceeded model hashing elapsed budget.")

    def admit_entry(self):
        self.check()
        self.entries += 1
        if self.entries > MODEL_MAX_ENTRIES:
            raise RuntimeError("Local model exceeded directory entry budget.")

    def admit_bytes(self, size: int):
        if size > self.remaining:
            raise RuntimeError("Local model exceeded 64 GiB model byte budget.")


def local_model_identity(path: Path) -> str | None:
    """Hash local model bytes, including relative filenames for directory models."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None  # MLX also accepts non-local model identifiers.
    if stat.S_ISREG(info.st_mode):
        return _hash_model_file(path, ModelBudget())
    if stat.S_ISDIR(info.st_mode):
        try:
            return _directory_model_identity(path, info)
        except OSError:
            raise RuntimeError(
                "Local model directory changed or could not be admitted."
            ) from None
    raise RuntimeError(
        "Local model must be a regular file or directory without symlinks."
    )


def _hash_model_file(
    path: Path, budget: ModelBudget, *, dir_fd: int | None = None
) -> str:
    """Hash one model file through the descriptor that admitted it."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, dir_fd=dir_fd)
    except OSError:
        raise RuntimeError("Local model artifact could not be admitted.") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("Local model must be a regular file.")
        budget.admit_bytes(info.st_size)
        digest = hashlib.sha256()
        while True:
            budget.check()
            block = os.read(descriptor, min(1024 * 1024, budget.remaining + 1))
            budget.check()
            if not block:
                return digest.hexdigest()
            budget.admit_bytes(len(block))
            budget.remaining -= len(block)
            digest.update(block)
    finally:
        os.close(descriptor)


def _directory_generation(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _model_directory_at(
    root: int,
    parts: tuple[str, ...],
    admitted: dict[tuple[str, ...], os.stat_result],
    budget: ModelBudget,
):
    """Reopen components from the pinned root, keeping only two traversal descriptors live."""
    descriptor = os.dup(root)
    try:
        for depth in range(len(parts) + 1):
            budget.check()
            if depth:
                child = os.open(
                    parts[depth - 1],
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=descriptor,
                )
                os.close(descriptor)
                descriptor = child
            if _directory_generation(os.fstat(descriptor)) != _directory_generation(
                admitted[parts[:depth]]
            ):
                raise RuntimeError("Local model directory changed during hashing.")
        yield descriptor
        budget.check()
        if _directory_generation(os.fstat(descriptor)) != _directory_generation(
            admitted[parts]
        ):
            raise RuntimeError("Local model directory changed during hashing.")
    finally:
        os.close(descriptor)


def _directory_model_identity(path: Path, info: os.stat_result) -> str:
    if not MODEL_DIRECTORY_DESCRIPTORS_SUPPORTED:
        raise RuntimeError(
            "Local model directory requires no-follow directory descriptor support."
        )
    budget = ModelBudget()
    root = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        admitted: dict[tuple[str, ...], os.stat_result] = {(): info}
        artifacts = []
        pending: list[tuple[str, ...]] = [()]
        while pending:
            parts = pending.pop()
            with _model_directory_at(root, parts, admitted, budget) as directory:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        budget.admit_entry()
                        child_parts = (*parts, entry.name)
                        child_info = os.stat(
                            entry.name, dir_fd=directory, follow_symlinks=False
                        )
                        if stat.S_ISDIR(child_info.st_mode):
                            admitted[child_parts] = child_info
                            pending.append(child_parts)
                        elif stat.S_ISREG(child_info.st_mode):
                            artifacts.append(child_parts)
                        else:
                            raise RuntimeError(
                                "Local model directory must contain only regular files and directories without symlinks."
                            )
        # Sorting stays compatible and is bounded by the shared entry budget.
        files = []
        for parts in sorted(artifacts):
            with _model_directory_at(root, parts[:-1], admitted, budget) as directory:
                digest = _hash_model_file(Path(parts[-1]), budget, dir_fd=directory)
                files.append(("/".join(parts), digest))
        # Reopen every admitted component before accepting any cache identity.
        for parts in admitted:
            with _model_directory_at(root, parts, admitted, budget):
                pass
        if _directory_generation(path.lstat()) != _directory_generation(info):
            raise RuntimeError("Local model directory changed during hashing.")
        budget.check()
        identity = hashlib.sha256(json.dumps(files).encode()).hexdigest()
        budget.check()
        return identity
    finally:
        os.close(root)
