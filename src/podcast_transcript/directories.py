"""Durable output directory creation."""

import logging
import os
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger(__name__)


def sync_directory(path: Path) -> None:
    """Persist directory entries and warn if closing the synced descriptor fails."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise
    else:
        try:
            os.close(descriptor)
        except OSError as exc:
            with suppress(Exception):
                logger.warning(
                    "Could not close the synced directory descriptor for %s: %s",
                    path,
                    exc,
                )


def private_mkdir(path: Path) -> None:
    """Sync the requested directory entry and create any missing ancestors."""
    parent = path.parent
    if parent == path and path.is_dir():
        return
    # The first existing ancestor is provisioned by the caller. Always
    # sync the requested entry, even when a prior mkdir made it visible.
    if parent != path and not parent.is_dir():
        private_mkdir(parent)
    created = False
    if not path.is_dir():
        try:
            path.mkdir(mode=0o700)
            created = True
        except FileExistsError:
            if not path.is_dir():
                raise
    try:
        sync_directory(parent)
    except OSError as exc:
        if created:
            # Remove only our own empty directory. A retry syncs a retained entry.
            with suppress(OSError):
                path.rmdir()
        raise OSError(
            f"Durability is uncertain for output directory {path} "
            f"after directory sync failed for {parent}."
        ) from exc
