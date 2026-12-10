"""Literal stdout progress for CLI and library transcription."""

from contextvars import ContextVar

from rich import get_console
from rich.text import Text

from . import display_path

quiet_progress = ContextVar("quiet_progress", default=False)


def print_progress(message: str, *, style: str = "") -> None:
    if not quiet_progress.get():
        get_console().print(Text(display_path(message), style=style), soft_wrap=True)
