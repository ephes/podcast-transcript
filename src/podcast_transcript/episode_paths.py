"""Episode cache names shared by publication and read-only inspection."""

import hashlib
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

CACHE_KEY_HASH_LENGTH = 12
TRANSCRIPT_OUTPUT_LABELS = {
    ".dote.json": "DOTe",
    ".podlove.json": "podlove",
    ".webvtt": "WebVTT",
    ".srt": "SRT",
    ".txt": "plain text",
}
TRANSCRIPT_OUTPUT_SUFFIXES = tuple(TRANSCRIPT_OUTPUT_LABELS)
# Exports added after transcript generations were first cached and backed up.
# Older generations lack them; they stay admitted and get them derived from DOTe.
LATER_TRANSCRIPT_OUTPUT_SUFFIXES = (".srt",)
# The previous complete generation, kept for ``--restore-last-success``.
RECOVERY_DIRECTORY = ".previous-transcripts"
# Preserve cache paths generated under the original 213-byte filename limit.
CACHE_FILENAME_MAX_BYTES = 213
READABLE_PREFIX_MAX_BYTES = CACHE_FILENAME_MAX_BYTES - max(
    len(suffix) for suffix in (*TRANSCRIPT_OUTPUT_SUFFIXES, "_16khz.mp3")
)


def _byte_prefix(value: str, maximum: int) -> str:
    """Shorten at a UTF-8 boundary, retaining short existing cache names."""
    return value.encode("utf-8")[:maximum].decode("utf-8", errors="ignore")


def is_url(url: str) -> bool:
    return urlparse(url).scheme.lower() in {"http", "https"}


def get_url_filename(url: str) -> str:
    """A single safe filename from the URL path, excluding query and fragment."""
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip(".")
    return name or "episode.mp3"


def get_title_from_string(url: str) -> str:
    if is_url(url):
        return get_url_filename(url).split(".")[0]
    else:
        return Path(url).stem


def get_cache_source(url: str) -> str:
    """
    Return the string that identifies an episode's source for caching: the
    full URL (including query string) for URLs, the absolute path for files.
    """
    if is_url(url):
        return url
    return str(Path(url).expanduser().resolve())


def get_cache_key(url: str) -> str:
    """
    Return the cache directory name for an episode: a readable stem plus a
    short hash of the full URL or absolute path. Two episodes that share a
    file name (``.../123/audio.mp3`` and ``.../124/audio.mp3``) or the part
    before the first dot (``ep1.final.mp3`` and ``ep1.draft.mp3``) get
    different directories.
    """
    stem = _byte_prefix(
        get_title_from_string(url) or "episode", READABLE_PREFIX_MAX_BYTES
    )
    digest = hashlib.sha256(get_cache_source(url).encode("utf-8")).hexdigest()
    return f"{stem}-{digest[:CACHE_KEY_HASH_LENGTH]}"


def is_missing(path: Path) -> bool:
    """Whether ``path`` is known to be absent; a failing check does not say so."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


class EpisodePaths:
    def __init__(self, *, base_dir: Path, url: str, title: str | None = None):
        self.base_dir = base_dir
        self.url = url
        self._is_http_url = is_url(url)
        source_title = get_title_from_string(url) or "episode"
        self.prefix = _byte_prefix(source_title, READABLE_PREFIX_MAX_BYTES)
        if title is not None:
            self.title = title
        else:
            self.title = source_title
        self.cache_key = get_cache_key(url)
        self.podcast_dir = base_dir / self.cache_key
        self.episode_chunks_dir = self.podcast_dir / "chunks"

    def output_path(self, suffix: str) -> Path:
        """Path of a combined transcript output, e.g. ``output_path(".txt")``."""
        return self.podcast_dir / f"{self.prefix}{suffix}"

    @property
    def cache_metadata_path(self) -> Path:
        return self.podcast_dir / "cache.json"
