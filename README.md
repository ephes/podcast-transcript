# Podcast Transcript

A simple command-line tool to generate transcripts for podcast episodes or other audio files containing speech.

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Output Formats](#output-formats)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
  - [Running Tests](#running-tests)
  - [Code Style and Linting](#code-style-and-linting)
- [License](#license)
- [Author](#author)

## Features

- Download and process podcast episodes or other audio content from a given URL or file path.
- Automatically resamples audio to 16kHz mono because Groq will do this anyway.
- Splits large audio files into manageable chunks.
- Transcribes audio locally using [whisper-cpp](https://github.com/ggerganov/whisper.cpp)
- Optionally transcribes audio locally using [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper).
- Optionally transcribes audio using the Groq API.
- Optionally transcribes audio through a remote Voxhelm service.
- Outputs transcripts in multiple formats:
  - DOTe JSON
  - Podlove JSON
  - WebVTT (subtitle format)
  - SRT (SubRip subtitle format)
  - Plaintext

## Prerequisites

- Python >=3.11
  - MLX backend (via `mlx-whisper`) requires macOS on Apple Silicon and a Python version supported by the `mlx-whisper` / `torch` wheels.
- [ffmpeg](https://ffmpeg.org/) installed and available in your system’s PATH for transcription.
  `--help`, `--version` and `--restore-last-success` work without it.
- For the default `whisper-cpp` backend: `whisper-cli` on PATH and a model file, by name in
  `TRANSCRIPT_HOME/whisper-cpp-models` or as an absolute path. See
  [Download a Whisper Model](#download-a-whisper-model).
- Local `whisper-cpp` and MLX backends need no API credentials. Only `--backend groq` requires
  a [Groq API key](https://groq.com/); `--backend voxhelm` requires a Voxhelm API base and key.

## Installation

1. **Install the package**:

```shell
pip install podcast-transcript
# or install an isolated command-line tool:
pipx install podcast-transcript
# or:
uv tool install podcast-transcript
```

2. **(Optional) Install MLX backend dependencies** (macOS on Apple Silicon only):

```shell
pip install "podcast-transcript[mlx]"
# or as an isolated command-line tool:
pipx install --force "podcast-transcript[mlx]"
# or:
uv tool install "podcast-transcript[mlx]"
```

For a one-shot run without a persistent tool installation:

```shell
uvx --from podcast-transcript transcribe <audio_source>
# or with the optional MLX backend:
uvx --from "podcast-transcript[mlx]" transcribe --backend mlx <audio_source>
```

Example (pin the Python version):

```shell
time TRANSCRIPT_LANGUAGE=de uvx --python 3.14 --from "podcast-transcript[mlx]" transcribe --backend mlx https://d2mmy4gxasde9x.cloudfront.net/cast_audio/pp_67.mp3
```

### Download a Whisper Model

The default `whisper-cpp` backend needs a model file from
[ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) in the transcript home
directory. The default model has about 3 GB:

```shell
mkdir -p ~/.podcast-transcripts/whisper-cpp-models
curl -fL -o ~/.podcast-transcripts/whisper-cpp-models/ggml-large-v3.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
```

Smaller models such as `ggml-base.bin` (about 150 MB) are faster but make more mistakes. Select one with
`--model ggml-base.bin`. The model must be a file, not a symlink.

`transcribe --show-config` then reports `Tool preflight: OK`. The MLX backend downloads its model
on the first run.

## Configuration

### Setting the Groq API Key

Using the Groq backend requires a Groq API key to function. Other backends and `--help` never ask
for it. If `--backend groq` is selected and `GROQ_API_KEY` is unset or empty, `transcribe` stops
with `GROQ_API_KEY is not set.` and exit status 1 before downloading audio or sending any request.
An environment variable takes precedence over the `.env` file. You can set the API key in one of the following ways:

- **Environment Variable**:

Set the GROQ_API_KEY environment variable in your shell:
```shell
export GROQ_API_KEY=your_api_key_here
# or
GROQ_API_KEY=your_api_key_here transcribe --backend groq <audio_source>
```

- **.env File**:

Create a .env file in the transcript directory (default is ~/.podcast-transcripts/) and add the following line:
```shell
GROQ_API_KEY=your_api_key_here
```

The .env file has one `KEY=value` per line. Only the first `=` separates key and value, so values may
contain `=`. Blank lines and lines starting with `#` are ignored, an optional `export ` prefix is
allowed, and one pair of surrounding quotes is removed from the value. Comments after a value are not
supported; a `#` there is part of the value. Lines end with LF or CRLF. A bare CR or
Unicode line separator within a value is preserved, subject to the usual trimming of
unquoted edge whitespace.

Only `GROQ_API_KEY`, `VOXHELM_API_BASE`, `VOXHELM_API_KEY` and the options listed under
Other Configuration Options, Source admission and Local commands are admitted (uppercase names).
Unknown names are ignored. Repeating a supported key in one `.env` file, including with an
`export` prefix or extra whitespace, rejects the entire file with an error that names the key.
`TRANSCRIPT_HOME` and `TRANSCRIPT_DIR` are environment-only so they select the configuration
location before loading it. Environment values override `.env`, including API keys. The dotenv
file must be a regular UTF-8 file with an optional leading BOM, without symlinks, and at most
64 KiB total, counted during reads even if it grows. FIFO/device/directory, oversized and invalid
UTF-8 inputs stop startup with a value-free error; no partial settings from that file are applied.
Control and dotenv reads also verify size, nanosecond modification/change times, consumed
length and the named file identity after reading. Concurrent rewrites, truncations or
replacements are refused; rerun with stable files. Prior transcripts and recovery metadata
are preserved when control admission fails.

### Configuring the Voxhelm Backend

Set these variables when using `--backend voxhelm`:

```shell
export VOXHELM_API_BASE=https://voxhelm.example.org
export VOXHELM_API_KEY=your_voxhelm_token_here
```

`VOXHELM_API_BASE` can point at either the service root or the `/v1` API prefix. The backend uses
`gpt-4o-mini-transcribe` by default, or `TRANSCRIPT_MODEL_NAME` if you override it.

Voxhelm transcript caches include the service's normalized API prefix. Switching services
retranscribes; root and `/v1` aliases share a cache, as do default ports and host casing.
API bases require HTTP(S) and a host; credentials, queries and fragments are rejected before
uploads. Custom path prefixes are supported (for example `/proxy/v1`); a prefix without `/v1`
has `/v1` appended. The validated prefix is shared by requests and cache identity. API keys are excluded from this identity;
key rotation alone does not invalidate transcripts. Existing Voxhelm caches without a service
identity are transcribed again once. Audio caches are retained.

### Transcript Home

By default, the transcripts home directory is ~/.podcast-transcripts/. You can change this by setting
the TRANSCRIPT_HOME environment variable:

```shell
export TRANSCRIPT_HOME=/path/to/your/transcripts_home
```

The transcript home directory is the place where you could store your .env file. The model files
for the whisper-cpp backend are also stored in the transcript home directory in a directory
called `whisper-cpp-models`. The transcripts themselves are stored in a directory called `transcripts`
unless you specify a different directory.

### Transcripts Directory

By default, transcripts are stored in `~/.podcast-transcripts/transcripts/`.
You can change this by setting the TRANSCRIPT_DIR environment variable:

```shell
export TRANSCRIPT_DIR=/path/to/your/transcripts
```

Relative `TRANSCRIPT_HOME` and `TRANSCRIPT_DIR` paths are resolved from the working directory
where you run `transcribe`. Short-audio chunk links work with relative paths, including spaces.

### Other Configuration Options

You can also set the following environment variables or specify them in the .env file:

- **TRANSCRIPT_BACKEND** selects the default backend (`whisper-cpp`, `groq`, `mlx` or `voxhelm`).
  For example, set `TRANSCRIPT_BACKEND=voxhelm` for repeated Voxhelm runs. The environment
  overrides `.env`, and `--backend` overrides both. The built-in default is `whisper-cpp`.
- **TRANSCRIPT_MODEL_NAME**: The name of the model to use for the transcript
  (default is "ggml-large-v3.bin" for whisper-cpp, "whisper-large-v3" for Groq and "mlx-community/whisper-large-v3-mlx" for MLX).
  An empty value selects the default. Groq accepts "whisper-large-v3" and "whisper-large-v3-turbo".
  For MLX it can also be a local model directory, with `~` for your home directory. Start the path
  with `~/`, `./`, `../` or `/`: `transcribe` and `--show-config` then report a missing directory
  right away. Any other name that does not exist locally is looked up on Hugging Face.
- **TRANSCRIPT_PROMPT**: The prompt to use for the transcription (default is "podcast-transcript").
- **TRANSCRIPT_LANGUAGE**: The language code for the transcription (default is en, you could set it to de for example).
- **TRANSCRIPT_HTTP_READ_TIMEOUT**: Positive finite seconds for each complete Groq or Voxhelm request,
  including upload, server computation, response transfer and construction of the in-memory
  response (default is 1800, 30 minutes).
  This elapsed deadline cancels slow trickle responses as well as stalled reads. Connecting is
  also limited to 10 seconds, each upload write to 300 seconds.
  A timeout stops the run with an error naming the backend. The Groq backend retries rate-limited (429) requests
  at most 10 times in total. Rate-limit waits (including a two-second buffer) must be finite,
  positive and fit a cumulative wait budget equal to this setting. Waiting uses a monotonic clock;
  unusable delays stop with a retry-later error. A 429 body that cannot be decoded, including
  excessively nested JSON, provides no usable delay and stops the run without another request.

Remote Groq and Voxhelm responses (success and error) are streamed with a 32 MiB body limit,
even when Content-Length is missing or ambiguous. An unambiguous Content-Length above the
limit is refused before reading the body when Transfer-Encoding is absent. Requests replace
any supplied spelling of `Accept-Encoding`
with a single `identity` value and preserve other headers. A successful transcript response
must use HTTP 200 without `Content-Range`. Other 2xx statuses (including 206) and HTTP 200
with `Content-Range` are refused before reading or caching the transcript. A response with
any other `Content-Encoding` (gzip, deflate, br, ...) is refused before decoding, so a small compressed
block cannot expand past the limit. Overflow or refusal closes the response, fails the run
and preserves previous transcript files. Remote failures report status or category without response bodies, prompts, URLs or exception
messages. Timeout errors retain the relevant setting hint.

Source progress and request-error diagnostics omit URL credentials, query strings and fragments,
including redirect URLs. Requests and source cache hashing still use the original URL.

Source admission has separate budgets (environment or `.env`):

- **TRANSCRIPT_SOURCE_MAX_BYTES**: Positive integer maximum for each source hash/copy or response body;
  default 2147483648 (2 GiB), suitable for long episodes. Declared oversized responses are rejected
  early; actual streamed bytes are always counted, including when Content-Length is absent.
  Programmatic overrides must be positive integers or integer strings. Booleans, floats and
  other types are rejected before opening a source.
- **TRANSCRIPT_SOURCE_TOTAL_TIMEOUT**: Positive finite total seconds, default 3600 (one hour).
  Monotonic elapsed time is checked at each response (including redirects), streamed block and EOF.
  A blocked operation can take up to 60 seconds (30 for connecting), capped by this setting,
  before control returns to the deadline check.

Raise these limits for exceptionally large episodes or slow connections, for example
`TRANSCRIPT_SOURCE_MAX_BYTES=4294967296 TRANSCRIPT_SOURCE_TOTAL_TIMEOUT=7200 transcribe <url>`.
Source downloads close intermediate redirects without reading their bodies and follow at most
20 redirects. The final response must use HTTP 200 without a `Content-Range` header and have a
nonempty body. Partial responses (including 206), no-content responses (204/205) and empty bodies
are refused before source publication or subsequent audio preparation. If supplied,
`Content-Length` must be a single decimal value and match the streamed byte count. Every block
must be written completely to the staging file before the download can be published. Rejected
downloads close their response and remove partial files, preserving any existing target.
A normal cache hit makes no source request. If the publisher replaced the audio at the
same URL, an older run cached a fragment or the server sent an error page instead of the
audio, use the original full URL with this option.

```shell
transcribe --refresh-source https://example.org/episode.mp3
```

This transcription option accepts HTTP(S) sources only. Under the episode lock, it downloads
into private staging with the same limits. If the cached and downloaded bytes match by
SHA-256, normal cache reuse applies, including the usual settings checks. A change, even at
the same length, or a damaged set of cached chunks replaces the audio and retires all current
transcripts only after resampling and chunk preparation succeed. Allow space for both copies. If download or preparation fails,
the previous exports remain readable. Retry with `--refresh-source` to fetch again.

During replacement, `source.json` records a pending refresh until the complete audio and
chunk manifest are installed. After an interruption at this point, rerun normally with the
same URL and network access. The command downloads and prepares again even if the new
source file is already in place. Once installation finishes, a transcription failure can
be retried normally from the new audio. Previous exports may already be gone by then.
A hard stop can leave a full copy of the audio in a private `.prepare-*` directory.
Remove abandoned preparation directories manually only when no invocation is active.
These limits also bound each local-source hash/copy pass, excluding backend uploads and model hashing.
Local admission opens one nonblocking descriptor and accepts only regular files; FIFOs, devices and
sockets are refused before reading. Actual bytes, including file growth, are counted. Elapsed time
is checked before and after each bounded read/write and at EOF; filesystem I/O must return for the
check to run. Rejection preserves previous completed files and does not require native inference.
Source requests send `Accept-Encoding: identity`. The downloader ignores the content encoding
of intermediate redirects because it leaves their bodies unread. The final response must omit
`Content-Encoding` or use `identity`. The downloader rejects HTTP compression (including gzip)
before decoding to enforce the byte budget. Compressed audio formats such as MP3 remain supported.

## Usage

The installed executable is `transcribe`. Pass a local audio file path or an HTTP(S) URL;
MP3, AAC, WAV and FLAC input are supported. The default backend is local `whisper-cpp`:

```shell
transcribe <audio_source>
transcribe "/path/to/local audio.wav"
transcribe --language de --model ggml-large-v3.bin episode.mp3
transcribe --prompt "Python, Django, Wagtail" episode.mp3
transcribe --help
transcribe --version
```

`--help` and `--version` work without media tools and leave the transcript directories untouched.

Use `transcribe --show-config` to see the effective settings and their sources. You can try
overrides such as `transcribe --show-config --backend mlx --language de` before transcribing.
API keys appear as set or not set, and any other value that contains a key is shown as `[redacted]`. The tool preflight checks ffmpeg, ffprobe and the selected
local backend's requirements. Invalid timeout or byte limits are reported by setting name.
Exit 1 indicates an inspection or tool-check failure.

Use `transcribe --show-cache SOURCE` with the original local path or full URL to print the
episode directory, published export paths, any previous generation directory and the cached
backend, model and language. Exit 0 means at least one published export is present. A missing
or empty cache returns 1. This is a lock-free view, so files may change during a concurrent run.
Both commands work offline and leave the transcript store untouched.

For transcription, `--language`, `--model` and `--prompt` override the corresponding environment
and `.env` settings (`TRANSCRIPT_LANGUAGE`, `TRANSCRIPT_MODEL_NAME`, `TRANSCRIPT_PROMPT`) for this
invocation. The selected model, language and prompt identify the transcript cache, so a different
prompt transcribes the episode again. The episode's `cache.json` is limited to 64 KiB and is
checked twice. Configured settings (backend, model, language, prompt, MLX word timestamps,
Voxhelm service URL) beyond the limit are refused before the audio is prepared, so the published
transcripts stay untouched. The local model fingerprint and the per-chunk audio digests are known
only after preparation; settings that exceed the limit only together with them are refused before
any new transcript is written. By then, installing changed audio from a local file or a
refreshed URL (including a pending retry) has already retired the old transcripts.
Before accessing the source, whisper-cpp checks for `whisper-cli` on PATH and a regular
model file. Relative model paths resolve from `TRANSCRIPT_HOME/whisper-cpp-models/`;
an absolute path selects the file directly. Local restore needs no media tools.

`--processors` accepts a positive integer (1 or greater, default 1), with no upper cap.
With a value above 1, whisper-cpp cuts the audio into that many parts and transcribes them at the
same time, on the CPU as well as on the GPU. This is faster and needs more memory, but the text at
the cuts is often wrong or invented, and a part that fails can be missing without an error.
Invalid values fail at argument parsing before backend construction or audio preparation.
Other backends print a warning when you supply `--processors`. The public
`WhisperCpp` constructor has the same default and positive-integer requirement.

Progress lines on stdout show printable paths literally, including brackets and emoji shortcodes.
Use `--quiet` to suppress progress while keeping output paths, completion messages and diagnostics.

For scripts, use `transcribe --json "episode 1.mp3" > paths.json` or
`transcribe --json --restore-last-success "episode 1.mp3" > paths.json`.
On success, stdout contains one JSON object. Its keys are the returned format
labels and its values are the corresponding file paths, including spaces and Unicode.
Progress and diagnostics go to stderr. On failure the command exits nonzero and
stdout stays empty when transcription or restore fails. Check the exit status before reading the object.
On Unix, paths containing undecodable bytes use Python surrogate escapes in JSON.
Use Python’s `json.load` and `os.fsencode` to recover those original bytes.
`--json` cannot be combined with `--show-cache` or `--show-config`.

Press Ctrl-C during transcription to cancel. The CLI prints `Aborted.` and exits with status 130.
SIGTERM (`kill`) and SIGHUP (a closed terminal) cancel the same way, stop the running media or
inference command and exit with status 143 or 129. A SIGHUP ignored by the caller, for example with
`nohup`, stays ignored. SIGKILL cannot be handled: it leaves the running command and its temporary
files behind. Programs that start `transcribe` should therefore send SIGTERM first and allow a few
seconds for the cleanup before they send SIGKILL.

Example:

```shell
transcribe https://d2mmy4gxasde9x.cloudfront.net/cast_audio/pp_53.mp3
```

Or if you want to use the Groq API:
```shell
transcribe --backend=groq https://d2mmy4gxasde9x.cloudfront.net/cast_audio/pp_53.mp3
```

Or if you want to use the MLX backend (requires the `mlx` extra; macOS on Apple Silicon only):
```shell
transcribe --backend=mlx https://d2mmy4gxasde9x.cloudfront.net/cast_audio/pp_53.mp3
```

Or if you want to use a remote Voxhelm service:
```shell
VOXHELM_API_BASE=https://voxhelm.example.org \
VOXHELM_API_KEY=your_voxhelm_token_here \
transcribe --backend=voxhelm https://d2mmy4gxasde9x.cloudfront.net/cast_audio/pp_53.mp3
```

### Export an edited DOTe transcript

Create a copy of the episode’s `episode.dote.json` for your corrections. The original is a single
line in which `ü` appears as `\u00fc`. This command (Python 3.9 or newer) writes one field per line
with readable characters:

```shell
python3 -m json.tool --no-ensure-ascii episode.dote.json corrected.dote.json
```

Then edit the cue text in `corrected.dote.json`. To regenerate subtitles from your corrections, run:

```shell
dote-export corrected.dote.json --format srt corrected.srt
```

Before exporting, you can check reading speed for the whole edited transcript offline.
Choose a limit appropriate for your language and audience, for example 15 characters per second.

```shell
dote-reading-speed corrected.dote.json --max-cps 15
```

The check uses the same visible cues and display durations as the subtitle export.
It counts Unicode code points in the normalized cue text, excluding all whitespace
(including spaces and line breaks) and speaker labels. A combining mark counts
separately. For each cue strictly above the limit, the command prints the start
time and measured speed, followed by the total number of violations. Exit status
is 0 within the limit, 4 for violations, 1 for an input error and 2 for invalid arguments.

Choose `podlove`, `vtt`, `srt`, `txt` or `notes` for Podlove JSON, WebVTT, SubRip,
plain text or timestamped conversation notes. The command works offline with just the DOTe file. A successful export
replaces the destination and prints its path. For a JSON syntax error the message names the line
and column. An invalid transcript or a destination
that refers to the source file exits with an error and preserves the existing files. If the
new file is already in place but its directory cannot be synced, the command exits
with status 3: the export is visible but may not survive a crash.

Use `--speaker-labels` to include each cue’s DOTe `speakerDesignation` in subtitles:

```shell
dote-export corrected.dote.json --format vtt --speaker-labels corrected.vtt
```

For two cues on tracks A and B, WebVTT writes `<v A>Hello.</v>` and
`<v B>Hi!</v>`. SRT writes `A: Hello.` and `B: Hi!`. Label whitespace is
collapsed to a single line. Missing or blank labels leave the cue text alone.
WebVTT escapes markup characters in labels and adds a space after a trailing
hyphen, so a label such as `Host--` cannot form the `-->` cue delimiter. SRT uses fullwidth angle brackets,
braces and backslashes in labels so players display them as text.

To follow along with the recording, export one note per cue in transcript order.
Each note starts with its absolute timestamp and the speaker designation, if present,
on one header line. Each whitespace run in a designation, including line breaks, becomes one
space; leading and trailing whitespace is dropped, and a blank designation is omitted.

```shell
dote-export corrected.dote.json --format notes notes.txt
```

```text
[00:59:59.999] Zoë
One more thing…

[01:00:00.125]
Go ahead.
```

To check subtitles after editing the DOTe file, run:

```shell
dote-export corrected.dote.json --format srt corrected.srt --check
```

The check compares a regular subtitle file byte for byte with this renderer’s current
output. Other valid subtitle formatting can therefore count as a difference. Use the same
`--speaker-labels`, `--clip-ms` and `--offset-ms` options as the original export. Exit 0 means the bytes match, 4 means they
differ, and 5 means the destination is missing. The check leaves both paths untouched.
To refresh stale subtitles, rerun the command without `--check`.

For a clip cut from 10 to 12 seconds, export subtitles on the clip’s own timeline:

```shell
dote-export corrected.dote.json --format vtt --clip-ms 10000 12000 clip.vtt
```

VTT and SRT accept integer milliseconds with `0 <= START < END`. Cues that
overlap the clip are trimmed and timed from its start. A cue starting at END
is omitted. Rounded zero-duration cues keep their usual one-millisecond display
within the clip. SRT numbers the exported cues from 1.

If you added 1.5 seconds of intro audio, shift the subtitles later. A cue at
1–2 seconds will appear at 2.5–3.5 seconds.

```shell
dote-export corrected.dote.json --format vtt --offset-ms +1500 longer-intro.vtt
```

If you removed 1.5 seconds from the beginning, shift the subtitles earlier.
The same cue will appear at 0–0.5 seconds.

```shell
dote-export corrected.dote.json --format srt --offset-ms -1500 shorter-intro.srt
```

With both options, the exporter clips and rebases the cues first, then applies
the offset. Shifted cues that end at or before zero are omitted. Cues that
cross zero start at zero.

## Detailed Steps

The transcription process involves the following steps:

1. Download the audio file from the provided URL or copy it from the file path if one was given.
2. Convert the first audio stream in container order to a 16 kHz mono MP3. Stream
   default flags do not affect selection. Existing resamples and transcripts stay
   eligible for cache reuse under the normal cache rules.
3. Split the audio into chunks if it exceeds 25 MiB or 7,200 seconds; enforce both limits before publishing the chunk manifest.
4. Transcribe each audio chunk using either whisper-cpp (converts mp3 to wav first), mlx-whisper, the Groq API, or Voxhelm.
5. Combine the transcribed chunks into a single transcript.
6. Generate output files in DOTe JSON, Podlove JSON, WebVTT, SRT and plaintext formats.

The output files are saved in a directory within the transcript directory. The directory name is the
episode's file name (up to the first `.`) plus a short hash of the full URL or absolute file path, for
example `audio-3f2a9c41d0b7`. Episodes that share a file name, such as `.../123/audio.mp3` and
`.../124/audio.mp3`, therefore get separate directories. The output files themselves keep the readable
name (`audio.dote.json`, `audio.txt`, ...). Readable stems are shortened only when needed,
at UTF-8 byte boundaries; the hash still covers the complete original source identity.
Cache filenames keep the existing 213-byte UTF-8 limit for compatibility with saved
episodes. Atomic publication uses a short filename with the output's extension in
a private staging directory. The shared stem reserves space for the longest
export/resample suffix and the cache lock. Bounded source copies
keep ordinary audio extensions; very long extensions are shortened with the name.
Short existing keys and paths stay unchanged, except for newly reserved storage roles.
Previously unusable long names receive a new bounded cache key and rebuild once; older
directories are left untouched for manual recovery.

HTTP(S) downloads use only the URL path for their local filename. Percent escapes are decoded and
characters outside letters, digits, dots, underscores and hyphens become underscores; empty or
dot-only names use `episode.mp3`. Signed URL queries and fragments stay out of filenames, while the
full URL still identifies the cache hash. URL names requiring sanitization now have a different
readable cache-directory stem; their old directories are left untouched and a one-time download and
transcription rebuild occurs. Copy any outputs you need before deleting those old directories. Source basenames matching `chunks.json`, generated MP3/WAV chunks, raw JSON,
DOTe JSON, whisper-cpp intermediates or the resampled MP3 are reserved (case-insensitively,
compared after byte shortening) and prefixed with `episode_`. Storage roles are checked before preparation or transcript invalidation;
source bytes never double as a control document or generated transcript.

Local files are fingerprinted by SHA-256 on each run. Editing or replacing audio at the same path
prepares new copied, resampled and chunk audio in owned staging, even when the size stays the same.
Only successful preparation retires the previous audio and transcripts. On copy, resample or probe
failure, previous completed files remain available for manual recovery. Their `source.json` completion
marker is removed, so they are explicitly non-current and never returned for the changed source.
Restore valid source audio and rerun to retry; abandoned staging from a process crash can be removed
manually when no invocation is active. Local caches without a fingerprint are rebuilt once.
The new fingerprint is recorded after preparation succeeds; backend-setting invalidation remains independent. The original source must
remain available on each run for content verification; a missing source produces an error asking you
to restore it, even if copied audio is cached.

Each step caches its result as a file in that directory and is skipped on later runs if the file
exists. The directory also holds a `cache.json` that records the backend, model, language and prompt
used for the transcripts, for whisper-cpp also the `--processors` count. If you re-run with different settings (for example `--backend groq` after
`whisper-cpp`, or another `TRANSCRIPT_MODEL_NAME`), replacement chunk transcripts and all four exports are generated in private staging while the
last complete generation remains available under its original `cache.json`. Failed inference,
validation or export leaves those previous files unchanged. The chunks finished before a failure stay
in their `.replacement-*` staging directory: a retry with the same settings and prepared audio
transcribes only the missing chunks and creates all exports again. Runs with other settings neither
use nor remove them;
returning to the old settings can still reuse the old complete generation. If exports of the old
generation were deleted, they are first derived again from its DOTe file; if that file cannot be used,
the run stops and asks you to correct or remove it. Removing it gives the old generation up: the next
run with new settings deletes the remaining old transcripts before it transcribes. A replacement whose
publication was interrupted continues from its staging as well. To start over instead, for example
because a staged chunk was damaged, delete the episode's `.replacement-*` directories while no
invocation is active. If the published
generation has all its exports but is unreadable (for example a corrupt or hand-edited DOTe export), it is not retained:
the new settings replace it in place, as for an incomplete generation. Staging directories
(`.replacement-*`, `.backup-*`) created by new runs carry a small `.stage-owner.json` manifest
binding the episode, directory name and filesystem identity. Once the audio is prepared, the next run reclaims only stages
with a valid matching manifest while holding the episode lock, except replacements with finished
chunks of the current audio that are not published yet. Platforms that cannot reclaim stages safely
remove a failed replacement at once. Cleanup opens and deletes relative
to verified directory descriptors; symlinks cannot redirect it. Platforms without safe descriptor-based
recursive deletion retain stages for inspection. Unmarked legacy stages, copied/restored stages with
changed identities and unrelated matching-prefix directories are left untouched. Inspect these and
remove them manually only when no invocation is active; the prefix alone does not prove ownership.
Ordinary transcript reuse also records each prepared MP3 chunk's SHA-256 in `cache.json`,
binding raw chunks and all derived exports to their admitted MP3 bytes. Each invocation hashes
the prepared MP3 bytes before reuse, including the owned short-audio symlink target. Hashing streams
1 MiB blocks with a shared 64 GiB and one-hour budget per pass. New inference is checked
again before publishing its raw chunk and before exports. Same-name, same-size edits are
refused before inference or transcript retirement, even if backend settings changed; the
previous complete outputs remain available. Restore the original prepared bytes or move
the episode directory aside and rerun to build a fresh cache. Older transcript metadata
without chunk digests retranscribes once, keeping readable complete outputs until the
replacement succeeds. The same applies to whisper-cpp transcripts whose `cache.json` does not
record the `--processors` count: earlier versions used 4 by default.
The existing chunk-name manifest format remains compatible.
Prepared audio is reused. Steps only move their output into place after they succeeded, so a failed download, ffmpeg
run or transcription raises an error and is retried on the next run. Chunked transcripts are combined
using each chunk's audio duration, so timestamps stay aligned for episodes longer than 2 hours.
Every supplied duration (including the last or only chunk) must be a finite, nonnegative integer
or float representable in milliseconds; booleans and numeric strings are refused before reading
chunks or opening output. Zero is valid and a single chunk retains its original bytes. Decimal
representations of durations are summed exactly, then each cumulative offset is rounded to the
nearest millisecond, with ties to even. Raw cue conversion uses the same rounding rule. Offsets
are never rounded per chunk, so equivalent duration partitions do not accumulate rounding drift.

MLX caches also include `word_timestamps`. Changing this option retranscribes while keeping
prepared audio; older MLX caches rebuild transcripts once. Remote API key rotation still reuses
transcripts.

Local whisper-cpp model files and existing local MLX model files/directories are fingerprinted by
SHA-256 on each run. Each artifact is opened once with nonblocking/no-follow flags, checked as
a regular file through that descriptor, and hashed through that same descriptor. File and directory
symlinks, FIFOs, devices and sockets are refused. Each model identity pass has a shared 64 GiB
byte limit, a 100,000-entry limit (including directories) and a one-hour monotonic elapsed budget,
separate from audio-source limits; growth is counted and time is checked before/after each 1 MiB
read and at EOF. Filesystem I/O must return for elapsed
checks to run. Admission failure starts no inference and preserves existing transcripts.
Enumeration and all file reads share these limits, including each post-inference recheck.
Directory identities include every regular file, including hidden files and
VCS/tool metadata, and their relative filenames. Any change can cause retranscription; use a
model-only directory to avoid incidental cache invalidation. Directory
symlinks inside a model are refused, including file symlinks (use their regular-file paths).
Traversal and leaf reads are anchored to an opened root and no-follow directory descriptors;
queued components are reopened relative to that root and their admitted identities are checked.
All directory identities and the named root are rechecked before returning a fingerprint.
A rename/replacement during hashing is refused without reading a replacement symlink's target
or starting inference. Directory models require OS support for no-follow directory descriptors;
unsupported platforms refuse them explicitly. Keep model directories stable and retry after
concurrent updates finish. Replacing a local model
at the same path retranscribes while retaining prepared audio. Existing caches without this identity
rebuild transcripts once. Remote model IDs and API keys are excluded from artifact hashing.
For existing local models, each newly inferred chunk is staged privately and published only after
the model identity is rechecked against the one recorded for the cache, so a chunk produced after
the model was replaced never becomes reusable. A changed model stops transcription with a retry
diagnostic; the next run with the new model creates replacement transcripts and retains prepared audio.
Keep model artifacts unchanged throughout a run: the check runs after each inference, so a change
that is restored before that check is not detected. An interrupted run with an unchanged model
resumes from its completed chunks. Each recheck hashes the model once, as at run start.

New cache directories (including missing parent components) request owner-only access (0700).
Outputs are staged inside private directories, and new audio, transcript and metadata files request
0600 permissions without changing the process umask. These permissions rely on the filesystem's
access-control support. Existing directories and destination file permissions are preserved; protect
legacy shared caches with your OS permissions before reuse. Exports in the episode directory are
private by default. To share them, copy to an intentional public destination or explicitly change
export permissions; replacement preserves those destination permissions. Cache-change progress
omits metadata values, including the prompt.

Each `transcribe` invocation holds a per-episode OS file lock from preparation through final exports.
A concurrent invocation for the same episode exits with “Episode cache is busy”; retry when the
first run finishes. Other episodes can run concurrently. Both transcription and last-success
restore attempt to release the lock even when the operation fails. If release also fails, the
original error keeps its recovery details and the CLI reports the lock failure in an exception note.
After a successful operation, a release failure is logged as a warning and the installed
transcript paths are still returned. The OS releases its locks on process exit. On Unix, a `TRANSCRIPT_DIR` on a
file system without `flock` fails with an error instead of falling back to a marker-file lock that could
outlive a crash. The same applies on any platform where filelock offers only a marker-file lock. Leave
library-managed files in the `.locks` directory under `TRANSCRIPT_DIR` alone. Do not manually remove locks or episode data while a transcription is active.

Native media/model command stderr is drained into a 2,000-byte memory tail (up to 20 displayed
lines), with `[stderr truncated]` when earlier diagnostics are dropped. No stderr disk spool is
used. Errors and timeouts include the tail; cancellation and timeouts reap live owned process trees.
The same deadline includes waiting for inherited output pipes to close: a descendant retaining a
pipe keeps the command incomplete, even if its parent exited successfully. This preserves process
identity until cleanup. On POSIX, exit is observed without reaping the leader, then the owned
process group is killed before accepting any exit status, including zero. Children in that group
are retired even if they close or redirect both pipes; unrelated process groups are not signaled.
On macOS without `waitid`, the supervisor waits for the owned child's `NOTE_EXIT` kqueue
notification or an `ESRCH` from registering that child. Other notifications leave the
command waiting within its original deadline.
Children that deliberately create a new session/group are outside this ownership contract.
On Windows, timeout/error cleanup uses `taskkill /T`; successful pipe-detached descendants do not
have the POSIX group-retirement guarantee.

Native ffprobe metadata capture is limited to 64 KiB each for stdout and stderr during execution.
Overflow terminates and reaps the probe's process tree; the existing 60-second timeout also applies.
Failures preserve previous audio, completion markers and transcript outputs.

Outputs are synced before rename, then their owning directories are synced. Chunk/source completion
markers are published and synced after their referenced data; retiring a marker is synced before
changing that data. Short-audio symlinks sync their directory entries and reference already-published
resampled audio. Process interruption cannot expose a partially written file. On filesystems that
honor file and directory fsync, this ordering also protects completion claims across power loss;
hardware/filesystem guarantees still apply. Unsupported directory syncing fails the step rather than
claiming durable completion. A sync failure after rename may leave a complete new file visible, but
no later completion marker is published. Incomplete generations are rebuilt on retry. This does not
make a multi-file replacement transactional. Before publishing a successful settings replacement,
the previous transcript metadata, chunks and all exports are copied byte-for-byte and durably to
`<episode-directory>/.previous-transcripts/`. The current `cache.json` is retired before replacing
files and published last, so interrupted promotion cannot advertise old/mixed bytes under new
settings. Promoted exports are byte-identical to the staged ones. Readability scans, backup and promotion
copy regular files in blocks of at most 1 MiB, without retaining whole binary exports in memory.
The streamed reader reads at most the initial file size plus one probe byte and refuses growth
before excess bytes reach staging. It also checks size, modification and change times and the total
bytes read at EOF. A changed source aborts the copy and leaves its destination intact.
Each readability pass and each promotion/restore pass has a shared limit of 100,000
visited directory entries (including unrelated entries and repeated scans), 64 GiB of
aggregate transcript bytes read across hashing and copying, and one hour of elapsed time.
If a readability check reaches any of these limits, the run reports the limit and stops
before starting replacement inference. The published transcripts, cache marker and any
existing recovery copy are preserved.
Settings replacement scans the current and staged transcript inventories once for promotion
and reuses those lists for publication. It records file identities, sizes and modification and
change times for published and staged exports, chunk transcripts and `cache.json`. Before replacing
recovery, promotion rechecks those files and both chunk directory generations. It rechecks the
staged generation again before retiring the public `cache.json`. Each backup and promotion copy must
read its recorded file generation. An edit caught during backup preserves the public generation,
and an edit caught during copying prevents the new completion marker from being published.
The episode lock coordinates running commands. Avoid editing the episode or private staging
while promotion is active.
Inventories are bounded before sorting; growing files count against the same byte limit.
Time is checked around reads/writes and at EOF; filesystem operations must return for
checks to run. Refusal while preparing a backup leaves current transcripts and the prior
recovery copy unchanged. During publication the cache completion marker stays absent on
failure, and a complete recovery copy remains available. Split unusually large episodes
or narrow excessive generated inventories before retrying. Prepared-audio hashing retains
its separate limits described below. JSON parsing and export rendering keep their existing memory behavior. Retry completes an incomplete
promotion from its staged chunks; the recovery copy remains available. Each
successful settings replacement replaces this one recovery copy with its predecessor. It contains
transcripts only, not audio. To return to the previous transcripts, or to restore them after an
interrupted promotion, without downloading,
preparing audio, loading a model or contacting any transcription service, run:

```shell
transcribe --restore-last-success <same-audio-source>
```

If the current transcripts have a `cache.json`, restore first copies them to
`<episode-directory>/.displaced-transcripts/` and refuses to continue when that copy fails. After
the restore they become the new recovery copy, so running the command again switches back, provided
that their DOTe and chunk transcripts are valid. If the
restore stops in between, run it again: both generations are still there. Without a `cache.json`,
the current files are the rest of an interrupted promotion; they are replaced without a copy and the
recovery copy stays where it is.

When the restored recovery copy makes room for the new one, it is removed only if all its files are
identical to the published ones. Otherwise, for example if it holds an export edited by hand, it is
kept as `.previous-transcripts-<id>`. Current transcripts with a missing export other than SRT cannot
be restored later and are kept under such a name, too. No command reads or removes these copies; delete them
yourself when you no longer need them.

Use the same source string and `TRANSCRIPT_DIR` as the interrupted run; the source file need not
be available. Restore holds the episode lock, verifies the backup's exact inventory/byte digest,
copies it to private owned staging, rechecks the copied inventory digest, validates the staged
transcript schemas and checks the current source/chunk completion markers against
the recorded audio generation. Native `*.whisper-cpp.json` chunks must pass the same
64 MiB limit and schema checks as fresh whisper-cli output. Restore uses the admitted DOTe transcript to regenerate Podlove,
WebVTT, SRT and plaintext in staging with the same exporters as a new transcription. Backups
made before the SRT export existed contain no `.srt` file; they are still admitted and their
restore publishes a generated SRT export. Once a backup contains a `.srt` file, it is part of the
verified inventory like every other export. It publishes
those exports alongside DOTe and the backed-up chunk transcripts, removes stale transcript files,
and publishes the original `cache.json` bytes last. The recovery copy stays available until this
is done. Snapshot admission and export conversion failures preserve current exports and metadata.
Once publication starts, an interrupted data copy leaves the public cache marker absent. A sync
error after the final metadata rename may leave a fully copied generation visible. Missing, edited
or unmarked legacy backups are refused before publication. Such backups remain available for manual inspection
and copying individual exports out. Version 2 recovery manifests also bind the resampled MP3,
every admitted MP3 chunk (including the short-audio link's owned target), and any cached chunk WAVs
to streamed SHA-256 byte evidence. The short-audio link is checked again during fingerprinting.
A link redirected away from the episode's own resampled file stops recovery before publication.
Each pass hashes the resampled file once and checks its file generation before reusing the digest
for the link. Both names remain in the fingerprint. Additions and removals affect that identity.
Hashing uses at most 1 MiB reads, a shared 64 GiB byte ceiling and a one-hour elapsed budget per pass; growth is
counted and filesystem I/O must return for time checks. A settings replacement hashes prepared
audio before any inference, so an unhashable inventory fails without spending inference work, and
refuses promotion when the prepared audio changed during transcription. Restore rechecks audio after snapshot
validation, immediately before publication. The episode lock excludes cooperating invocations;
external editors must leave prepared audio and private staging alone during restore. This is no
atomic fence against noncooperating writes after the final check.
Legacy version 1 manifests without prepared-byte evidence are refused, without changing their
backups or current exports. Inspect/copy those exports manually, or rerun ordinary transcription
with stable prepared audio to rebuild a completed generation; a subsequent successful settings
replacement writes a version 2 backup. Restore never invokes inference to upgrade a backup. Source-audio
changes retain their separate preparation semantics; keep external backups for older audio/transcripts.

Combination requires at least one DOTe chunk. An empty chunk inventory raises an error
and preserves any existing combined transcript. A validated silent chunk with an empty
`lines` list is accepted. Before reading each chunk in a multi-chunk transcript,
assembly checks that its rounded cumulative offset fits the DOTe limit of
9,007,199,254,740,991 milliseconds. An overflow names the chunk position and
preserves any previous combined transcript. The final chunk's duration must
still be valid, but does not contribute to a checked offset.

Combined episodes admit at most 250,000 DOTe lines and 64 MiB of serialized UTF-8 DOTe
JSON, including escaped text, speaker labels, unknown line fields, separators and timestamps.
Both budgets are charged while assembling chunks, before retaining another line or publishing
any combined export. Single-chunk assembly reads one byte-limited snapshot of a regular DOTe file,
checks the line count after JSON decoding and before validating individual cues, and publishes
the exact admitted bytes, including whitespace.
A source that changes during the read is refused. Exceeding either limit fails explicitly. Split
unusually large episodes into separate inputs. A refused settings replacement preserves all previous
completed exports.
If closing a bounded input also fails, the reader reports the original refusal. A close failure
on its own also rejects the read.
Multi-chunk assembly checks each decoded chunk's line count against the remaining episode
budget before parsing its cue timestamps. It reuses the validated cue times when shifting
each chunk and validates the combined cues before serializing directly to staging.

### Transcript and cached-artifact validation

Native whisper-cpp timestamps use the same full `HH:MM:SS,mmm` grammar and upper limit as DOTe
below. Each segment's `offsets.from` must be a nonnegative
JSON integer and is copied unchanged to `seek`. Negative, boolean, floating-point and quoted offsets are
rejected. Malformed native schemas and JSON raise a
controlled error without transcript text and preserve previous native and converted raw caches.

Successful Groq/Voxhelm responses, raw, DOTe, native/MLX output and cache-control JSON reject
duplicate object keys at every depth, without echoing values. Ambiguous control markers stop reuse and preserve existing files; repair or
remove the marker deliberately before retrying.

All backend results must be Whisper objects containing a `segments` list. An empty list is a valid
silent transcript. Each segment requires string `text` plus numeric `start` and `end` in seconds;
optional top-level `text` must also be a string. Segment text must contain only Unicode scalar
values; an unpaired surrogate (for example a JSON `\ud800` escape) is rejected before any raw cache
or DOTe is written, and the error names the raw chunk. Times must be finite, nonnegative,
representable in milliseconds, and ordered (`end >= start`); booleans and numeric strings are
rejected.
In episodes with several chunks, cues that reach past the end of their chunk's audio are cut there
when the chunks are combined, because Whisper pads the last window of a chunk to 30 seconds. Empty
cues that start after that end are dropped; cues with text keep it. The last chunk is not changed.
Segment starts must be nondecreasing in the supplied order. Equal starts, overlapping segments and
zero-length cues are allowed; segments are never silently sorted, so text/speaker association stays
unchanged. Out-of-order backend and cached raw/DOTe lists are refused before cache/export publication;
combined chunk starts are checked again after offsets. Older out-of-order caches require deliberate
correction or removal following the cache repair instructions below. Valid fractional seconds use
decimal nearest-millisecond rounding
with ties to even, matching cumulative chunk offsets.
Each raw endpoint must round to at most 9,007,199,254,740,991 milliseconds. This check
applies before publishing a new raw chunk and when reading an existing one. A corrected
backend response can be retried using the same prepared audio.

Raw Whisper JSON and DOTe files must be stable, regular UTF-8 files without symlinks and at
most 64 MiB each, counted during reading. This limit applies before JSON parsing, including
cached chunks and DOTe inputs to multi-chunk combination or export.
The raw Whisper and DOTe loaders also check supplied byte snapshots against the same limit
before UTF-8 decoding and use those bytes directly. DOTe cue-line limits still apply.
Cached raw chunks are validated before reuse. Whisper segment text and optional top-level `text`
must contain only Unicode scalar values, so an escaped unpaired surrogate is rejected.
Per-chunk receipts record the digests of the validated raw Whisper bytes and the derived DOTe.
Replacing raw JSON with valid corrected data under the same name refreshes the derived chunk,
combined DOTe and all exports using the cached raw data. Legacy chunks without a receipt rebuild
once. Receipts are written after all exports succeed, so an interrupted refresh is retried.
If a `chunk_NNN.dote.receipt.json` file is unreadable or malformed, remove it and rerun to
regenerate the derived files from raw JSON.
If an older or edited raw chunk is rejected, correct `chunks/chunk_NNN.json` or remove it and
rerun to retranscribe that chunk. The next successful run refreshes any affected derived files.
Valid prepared audio and other raw chunks are reused. Surrogate errors identify
the cached filename and the top-level field or segment position without including transcript text.

DOTe cue text and optional `speakerDesignation` must be strings containing only Unicode scalar
values. An unpaired surrogate is rejected before combining or exporting. The error identifies the
cached filename and line number. A missing `speakerDesignation` defaults to an empty speaker in
Podlove. Cached DOTe cues use full `HH:MM:SS,mmm` strings: at least two hour digits, exactly two
minute/second digits (00–59), and exactly three millisecond digits. Multi-day times are supported
up to 9,007,199,254,740,991 milliseconds (`2501999792:59:00,991`), the largest safe integer for
JSON consumers using double-precision numbers. The DOTe formatter accepts only nonnegative integer
millisecond counts up to this limit and raises `ValueError` for other values. This range also
applies when generating DOTe chunks from raw Whisper. Out-of-range times, suffixes, malformed
widths and reversed cues are rejected before combining (including single-chunk copies) or writing
any export. Existing output bytes are preserved on validation failure. Correct or remove the
invalid DOTe cache and regenerate its combined exports before retrying.

## Output Formats

By default, transcription and `--restore-last-success` report one path per published format using the same
labels and file suffixes. Each path is printed literally on one line after its label, without Rich
markup, emoji, styling or line wrapping, so names such as `[bold]Mix[/bold]` or long paths can be
copied from stdout unchanged. A path that Python's `str.isprintable()` rejects (tabs, line breaks and other
control characters, undecodable bytes, but also spaces other than the ASCII space, such as a
non-breaking space) is printed as a quoted Python string literal with escapes (for example
`'/out/tab\there/episode.txt'`) instead; decode the literal to get the path. The output inventory, both receipts and `transcribe --show-cache` share one
suffix-to-label mapping in `episode_paths.py`. During a transcription run, missing Podlove, WebVTT, SRT and plaintext
exports are generated from one validated snapshot of the combined DOTe. An edit after
that snapshot does not affect these exports. Existing exports are reused when the chunk receipts
match. Repairing missing exports checks the combined DOTe against the 250,000-line episode
limit before building export cues. If it exceeds the limit, existing files are preserved.
Correct or remove the cached combined DOTe and rerun. A regenerated DOTe chunk refreshes
every export from the new combined DOTe.
Combining multiple DOTe chunks and exporting WebVTT, SRT or plaintext check each staged write for
completeness. An incomplete write aborts publication and preserves any existing destination file.

When calling the standalone Podlove, WebVTT, SRT or plaintext converters, choose a destination
distinct from the DOTe source. A destination that refers to the same file, including through
another path spelling or a hard link or symlink, raises `ValueError` before publication.

- **DOTe JSON (*.dote.json)**: A JSON format suitable for further processing or integration with other tools.
- **Podlove JSON (*.podlove.json)**: A JSON format compatible with [Podlove](https://podlove.org/) transcripts.
  The entire DOTe file is validated before publication. The export reuses the validated integer
  milliseconds and keeps equal cue endpoints. It formats both timestamps as `HH:MM:SS.mmm`
  with at least two hour digits, dropping redundant leading hour zeros from older DOTe files.
- **WebVTT (*.webvtt)**: A subtitle format that can be used for captioning in media players.
  Cue text treats `&`, `<` and `>` as literal text, escaping them as entities. CRLF and CR
  become LF; consecutive blank or whitespace-only lines collapse to one line break, and leading
  and trailing newlines are removed so each segment remains one cue. Other line breaks are kept.
  The WebVTT export renders NUL (U+0000) in cue text as U+FFFD, following the
  [WebVTT parsing rule](https://www.w3.org/TR/webvtt1/#webvtt-parser-algorithm).
  Blank or whitespace-only cues are omitted. Nonblank cues whose start and end coincide after
  nearest-millisecond rounding (including equal source endpoints) render with an end one millisecond
  after the start. Other timings, overlaps and cue order are preserved. This display policy, shared
  with the SRT export, changes only the subtitle exports: raw source times and DOTe's existing rounded timestamps remain unchanged.
  WebVTT formats both endpoints from the milliseconds parsed during DOTe validation,
  using a decimal point and padding hours to at least two digits. Redundant leading hour
  zeros in older DOTe files are removed from the WebVTT export.
  Cues are written as UTF-8 to a private staging file, then the export is published after writing succeeds.
- **SRT (*.srt)**: The SubRip subtitle format expected by many video and editing tools.
  Cues are numbered from 1 and separated by a blank line; times use `HH:MM:SS,mmm` with a
  decimal comma. Cue text and timing follow the WebVTT rules above: the same line-break
  normalization, NUL rendered as U+FFFD, blank or whitespace-only cues omitted (without using
  a number) and coinciding endpoints extended by one millisecond. Because a blank-looking line
  ends an SRT cue, lines inside a cue that contain only whitespace are dropped. SRT has no escaping, so
  `&`, `<` and `>` are written unchanged. Cues are written as UTF-8 to a private staging file,
  then the export is published after writing succeeds. Episode caches created before the SRT
  export get their `.srt` file on the next run with the same settings, generated from the
  cached DOTe transcript without transcribing again.
- **Plaintext**: UTF-8 transcript text, written one DOTe entry at a time to a private staging file.
  A trailing line break in a cue also separates it from the next cue. Otherwise the exporter inserts
  a platform newline between cues. Line breaks within cue text and at the end of the final cue are
  preserved. An empty transcript produces a zero-byte file. The export is published after writing succeeds.

## Troubleshooting

### Regenerating cached Podlove, WebVTT or SRT exports

To apply current cue text and timing rules to a cached `.podlove.json`, `.webvtt` or `.srt` export,
locate that file with `transcribe --show-cache SOURCE`, delete the listed export, and rerun the same transcription command with
the same backend settings. The cached transcript is reused to regenerate the export.

### Cache directories from versions before 0.2.0

Before 0.2.0 the cache directory was named after the episode's file name only, so episodes with the
same file name shared one directory and a later run could return an earlier episode's transcript.
Those versions could also cache a failed step as if it had succeeded (for example a saved redirect or
error page instead of the episode audio, or a partial ffmpeg output), and multi-chunk transcripts
(episodes longer than 2 hours or larger than 25 MB after resampling) could have timestamps that drift
early.

0.2.0 does not migrate these directories, because the URL that produced a directory is unknown. They
are named without a hash suffix (for example `audio`) and are no longer read or modified: the first
run per episode after upgrading downloads and transcribes the episode again into a new, hashed
directory, so none of the problems above carry over. Copy any transcripts you still need out of the
old directories, then delete them once:

```shell
ls ~/.podcast-transcripts/transcripts/  # or $TRANSCRIPT_DIR
rm -r ~/.podcast-transcripts/transcripts/<old-episode-name>
```

### Chunk upload limits and local command deadlines

The full resampled MP3 must stay below 2 GiB (2,147,483,648 bytes), before chunk
splitting. ffmpeg receives an output-size limit, and the owned-command supervisor checks
actual file growth during execution (including after pipe closure) and at completion.
Reaching the ceiling fails even if ffmpeg exits successfully; a truncated file never
becomes prepared audio. Partial staging is removed and previous prepared audio/outputs
survive a failed replacement. Oversized existing resamples are refused. Split exceptionally
long sources into separate inputs rather than raising the chunk upload limit.

Chunks must be at most 25 MiB (26,214,400 bytes) and 7,200 seconds. Stream-copy splitting estimates
segment duration from the resampled file's size and duration, with 10% headroom for frame/header
and bitrate variation. Each newly prepared chunk must have positive size and duration before
publication. A chunk that is empty, has zero duration or exceeds either limit fails preparation
without a completion manifest. For a limit error, provide shorter source files and retry.
Cached chunks with zero bytes or exceeding the byte limit are rebuilt automatically. Short
files with positive size and duration within both limits use a symlink without re-encoding.
When ffmpeg converts a damaged or incomplete source, it can skip the unreadable part and still exit
successfully. Every transcription therefore compares the duration the source declares
with the converted one, also when the converted audio is cached, and prints a warning on stderr if more than 5 seconds are missing. The
transcript then covers only the converted part; replace the source file and rerun. This is only a warning because some
files declare no duration or an estimated one. A cut WAV file declares its shortened duration and
is not detected.

Before transcription, cached chunks must also pass the duration check, including single-chunk
episodes. Invalid durations stop the run and preserve previous transcripts. A fresh chunk's
probe result also supplies its timing for the same preparation run, while its file is unchanged.

Local commands also have finite budgets (positive finite seconds, environment or `.env`):

- `TRANSCRIPT_MEDIA_TIMEOUT`: 3600 (one hour) per ffmpeg resample, split or WAV conversion.
- `TRANSCRIPT_LOCAL_TRANSCRIPTION_TIMEOUT`: 21600 (six hours) per whisper-cli or MLX chunk transcription.

Increase these for unusually slow processing. On timeout or interruption, cleanup signals the Unix
process group or invokes Windows `taskkill /T`, then reaps the direct subprocess. If `taskkill`
fails, cleanup kills the direct child if it is still running and waits for it. Cleanup failure
warnings are best effort so a logging failure cannot mask the original capture error or prevent
the remaining pipe and thread cleanup. Partial outputs are removed and previous final outputs
preserved. Timeouts raise an error naming the operation;
failed commands report a bounded stderr tail. Retrying reruns the unfinished step.

The internal subprocess capture helper requires positive integer byte limits for
stdout and stderr before launching a command. Pass `None` for the stdout limit
to discard stdout. In stderr-tail mode, only the last bytes within the stderr
budget are retained. Incoming blocks trim only the oldest excess bytes. The
retained blocks are joined when failure diagnostics are needed. One elapsed deadline covers process startup, pipe reads and
completion. A startup overrun is detected once process creation returns, and
results are accepted only within the deadline.
If a pipe reader cannot be set up or started, cleanup stops and reaps the owned
command and reports the original setup error.
Pipe read and close failures stop capture with a bounded diagnostic for the first
fault. If the capture deadline has expired, the timeout takes precedence.

MLX inference runs in a separate worker process owned by the CLI, so the CLI process never imports
`mlx_whisper`. The worker loads only the standard library and `mlx_whisper` (not the CLI settings),
and the current directory is removed from its import path. Model, language and prompt are passed
through a private file rather than the command line. A stalled or crashed worker is killed and reaped
like whisper-cli; the episode lock is released, previous transcripts are kept and a retry starts a
new worker. The worker stops writing before its JSON result would exceed 64 MiB, and the CLI
removes the partial result and preserves any previous transcript. The CLI also enforces the
64 MiB regular-file bound when reading and validates the result before publication. Both the
worker and CLI reject nonfinite numbers anywhere in the result, including optional metadata
such as word probabilities. A refusal reports invalid MLX transcript JSON without naming
the source or including result values and preserves the previous transcript. Each chunk pays
the worker start-up and model load time.

Whisper-cpp passes a supplied 16 kHz mono PCM16 WAV directly to whisper-cli after checking
that the samples are nonempty and complete and that the path still names the inspected file.
Other inputs are converted to a validated WAV in a private temporary directory for that call.
The temporary WAV is removed after inference or failure. The source and any same-stem WAV
beside it are preserved. Retrying a failed transcription repeats the conversion.

The JSON that whisper-cli writes is admitted before parsing: it must be a regular file (no FIFO,
symlink or directory) of at most 64 MiB, counted while reading even if it grows. Oversized,
excessively nested or invalid output fails the chunk and discards the staged file. The
`*.whisper-cpp.json` intermediate is published after validation, and the validated segments are
reused to write the converted transcript. A refused output preserves any previous intermediate,
converted transcript and prepared audio.

### Invalid audio duration or a stalled probe

Each `ffprobe` process has a 60-second limit and is killed and reaped on timeout. Duration metadata
must contain a finite, nonnegative number. Chunks require a positive duration. Missing or malformed
metadata and process failures stop the pipeline with a bounded diagnostic before transcription.
Newly split chunks are probed before publishing chunk/source completion markers. An invalid duration
or a failed probe on an already cached chunk preserves existing combined outputs. Delete
`chunks/chunks.json` to regenerate the chunks from cached resampled audio, or run
`transcribe --refresh-source URL` to download a corrected URL source. Fix a failing ffprobe installation before rerunning.

### Recovering an invalid chunk manifest

`chunks/chunks.json` accepts only consecutive generated MP3 basenames starting at
`chunk_000.mp3`, in order, without duplicates. Each must be a regular file; the single short-audio
chunk may be a symlink to the episode's own resampled file. Absolute paths, traversal, other
symlinks and malformed manifests are rejected. All `cache.json`, `source.json` and `chunks.json`
control documents must be regular, non-symlink UTF-8 JSON files of at most 64 KiB, counted while
reading. The top-level value must be an object in `cache.json` and `source.json` and an array in
`chunks.json`. Invalid JSON, wrong top-level types, duplicate members, excessive nesting,
unreadable/special files and overflow stop the run before generation retirement and preserve
existing audio/transcripts and markers.
Missing markers remain distinct and trigger the existing recovery/rebuild path. Repair malformed
control JSON or remove its marker deliberately before retrying; the error names the marker
(`cache.json`, `source.json` or `chunks/chunks.json`) but never its values. Within the chunk limit,
a manifest with invalid chunk names still rebuilds the chunk set and its transcripts automatically.
The rebuild reuses downloaded and resampled audio. Invalid manifests remain in place until
transcript cleanup finishes, so interrupted cleanup is retried.

An episode may contain at most 512 chunks. Over-limit cached manifests are refused before
preparing audio or looking up chunk files, preserving the existing cache. Newly split chunks
are counted before validating or publishing them. For an over-limit episode, move any existing
episode cache aside and process the source as separate, shorter files.

### Output durability errors

Before staging an output, the writer syncs the destination directory entry in its parent.
It repeats this step for existing destinations, including directories left behind by a failed
attempt or created by another writer. It creates missing ancestors and syncs each new entry,
treating the first existing ancestor above the destination as already provisioned. If a parent
sync fails, the error names the directory with uncertain durability and the output has yet to
be published. The writer removes a directory it just created if it is still empty.
The parent of each output directory must therefore be readable and support directory fsync,
even when the output directory already exists. A parent the writer can traverse but not read
(for example mode `0711`) makes every write into that directory fail with this error until the
parent is readable again. Startup only creates and syncs `TRANSCRIPT_HOME` and `TRANSCRIPT_DIR`
when they are missing, so commands that publish nothing do not depend on these checks.

When writing fails before an atomic replacement, the destination retains its prior contents.
Atomic text and binary writes reject incomplete writes before replacing the destination.
Text written by the shared atomic writer, including JSON receipts, uses UTF-8.
Immediately before rename, the staged name is checked against the generation that was synced.
A detected change refuses publication and leaves the destination intact.
On POSIX the synced descriptor stays open through rename. On Windows the descriptor is
closed before the final name check because an open descriptor blocks rename.
If a staged text or binary output stream cannot be opened, the writer closes its file descriptor
and reports the stream error.
A transcript copy retains its original failure if closing the source or staged output descriptor
also fails, even if reporting the close failure fails. A close failure after a successful read
or write stops publication.
If syncing the destination directory fails after the rename, the command reports that the
replacement is visible with uncertain durability and names the directory. Once that sync
succeeds, a failure syncing a separate staging directory is logged as a warning about the
old staging name. The installed output is durable and publication continues.
If closing the directory descriptor also fails, the original sync error remains the
cause. A close failure after successful directory fsync is logged as a warning and publication
continues. Cache completion markers are written after their required artifacts are synced.
If a directory sync fails after a completion marker is removed, the error names the retired
marker and the directory whose sync failed. The marker is already absent and its retirement
has uncertain crash durability. Rerunning syncs the retained directory before changing
dependent files, even when the marker is already absent. If that sync fails again, the error
names the absent marker and the directory as well.

### Starting an episode over

To force a fresh download and transcription of one episode, identify its directory with
`transcribe --show-cache SOURCE`, delete the reported episode directory, and run
`transcribe` again:

```shell
rm -r ~/.podcast-transcripts/transcripts/<episode-directory>  # or $TRANSCRIPT_DIR/<episode-directory>
```

## Roadmap

- [ ] Support for multitrack transcripts with speaker identification.
- [x] Add support for other transcription backends (e.g., openAI, speechmatics, local whisper via pytorch).
- [x] Add support for other audio formats (e.g., AAC, WAV, FLAC).
- [x] Add SRT output.
- [ ] Add more output formats (e.g., TTML).

## Development

### Install Development Version

1. **Clone the repository**:

```shell
git clone https://github.com/ephes/podcast-transcript.git
cd podcast-transcript
```

2. **Sync the project environment**:

```shell
uv sync
```

This creates `.venv` and installs the project plus dev dependencies.

To ensure you’re using the repo’s pinned Python version, you can also run:
```shell
UV_PYTHON=python"$(cat .python-version)" uv sync
```

Common developer commands:
```shell
just lint
just typecheck
just test
```

`just check` runs all three on the pinned `.python-version`. `just test-oldest-python` runs the
test suite on Python 3.11, the oldest version allowed by `requires-python`, in an isolated
environment. A manually started GitHub Actions run (`workflow_dispatch`) runs both
(`.github/workflows/ci.yml`).

### Running Tests

The project uses pytest for testing. To run tests:
```shell
just test
# or: pytest
```

Show coverage:
```shell
coverage run -m pytest && coverage html && open htmlcov/index.html
```

Installed-entrypoint tests run `transcribe --help` and invalid-argument exits in isolated
directories without starting inference. CLI tests exercise successful dispatch through all four real backend factories with synthetic
settings, replacing only the transcription boundary; optional MLX native imports are isolated.
They check default backend/model selection, explicit processor and settings forwarding, output paths,
and failure exits. Tests set isolated transcript directories before importing package settings and
use no accounts or personal audio. Timing regressions also probe a tiny generated silent WAV
with the installed ffprobe, alongside exact-decimal timing and synthetic backend failure/restart checks.

Tests must not depend on how busy the machine is. If a command must reach a certain point before its
budget runs out, use the `expire_commands_when` fixture: it moves the command clock when an observed
event happens, instead of hoping that a child process starts within a second. To show that a process
was killed, observe its end (for example a closed connection) instead of sleeping.

### Code Style and Linting

Install pre-commit hooks to ensure code consistency:
```shell
pre-commit install
```

Check the type hints:
```shell
just typecheck
# or: mypy src/
```

Run lint/format:
```shell
just lint
```

### Publish a Release

Build the distribution package:
```shell
uv build --clear
```

Publish the package to PyPI:
```shell
uv publish --token your_pypi_token
```

## License

This project is licensed under the MIT License.

## Author

- [Jochen Wersdörfer](mailto:jochen-transcript@wersdoerfer.de)
