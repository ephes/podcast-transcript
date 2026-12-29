Unreleased
==========

### Fixes

- Report a missing local MLX model directory given as `~/...`, `./...`, `../...` or `/...` in `transcribe --show-config` and before the audio is downloaded or prepared. Before, the tool preflight said OK and the run failed only after preparing the audio, with an error about an invalid Hugging Face name.

0.3.0 - 2026-12-29
==================

0.2.0 has a git tag and a GitHub release but was never published to PyPI. If you upgrade from 0.1.7
on PyPI, the changes listed under 0.2.0 below are new to you as well. The first run per episode then
downloads and transcribes the episode again; see "Cache directories from versions before 0.2.0" in
the README.

### Compatibility

- Python 3.11 or newer is required for filelock 4.3.3 or later, which fixes security issues in episode locking. The episode lock no longer falls back to a marker file: on Unix a transcript directory whose file system lacks `flock`, and any platform where filelock offers only a marker-file lock, now fails with an error instead of using a lock that could survive a crash. Python 3.10 users will no longer receive package updates.

### Features

- Use `transcribe --refresh-source URL` to check for corrected HTTP(S) audio. Identical downloads reuse the cache unless its chunks are damaged. Changed audio or a damaged chunk set is replaced after successful preparation, and a normal retry detects interrupted replacements.

- Check edited DOTe subtitles with `dote-reading-speed SOURCE --max-cps LIMIT`. It reports the start time and reading speed of each cue above the selected limit.

- Adjust VTT and SRT subtitles for an added or shortened intro with `dote-export --offset-ms MS`. Export and `--check` apply the offset after clipping.

- Include DOTe speaker designations in WebVTT and SRT with `dote-export --speaker-labels`, including clipped exports and byte-for-byte checks.

- Check an existing SRT or VTT export after a DOTe edit with `dote-export --check`, including clip-relative subtitles. The check reports matching, different or missing output without replacing the file.

- Export timestamped conversation notes with `dote-export --format notes`. Each cue keeps its text and optional speaker designation.

- Export subtitles for an audio clip with `dote-export --clip-ms START END`. VTT and SRT trim overlapping cues and use clip-relative timestamps.

- Add `transcribe --json` to print the format-to-path mapping for a successful transcription or last-success restore. Progress and diagnostics go to stderr.

- Export a corrected DOTe transcript offline with `dote-export SOURCE --format {podlove,vtt,srt,txt,notes} DESTINATION`.
  It exits 1 when the export fails (a failure before publication, such as an invalid transcript,
  keeps existing files) and 3 when the destination was replaced but its directory could not be
  synced (durability uncertain).

- Inspect published exports and the previous generation with `transcribe --show-cache SOURCE`. Use `transcribe --show-config` to see effective values, their sources and local tool readiness. Both commands leave the transcript store untouched.

- Set `TRANSCRIPT_BACKEND` in the environment or `.env` to choose a default backend.
  Override it per run with `--backend`. Supplying `--processors` with another backend prints a warning.

- Use `--language` and `--model` to override backend settings for one transcription.
  Use `--version` to display the installed package version.

- Export transcripts as SRT (`.srt`) next to DOTe, Podlove, WebVTT and plaintext. Existing episode caches get the SRT file on the next run with the same settings without transcribing again, and `--restore-last-success` also restores backups made before SRT existed and publishes a generated SRT file.

- Use `--prompt` to override `TRANSCRIPT_PROMPT` for one transcription. The prompt is part of the transcript cache identity, so a different prompt transcribes the episode again. Settings whose `cache.json` would exceed the 64 KiB control-file limit are refused instead of leaving a cache the next run rejects: configured settings are checked before the audio is prepared, and together with the local model fingerprint and per-chunk audio digests, which are known only after preparation, before any new transcript is written.

### Fixes

- Print one line for an invalid `.env` file or an unusable transcript directory. Before, `transcribe` ended with two Python tracebacks.

- Mention `--refresh-source` when a downloaded file cannot be converted. Before, every retry failed on the same cached file, for example an error page, without saying how to download it again.

- Name the language when whisper-cli ends without a transcript, as it does for `--language deutsch`. Before, the message only named a missing temporary file.

- Leave out the ffmpeg version banner, which hid the reason when a source could not be converted.

- Say where to download a missing whisper-cpp model, that `--restore-last-success` found nothing to restore, and at which line and column an edited DOTe file is invalid JSON.

- Describe the model download and a readable way to edit DOTe files in the README, and use an example address for Voxhelm.

- Load an MLX model directory given as `~/...`, for example in `.env`. Before, the cache fingerprinted it, but the MLX worker took the name for a Hugging Face model and failed.

- Use the default model when `TRANSCRIPT_MODEL_NAME` or `--model` is empty. Before, only Voxhelm did; MLX took the working directory for the model and read all its files.

- Refuse the Groq model `distil-whisper-large-v3-en` before the source is accessed. Groq shut it down on 2025-08-23; use `whisper-large-v3-turbo`.

- Report a mistyped local path without creating an empty episode directory or asking to restore a source that was never cached.

- Transcribe with `--processors 1` by default. whisper-cpp cut the audio into four parts, also on the GPU, and often wrote wrong or invented text at the cuts. The count is now part of the transcript cache identity: existing whisper-cpp transcripts are transcribed again once on the next run, and the old ones stay in use until that succeeds and are then kept for `--restore-last-success`. Transcription takes longer; `--processors 4` selects the former behavior.

- Keep the previous transcripts when settings change and an export is missing, for example the plain text that podcast-pipeline deletes before every run. The missing export is derived from the DOTe file first. Before, all previous transcripts were deleted before the new ones existed.

- Stop the running whisper-cli, MLX or ffmpeg process and remove temporary files when `transcribe` receives SIGTERM or SIGHUP, as Ctrl-C already did. The command exits with status 143 or 129. Before, the process kept running unnoticed.

- Warn on every run when more than 5 seconds of the declared source duration could not be converted. ffmpeg accepts files with a missing end, which silently produced a partial transcript.

- Combine chunks of long episodes even if Whisper places cues after the end of a chunk's audio. Such cues now end with their chunk and empty ones after it are dropped. Before, every run failed with "starts must be nondecreasing". Existing caches recover on the next run without transcribing again.

- Keep the finished chunks when replacing a transcript with new settings fails. A retry with the same settings transcribes only the missing chunks, and an interrupted publication continues without transcribing again.

- Keep complete current transcripts when `transcribe --restore-last-success` replaces them. They become the new recovery copy, so running the command again switches back. A recovery copy with exports that differ from the restored ones, such as hand edits, is kept as `.previous-transcripts-<id>`.

- Print transcription progress literally on stdout so bracketed paths survive Rich formatting.
  Use `--quiet` to suppress progress while retaining final results and diagnostics.
- Linux type checking now skips the kqueue fallback used on systems without waitid.

- Ctrl-C during transcription prints `Aborted.` and exits with status 130. A lock-release warning remains visible if cleanup fails.

- Handle CLI help, version and argument errors before loading settings or creating directories.
  Check whisper-cli and the selected local model before downloading or preparing audio.

- Print transcript output paths literally after a successful transcription or `--restore-last-success`: Rich markup such as `[bold]` or emoji codes in directory names are no longer interpreted, and long paths are no longer split across lines. Paths that Python's `str.isprintable()` rejects (control characters such as tabs or line breaks, undecodable bytes, spaces other than the ASCII space) are printed as a quoted Python string literal with escapes. The labels are unchanged.

- Only require `GROQ_API_KEY` when `--backend groq` is selected: `--help` and the other backends no longer print a missing-key warning, and a Groq run without a key stops with an error before any download or request ([#12](https://github.com/ephes/podcast-transcript/issues/12)).

- Validate native whisper-cli chunk JSON in the owned recovery snapshot before publishing a restored transcript.

- Pin staged transcript files and cache metadata through backup and publication to refuse concurrent edits.

- Retain stderr tails in blocks so long subprocess output avoids repeatedly copying the retained buffer.

- Stop transcript copies after the first byte beyond the admitted source size and preserve the previous destination.

- Apply the local transcript byte limit before parsing supplied DOTe snapshots, while preserving the cue-line limit.

- Apply the local transcript byte limit before decoding supplied raw Whisper snapshots.

- Preserve transcription and restore errors when episode lock release also fails, and warn separately about release failures after successful operations.

- Keep successfully synced outputs published when syncing the old staging name fails, and warn separately about uncertain stage cleanup.

- Report capture pipe close failures, preserving the first pipe fault and the timeout priority.

- Stop and reap owned subprocesses when a capture drain worker cannot be constructed or started, preserving the setup error.

- Reject standalone Podlove, WebVTT and plaintext export destinations that refer to the DOTe source.

- Reject incomplete writes while streaming combined DOTe JSON and preserve any previous output.

- Preserve the original directory fsync failure when closing the descriptor also fails, and warn on a close failure after successful fsync.

- Reject nonfinite numbers anywhere in MLX results before publishing, preserving any previous transcript.

- Stage whisper-cpp WAV conversion privately per call, preserving the input and any same-stem WAV beside it.

- Report uncertain durability when a completion marker was removed but its parent sync failed, and repeat the sync before updating dependent files on retry, naming the absent marker and directory if it fails again.

- Sync each output file's destination directory entry in its parent before publishing, including a destination already visible during concurrent creation or retained after a failed attempt. Existing intermediate ancestors are still treated as provisioned. The parent of an existing output directory must now be readable. Startup still only creates and syncs missing `TRANSCRIPT_HOME` and `TRANSCRIPT_DIR` directories.

- Reject incomplete source audio writes before publishing the download and preserve any previous cached file.

- Follow source redirects with compressed bodies without reading them, while still requiring identity encoding on the final response.

- Preserve existing WebVTT and plaintext exports when any streaming write is incomplete.

- Refuse incomplete atomic text and binary writes before replacing the destination, and write JSON receipts as UTF-8.

- Enforce the episode DOTe line limit when regenerating missing exports from a cached combined transcript.

- Check each DOTe chunk against the remaining episode line budget before parsing its cue timestamps.

- Format Podlove cue timestamps consistently from validated milliseconds, including zero-length cues.

- Refresh DOTe chunks and all transcript exports after valid raw Whisper chunks are replaced, using receipts to verify cache reuse.

- Regenerate Podlove, WebVTT and plaintext from the admitted DOTe when restoring last-success transcripts.

- Refuse a last-success backup if a published transcript file or its cache marker changes during copying.

- Follow source redirects without reading intermediate response bodies.

- Require a single valid Content-Length when supplied for source audio and reject mismatches before caching.

- Reuse a cue's trailing line break as the plaintext separator, preserving paragraphs and final line breaks.

- Format WebVTT timestamps consistently when cached DOTe times contain extra leading hour zeros.

- Refuse publication when a staged output changes between syncing the file and checking its name before rename.

- Preserve a bounded transcript read refusal when closing its input descriptor also fails.

- Enforce the Groq and Voxhelm request deadline through construction of the in-memory response.

- Reject oversized Groq and Voxhelm responses before reading the body when Content-Length declares their size unambiguously.

- Preserve transcript copy and command errors, including timeouts, when logging a cleanup failure also fails.

- Enforce the 64 MiB MLX result limit during writing and preserve the previous transcript on overflow.

- Reject negative, non-integer and out-of-range DOTe timestamps at formatting time. A chunk cue
  shifted past the limit names its chunk file and line.

- Check the single-chunk DOTe line limit before validating cues, preserving existing output on refusal.

- Report readability budget refusals before replacement and preserve the published transcripts and recovery copy.

- Reap the Windows child after `taskkill` fails and preserve the original capture error.

- Charge local command startup and completion to the same elapsed capture deadline.

- Require an owned-child exit notification or registration-time ESRCH when observing local commands with kqueue.

- Cap prepared audio at 512 chunks per episode and reject oversized cached inventories before looking up chunk files.

- Refuse cache and source controls with non-object JSON and chunk manifests with non-array JSON before preparing audio.

- Generate missing Podlove, WebVTT, and plaintext exports from one validated DOTe snapshot per run.

- Reject raw Whisper cue times outside the rounded DOTe millisecond range before caching or reuse.

- Name the raw chunk, not its staging file, when a new backend result is rejected. Malformed backend JSON no longer asks to remove a cached raw chunk that was never written.

- Split dotenv files on LF and CRLF, preserving Unicode separators and bare CR within values.

- Require a positive integer or integer string for the source byte limit.

- Reject unsafe cumulative DOTe offsets before reading the affected chunk, including silent chunks.

- Reuse validated DOTe cue times and round the offset once per chunk during combination.

- Reject invalid stdout and stderr capture limits before launching local commands.

- Normalize only the first audio stream in container order when creating an episode MP3.

- Reject DOTe cue times beyond the safe JSON integer range before publishing caches or exports.

- Reuse validated DOTe cue times when rendering Podlove JSON, preserving export bytes.

- Reuse validated DOTe cue times when rendering WebVTT, preserving export bytes.

- Refuse an empty DOTe chunk inventory before replacing the combined transcript. A valid silent chunk remains supported.

- Preserve transcript copy refusals when closing the source descriptor also fails.

- Reject unpaired surrogates in optional top-level Whisper text before caching or reuse.

- Derive transcription and restore receipts from the published output suffix-to-label mapping.

- Require stable, regular UTF-8 raw Whisper and DOTe files within 64 MiB before parsing.

- Require HTTP 200 without Content-Range for remote transcript results before caching.

- Send exactly one identity Accept-Encoding value on remote transcription requests, regardless of caller header casing.

- Preserve transcript copy failures when closing staged output also fails and report the close failure separately.
- Close staged text and binary transcript descriptors when stream construction fails.
- Reject negative whisper-cli seek offsets before publishing native or converted transcripts.
- Rebuild cached whisper-cpp WAVs whose path no longer names the inspected file after validation.
- Recheck the short-audio chunk link during recovery fingerprinting and refuse redirected links before publication.
- Hash the short-audio link target once per recovery pass while preserving both manifest entries and their digest.
- Check cached chunk durations before transcription and reuse valid probes for unchanged newly prepared audio.
- Rebuild chunk caches containing empty files and refuse to publish new chunks with empty audio or zero duration.
- Require integer whisper-cli seek offsets before publishing converted segments.
- Handle excessively nested Groq 429 bodies as rate limits without a usable wait, preserving prior transcripts.
- Accept a leading UTF-8 BOM in dotenv files so the first setting is read.
- Reject duplicate supported keys in a dotenv file before applying any of its settings.
- Reuse admitted transcript inventories during settings replacement so duplicate scans cannot
  exhaust the entry budget after updating recovery. Refuse inventory changes detected during backup.
- Report directory sync failures after an atomic rename as uncertain durability for
  the already visible replacement.
- Use short staging names that preserve media extensions and allow publication near
  the filesystem filename limit.
- Validate staged whisper-cli JSON before publishing it, preserving any prior intermediate on failure.
- Check WAV headers and frames against the same opened regular file and reject changes during validation.
- Stream sanitized WebVTT cues into a private stage before publishing the UTF-8 export.
- Stream plaintext transcript entries into a private stage before publishing the UTF-8 export.
- Reject transcript sources that change during streamed copies, preserving the previous
  destination and discarding the staged bytes.
- Validate single-chunk DOTe from a byte-limited snapshot and publish exactly the validated bytes.
- Reject unpaired surrogates in DOTe cue text and speaker designations before combining or exporting.
- Reject unpaired surrogates in backend and cached raw Whisper segment text before writing raw
  caches or DOTe, so the error names the raw chunk.
- Render NUL in WebVTT cue text as the Unicode replacement character.

### Development

- Tests that raced a child process against a real timeout, or slept to see whether a process had been
  killed, now react to observed events. The suite is faster and more reliable on a busy machine.

- Divide the transcription run into modules with one responsibility each. `docs/architecture.md` describes them and the rules for changes. Commands, files and existing caches are unaffected.

### Security

- Update the locked urllib3 to 2.8.1. Lock-only change: only development checkouts and the optional
  `mlx` extra use urllib3. `uv tool upgrade podcast-transcript` updates the dependencies of an
  installed tool.

0.2.0 - 2026-11-17
==================

0.1.7 was published to PyPI on 2026-04-30 from commit `0ee3cf6` (the Voxhelm backend) without a
git tag; everything below landed after it. This release raises the minor version because cache
directories change (see the upgrade note under Fixes) and several steps now fail closed.

### Features

- Add local `transcribe --restore-last-success <source>` recovery under the episode lock, with
  backup integrity/schema and audio-marker checks, exact-byte publication and metadata last.
  Recovery needs no available backend or source audio and keeps its backup on failure.

### Fixes

- Render nonblank WebVTT cues with at least a one-millisecond span when timestamp rounding
  collapses their duration; omit blank cues while preserving raw and DOTe timing evidence.

- Require nonempty HTTP 200 source downloads without Content-Range before caching or audio
  preparation; refuse unsolicited partial/no-content responses and preserve prior source bytes.

- Anchor local model directory traversal and artifact opens to no-follow directory descriptors;
  recheck root/component identities before accepting a fingerprint so queued-directory or root
  exchanges cannot redirect hashing or publish a cache identity/inference result.

- Bound transcript inventories before sorting and share directory-entry, aggregate byte and
  elapsed budgets across backup, integrity hashing and promotion/restore copies. Refuse growing
  streams without publishing partial files; preserve current/prior recovery on backup failure.

- Reject control/dotenv files changed during a read using descriptor generation, consumed
  length and named identity checks, preserving prior transcripts and recovery evidence.

- Bound full resampled MP3s below 2 GiB using ffmpeg output limits, supervised file-growth
  checks and final byte enforcement; refuse successful-but-truncated output and preserve
  previous prepared/published generations on failure.
- Bound cache names by UTF-8 bytes with room for all generated suffixes, locks and atomic
  temporary filenames, retaining short keys and full-source hash disambiguation.

- Bind ordinary raw/derived transcript reuse to per-chunk SHA-256 byte provenance;
  refuse altered prepared MP3s without retiring previous completed outputs, check newly
  inferred chunks before publication, and safely rebuild legacy metadata once.
- Reserve source names for chunk controls, MP3/WAV chunks, raw/DOTe JSON and native
  intermediates case-insensitively, checked against the byte-shortened stored name so a
  long source cannot collide with the resampled MP3; preflight distinct storage roles
  before preparation or transcript invalidation.

- Bind version 2 recovery provenance to streamed resampled/chunk MP3 and cached WAV byte digests,
  with shared byte/time limits and a final audio recheck. Refuse legacy backups lacking byte evidence;
  keep them for manual recovery and never perform inference during restore. Settings replacements
  hash prepared audio before inference and refuse promotion if it changed during transcription.

- Snapshot admitted recovery files into owned staging and verify the copied bytes against the
  recovery digest before schemas/publication, refusing exchanged files without retiring current metadata.

- Bound combined episodes to 250,000 lines and 64 MiB serialized DOTe JSON during assembly,
  retaining previous outputs on refusal and avoiding a second episode-sized serialization string.

- Reject duplicate members at every depth in successful Groq/Voxhelm JSON before schema
  validation or publication, with backend-specific errors that omit response bodies.

- Reclaim only abandoned replacement/backup stages with admitted episode/name/inode ownership
  manifests; bind cleanup to opened directory descriptors and retain ambiguous legacy directories.
- Reject decreasing segment starts in backend/raw/DOTe caches and combined chunks before
  publication, preserving equal starts, overlaps and original text/speaker order.

- Stream generation readability scans, backup and promotion in bounded 1 MiB blocks, preserving
  exact bytes, destination permissions, durable ordering and previous files on copy failure.

- Admit cache/source/chunk controls through a shared nonblocking 64 KiB regular-file reader;
  refuse malformed, deep, oversized or unreadable documents before generation retirement, keeping
  missing-marker recovery distinct and errors free of control values.
- Retire remaining POSIX command-group descendants before accepting any leader exit, including
  successful leaders whose children redirected their pipes; keep the leader unreaped until cleanup.

- Admit only documented options and API keys from dotenv, ignore unknown names and consistently
  prefer environment values, including Groq credentials. Keep directory selection environment-only.
- Read dotenv through a nonblocking regular-file descriptor with a 64 KiB budget and UTF-8 decoding
  before applying settings; reject unsafe input without exposing credentials or partial assignment.

- Share model-tree byte, elapsed and entry-count budgets across enumeration and every artifact read;
  retain existing directory fingerprints for admitted models.
- Reject duplicate JSON members in transcript and cache-control documents at every depth without
  exposing transcript values; refuse ambiguous markers before retiring existing generations.

- Validate every combined chunk duration before reading chunks or staging output, including
  single-chunk copies. Reject booleans, negative/nonfinite and overflowing seconds; preserve zero.
- Sum decimal chunk durations exactly and round cumulative offsets to nearest milliseconds,
  ties to even, matching raw cue conversion without per-chunk rounding drift.
- Hash local model artifacts through one inspected nonblocking, no-follow regular-file descriptor,
  with shared 64 GiB and one-hour per-identity budgets. Refuse model symlinks and special files
  before inference; count growth and preserve prior caches on admission failure.
- Stage replacement backend/model/language/prompt transcripts and all exports before changing a
  completed generation. Failed replacement leaves the old generation current; successful promotion
  retains a durable `.previous-transcripts` recovery copy and publishes new metadata last.
  Interrupted promotion keeps that recovery copy and rebuilds without reusing mixed results.
  Recovery and promotion copy bytes exactly; an unreadable published generation is replaced in
  place instead of blocking every run, and staging left by a killed run is removed under the lock.

- Run MLX inference in an owned worker process bounded by `TRANSCRIPT_LOCAL_TRANSCRIPTION_TIMEOUT`;
  kill and reap stalled workers, release the episode lock, keep previous transcripts, admit the
  result with the bounded native reader and keep prompts out of the process list.

- Stage each newly inferred local-model chunk and publish it only after rechecking the model
  identity recorded for the cache, so chunks from a replaced model are never reused; interrupted
  runs with an unchanged model still resume and prepared audio is retained.

- Admit native whisper-cli JSON through a bounded (64 MiB) nonblocking regular-file reader before
  parsing; normalize excessive nesting, drop only the refused intermediate and keep prior transcripts.
- Request identity encoding for Groq/Voxhelm responses and refuse compressed bodies before decoding,
  so decompression cannot allocate beyond the 32 MiB response limit.

- Admit local sources through a nonblocking regular-file descriptor with the source byte/time budgets,
  preserving completed caches on admission failure.
- Sync staged artifact data and containing directories before completion markers, including durable
  marker retirement and explicit symlink handling; document filesystem power-loss guarantees.

- Drain native command stderr to a bounded memory tail with explicit truncation, avoiding disk spools.
- Validate cached and newly converted WAV samples and shape before native inference; rebuild corrupt
  intermediates while preserving source audio and previous transcripts on conversion failure.

- Bind local model transcript caches to model file/directory bytes; retain prepared audio on changes.
- Create new cache directories owner-only and stage outputs privately with new files owner-only,
  retaining existing destination permissions. Omit prompt-bearing cache metadata from progress logs.

- Bound ffprobe stdout/stderr capture during execution; kill and reap overflowing probes.
- Validate native whisper-cpp timestamp syntax and schema before publishing converted transcripts.

- Bound Groq rate-limit waits to a finite cumulative request-sized budget and use monotonic time.
- Keep remote status, rate-limit, transport and timeout diagnostics free of remote bodies and messages.

- Reject nonpositive `--processors` before backend/audio work; enforce positive integers in
  the public whisper-cpp constructor while preserving the default of four and exact forwarding.
- Request identity HTTP encoding for source audio and reject compressed responses before decoding,
  preserving prior targets and cleaning partial downloads on rejection.
- Apply the configured remote request budget to elapsed upload, computation and response transfer
  time; cancel trickle responses, close transports and preserve previous transcripts on expiry.
- Stage changed local-source audio through copying, resampling and chunk validation before
  retiring the previous generation. Failed preparation keeps completed files recoverable with
  no current-source marker; retry never returns stale transcripts for changed bytes.

- Validate Whisper result envelopes, segment text and finite, nonnegative ordered times before
  caching backend results or reusing raw chunks. Accept silence and zero-length cues; preserve
  millisecond rounding and report cached filenames and bounded segment positions without transcript text.
- Validate cached DOTe timecodes with one strict parser across combination and all exports,
  including single-chunk copies. Reject component overflow, suffix junk and reversed cues while
  preserving multi-day hours and previous outputs; document invalid-cache recovery.

- Validate Voxhelm HTTP(S) API prefixes before uploads and use the same prefix for requests and
  cache identity; reject credentials, query strings and fragments while preserving custom paths.
- Stream Groq/Voxhelm responses with a 32 MiB decoded-byte limit and omit remote bodies
  from failure diagnostics; close responses and preserve previous transcripts on failure.
- Omit source URL credentials, queries and fragments from progress and request-error diagnostics,
  including redirected failures, while retaining original request/cache identity.

- Cover successful CLI dispatch for all four backend factories, including the default local backend,
  processor/settings forwarding, output paths and pipeline error exits, using synthetic fixtures.
- Align README installation and usage examples with the installed `transcribe` executable.
  Help now describes local audio paths and HTTP(S) input; document credentials per backend and
  distinguish persistent tool installation from one-shot `uvx` execution.

- Derive stream-copy chunk duration from both size and duration limits, validate every new chunk
  before publication, and rebuild cached oversized chunks. Fail clearly rather than upload a
  chunk above 25 MiB or 7,200 seconds.
- Bound ffmpeg commands to one hour (`TRANSCRIPT_MEDIA_TIMEOUT`) and whisper-cli to six hours
  (`TRANSCRIPT_LOCAL_TRANSCRIPTION_TIMEOUT`), configurable in the environment or `.env`.
  Kill owned command trees and reap the direct process on timeout/interruption; retain previous
  final files and remove partial outputs. Bound stderr diagnostics and replace invalid bytes.

- Include MLX `word_timestamps` in transcript cache identity; older MLX caches rebuild once,
  retaining prepared audio. Serialize the full pipeline with a per-episode OS file lock;
  competing runs fail with a busy/retry message and unrelated episodes remain concurrent.

- Bound source HTTP(S) downloads by decoded bytes (`TRANSCRIPT_SOURCE_MAX_BYTES`, default 2 GiB)
  and monotonic elapsed time (`TRANSCRIPT_SOURCE_TOTAL_TIMEOUT`, default one hour), in addition
  to per-operation timeouts. Reject oversized headers and streams, close failed responses and
  clean up partial files while preserving existing targets; both budgets support environment
  and `.env` overrides.

- Limit ffprobe to 60 seconds, reap timed-out processes and report bounded diagnostics. Reject
  malformed, negative and nonfinite durations before invoking a backend or replacing combined
  outputs; validate new split chunks before publishing preparation completion markers. Replace
  invalid stderr bytes in bounded diagnostics.

- Include Voxhelm's normalized service identity in transcript cache metadata, excluding URL
  credentials, query strings, fragments and API keys. Root and `/v1` aliases reuse transcripts;
  switching services invalidates them. Existing Voxhelm transcripts rebuild once; audio is kept.

- Make short-audio chunk symlinks relative to their parent, supporting relative cache roots
  (resolved from the command working directory), including paths with spaces.

- Validate cached chunk manifests as ordered, consecutive generated MP3 basenames, rejecting
  duplicates, external paths and unexpected symlinks. Invalid manifests rebuild chunks and
  transcripts while preserving downloaded and resampled audio; interrupted invalid-cache cleanup
  is retried before regenerating chunks.

- Update the locked certifi CA bundle to 2026.10.19 for the eMudhra/emSign CA compromise
  ([GHSA-6q48-6c7w-9gw2](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)).
  Lock-only change: checkout environments get it with `uv sync --frozen`. `uv tool install` does
  not read this lock; upgrade an installed tool with `uv tool upgrade podcast-transcript` and
  confirm its certifi is 2026.10.19 or later.

- Escape literal WebVTT cue text and normalize line endings and blank lines so transcript markup
  and literal arrows remain readable without terminating cues. Delete existing cached `.webvtt`
  files and rerun with the same settings to regenerate them without retranscribing.

- Derive safe download filenames from HTTP(S) URL paths, excluding signed queries and fragments
  while retaining full URL hashing and generated-chunk collision protection. URL names needing
  sanitization change their readable cache-directory stem and rebuild once; old directories stay
  untouched and may be removed after copying any needed outputs.

- Invalidate local audio and transcript caches when source bytes change at the same path; record
  the content fingerprint only after successful preparation. Local sources must remain available
  for verification; missing originals raise a clear error asking users to restore the file.

- The Groq and Voxhelm backends no longer wait forever for a server that never answers. Requests use a
  10 s connect, 300 s write and 10 s pool timeout, and a read timeout set by the new
  `TRANSCRIPT_HTTP_READ_TIMEOUT` setting (seconds, default 1800). A timeout raises a `RuntimeError` naming
  the backend. Groq rate-limit (429) retries stop after 10 attempts with a `RuntimeError`
  suggesting a later retry.
- Make every pipeline step fail closed so a failed step is never cached as a success:
  - Downloads follow redirects, raise on HTTP errors and stream to a temporary file that is only
    renamed into place after the download completed.
  - ffmpeg (resample, chunk split, WAV conversion) and `whisper-cli` check exit status, write to
    temporary outputs that are renamed into place on success, and include the tool's stderr in the error.
  - The chunk split records the complete chunk set in `chunks/chunks.json` after all chunks are in
    place. Chunk directories without this manifest (interrupted splits) are split again once; existing
    per-chunk transcripts are kept.
  - Input files named like generated chunks (`chunk_000.mp3`) are cached as `episode_chunk_000.mp3` so
    the chunk step can no longer overwrite the source audio.
  - The Groq backend raises on non-429 HTTP errors and on rate-limit responses without a usable wait
    time instead of returning without a transcript. Fractional and millisecond rate-limit waits
    (for example `2.5s` or `480ms`) are now parsed correctly.
  - Transcript, DOTe, Podlove, WebVTT and plain-text outputs are written atomically.
- Offset multi-chunk transcripts by each chunk's `ffprobe` audio duration instead of the end of its last
  speech line, which shifted timestamps early for episodes longer than 2 hours.
- Key each episode's cache directory by its readable name plus a short hash of the full URL or absolute
  file path (for example `audio-3f2a9c41d0b7`). Before, the directory was named after the file name up to
  the first `.`, so `.../123/audio.mp3` and `.../124/audio.mp3` (or `ep1.final.mp3` and `ep1.draft.mp3`)
  shared one cache and the second run silently returned the first episode's transcript.
  **Upgrade note:** existing cache directories (without the hash suffix) are not migrated, because the
  URL that produced them is unknown. They are left untouched and no longer used; the first run per
  episode after upgrading downloads and transcribes again. Delete the old directories once (see
  "Troubleshooting" in the README).
- Record the backend, model, language and prompt in a `cache.json` per episode. When they differ from
  the cached run (for example after switching `--backend`), the chunk transcripts and combined outputs
  are discarded and transcribed again instead of silently reusing the old backend's output.
- Parse `.env` lines on the first `=` only, so values containing `=` (for example base64 tokens) are
  no longer silently dropped. Blank lines, `#` comment lines and an optional `export ` prefix are
  handled, and one pair of matching surrounding quotes is stripped.
- Cache directories poisoned by earlier versions (for example a saved redirect or error page instead of the
  episode, or multi-chunk transcripts with drifting timestamps) are not repaired; with the hashed cache
  directories above they are simply no longer used. Delete them once; see "Troubleshooting" in the README.

### Development

- Add a GitHub Actions CI workflow that runs `just check` (pre-commit, mypy, pytest) on pushes and pull
  requests, with SHA-pinned actions, read-only permissions and no secrets.
- Keep the declared Python 3.10 support tested: the chunk-splitting tests no longer mock `Path.stat`
  (which broke `Path.exists()` on Python 3.10/3.11), and CI additionally runs the test suite on
  Python 3.10 via `just test-oldest-python`.

### Security

- Refresh vulnerable locked dependencies flagged by `pip-audit`: anyio 4.14.2, click 8.3.3, filelock 3.20.3, fsspec 2026.6.0, idna 3.15, pygments 2.20.0, pytest 9.0.3, requests 2.33.0, torch 2.13.0, urllib3 2.8.0 and virtualenv 20.36.1.

### Documentation

- Add a README troubleshooting note for cache directories left behind by older versions.
- Document the hashed cache directory names, `cache.json` invalidation and `.env` syntax in the README.

0.1.7 - 2026-04-30
==================

### Features

- Add a `voxhelm` backend for remote transcription via Voxhelm's OpenAI-compatible API.

### Documentation

- Document `VOXHELM_API_BASE` / `VOXHELM_API_KEY` configuration and `--backend voxhelm` usage.

0.1.6 - 2026-02-26
==================

### Fixes

- Fix uv build wheel contents.

### Documentation

- Add uvx --python MLX example.

0.1.5 - 2025-12-18
==================

### Features

- #13 Add parameter for number of processes to whisper-cpp backand.

### Fixes

- Make the `mlx` extra installable only on macOS/Apple Silicon.
- Improve MLX missing-deps CLI guidance (includes `uv sync` / `uv sync --extra mlx`).

### Documentation

- Update development setup instructions to use `uv sync`.
0.1.4 - 2025-01-12
==================

### Fixes

- Fix the wheel build.

0.1.3 - 2025-01-12
==================

### Features

- #13 Add support for whisper-cpp as a local transcription option (new default).

0.1.2 - 2025-01-11
==================

### Features

- #5 Support for plain text format output.
- #8 Retry logic for failed transcription requests when rate limited.
- #7 Copy DOTe transcript JSON instead of creating a symlink.
- #9 Local transcriptions using the MLX-Api
- #10 Transcribe also from files not just from URLs and do not require MP3 format but convert automatically.
- #11 Added coverage reporting.

0.1.1 - 2024-11-23
==================

### Fixes

- Split the audio into chunks if it exceeds the duration limit (7200 seconds).
- Fixed the order in which the chunks are transcribed.
- Exit with status code 0 if the transcription was successful, 1 otherwise.

### Features

- Show generated transcript files in the output.
- Make the model, prompt, and language configurable via environment variables / .env file.

### Documentation

- Added a roadmap section to the README.

0.1.0 - 2024-11-17
==================

### Initial Release

It works for single track mp3 file urls.
