# Architecture

How the code in `src/podcast_transcript/` is divided, which rules a change must
keep, and the record of the last larger refactoring.

## Rules that must survive every change

- The published files of an episode (`cache.json`, `source.json`,
  `chunks/chunks.json`, chunk transcripts, exports, `.previous-transcripts`) and
  unfinished `.replacement-*` stages of earlier versions stay readable.
- `cache.json` names the settings and audio that the chunk transcripts belong to. A
  first run writes it before inference, so that finished chunks can be resumed. When
  a finished generation is published over another one, and when one is restored, it is
  removed first and written last: files without it are not reused.
- Only `transcribe`, `restore_last_success`, `settings` and `Settings` of the
  package, and the three commands, are entry points. Other modules are internal,
  but the public functions of `single_track` stay importable from there.

## Modules

| Module | Responsibility |
| --- | --- |
| `__init__` | `transcribe` command: options, backend selection, output, signals |
| `inspection` | `--show-cache` and `--show-config`, without writing anything |
| `config`, `runtime` | Settings from environment and `.env` |
| `episode_paths` | Cache key and file names of an episode |
| `audio` | Download, resample and split the source; cache of the prepared audio |
| `backends`, `_mlx_worker` | whisper-cpp, MLX, Groq and Voxhelm |
| `model_identity` | Fingerprint of a local model file or directory |
| `dote_assembly` | Whisper chunks to DOTe chunks to the episode's DOTe |
| `prepared_audio` | Digests that bind transcripts and recovery copies to the audio |
| `staging` | Private `.replacement-*` and `.backup-*` directories: ownership, resumption, removal |
| `generations` | Published transcripts of an episode: inventory, backup, publication, restore |
| `single_track` | One transcription run: settings in `cache.json`, episode lock, chunk results |
| `transcript_validation` | Admission rules for Whisper and DOTe data |
| `dote_export` | Export formats and the `dote-*` commands |
| `commands` | Run ffmpeg, ffprobe, whisper-cli and the MLX worker with limits; stop their process group |
| `safe_io`, `directories` | Durable file publication and bounded copies |
| `input_admission`, `json_input` | Bounded reads of regular files and strict JSON |

## Refactoring (December 2026)

`single_track.py` (1391 lines) was changed in 62 of the last 150 commits that
touched the package. It held five concerns that change for different reasons.
Behaviour, file formats and commands stayed as they were. Order: the parts with
the clearest boundary and the most duplicated logic first. All four steps are done.

1. **Local model fingerprint** (`model_identity`). Its limits lived in `audio`,
   the directory walk in `single_track`, and reading a file was a second mode of
   the source audio copy, selected by flags.
2. **DOTe assembly.** Converting Whisper chunks and combining them needs neither
   the cache nor a backend and can be read and tested alone.
3. **Published generations.** Inventory, stage ownership, backup, restore and
   publication belong together. The run itself should only decide which of them
   to use. The hashing of prepared audio existed twice with the same limits.
4. **Owned commands** (`commands`). `safe_io` mixed file publication with running
   ffmpeg and whisper-cli, in one function of 250 lines.

Left alone on purpose:

- `Audio` in `audio` still prepares the audio and knows which transcripts to retire
  when the audio changes. Both happen in one durable sequence, so a split would only
  spread that sequence over two places.
- `download` and `backends.remote_response` look alike, but one streams a source to a
  file and the other bounds a whole request including the server's computing time.
  Sharing code would couple their different limits and messages.
