# translatorgem

Diarized voice-to-voice translator. A microphone is captured continuously,
speakers are separated and transcribed, each utterance is translated by
Gemini, and the result is spoken back through the speakers. The full session
— raw audio, per-speaker transcripts, and translations — is saved to disk for
review.

There are two interchangeable output paths:

- **Diarized pipeline** (default): mic → faster-whisper + pyannote.audio →
  Gemini text translation → edge-tts. Best when you need stable
  `Speaker A` / `Speaker B` labels and a structured transcript.
- **Live speech-to-speech**: mic → Gemini Live (`gemini-3.1-flash-live-preview`)
  → speakers. Lowest latency. The Live API's own input/output transcription
  is persisted instead of running diarization in parallel.

## Architecture

```
                     ┌────────────────────┐
 mic ── sounddevice ─┤  audio_ingest      │── AudioWindow (8s, 1s overlap)
                     └─────────┬──────────┘
                               │
                ┌──────────────┴───────────────┐
                ▼                              ▼
   ┌────────────────────────┐       ┌────────────────────────┐
   │  diarization.py        │       │  live_gemini.py        │
   │  pyannote 3.1 + faster │       │  Gemini Live S2S over  │
   │  whisper, embedding-   │       │  websocket; 16 kHz in, │
   │  based stable Speaker  │       │  24 kHz audio out      │
   │  A/B labels            │       │                        │
   └─────────┬──────────────┘       └────────────────────────┘
             │ SpeakerSegment
             ▼
   ┌────────────────────────┐
   │  translator.py         │
   │  google-genai async    │
   │  text translation      │
   └─────────┬──────────────┘
             │ TranslatedSegment
             ▼
   ┌────────────────────────┐       ┌────────────────────────┐
   │  tts.py (edge-tts)     │       │  recorder.py           │
   │  serial playback queue │       │  WAV + JSONL + SQLite  │
   └────────────────────────┘       └────────────────────────┘
```

## Setup

System prerequisites: Python 3.10+, a working microphone, and PortAudio
(`apt install libportaudio2` on Debian/Ubuntu, `brew install portaudio` on
macOS). A CUDA GPU is strongly recommended for real-time diarization; on CPU
you will fall behind the audio with anything larger than `whisper tiny`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env:
#   GOOGLE_API_KEY -- from https://aistudio.google.com/apikey
#   HF_TOKEN       -- from https://huggingface.co/settings/tokens
```

Before the first run, accept the model card terms for both
`pyannote/speaker-diarization-3.1` and `pyannote/embedding` on Hugging Face;
otherwise the pipeline downloads will return a 401. The hosted model cards
are at https://hf.co/pyannote/speaker-diarization-3.1 and
https://hf.co/pyannote/embedding.

## Usage

```bash
# Diarized translation into Spanish (default)
python main.py

# A different target language
python main.py --target French

# Larger Whisper, no audible playback (text only)
python main.py --whisper medium --no-tts

# Real-time speech-to-speech via Gemini Live
python main.py --mode live --target Japanese
```

CLI flags:

| Flag | Default | Effect |
|---|---|---|
| `--mode {diarized,live}` | `diarized` | Pick the output pipeline |
| `--target` | `Spanish` | Target language for translation |
| `--whisper` | `small` | faster-whisper size: `tiny`/`base`/`small`/`medium`/`large-v3` |
| `--no-tts` | off | Disable edge-tts playback (transcripts still recorded) |
| `--max-speakers` | 4 | Upper bound for pyannote.audio |

Press `Ctrl+C` to end the session. Output lands in
`sessions/<UTC-timestamp>/`:

```
sessions/20260429-014532/
├── session.wav        # raw microphone capture
├── transcript.jsonl   # one JSON record per speaker segment
└── session.sqlite     # same data, indexed; query at will
```

Inspect a session:

```bash
sqlite3 sessions/20260429-014532/session.sqlite \
    'select speaker, source_language, original_text, translation
       from segments order by start_seconds;'
```

Or use the bundled `sessions_cli.py` browser, which reads the same SQLite
files and needs no extra dependencies:

```bash
python sessions_cli.py list                       # one row per session
python sessions_cli.py show 20260429              # accepts unique prefixes
python sessions_cli.py search "thank you"        # case-insensitive across all sessions
python sessions_cli.py export 20260429 --format md > out.md
python sessions_cli.py export 20260429 --format srt -o out.srt
python sessions_cli.py stats                      # totals across the archive
```

`export` formats: `md`, `txt`, `srt`, `html`. `--no-color` is honoured, as is
the `NO_COLOR` env var.

## File map

| File | Responsibility |
|---|---|
| `config.py` | Frozen dataclasses (`AudioConfig`, `WhisperConfig`, `DiarizationConfig`, `GeminiConfig`, `TTSConfig`, `StorageConfig`) composed into `AppConfig`. Loads `.env` via python-dotenv. |
| `audio_ingest.py` | `MicrophoneIngest` — sounddevice callback into a thread queue → background aggregator builds 8 s windows with 1 s overlap → `asyncio.Queue[AudioWindow]`. |
| `diarization.py` | `DiarizedTranscriber` runs pyannote `speaker-diarization-3.1` + faster-whisper word-timestamps inside an executor. `SpeakerRegistry` keeps Speaker A/B stable across windows via cosine similarity over `pyannote/embedding`. |
| `translator.py` | `GeminiTranslator` — async google-genai client. System prompt forces translation-only output. `translate_many` runs in parallel via `asyncio.gather`. |
| `tts.py` | `TTSPlayer` — edge-tts synthesis with serial playback queue and per-language voice map. |
| `live_gemini.py` | `GeminiLiveSpeechToSpeech` — opens `client.aio.live.connect()`, streams 16 kHz int16 PCM via `send_realtime_input(audio=Blob(...))`, plays 24 kHz int16 model audio out. Surfaces `input_transcription`, `output_transcription`, and `interrupted`. |
| `recorder.py` | `SessionRecorder` — per-session dir with overlap-aware mono `session.wav`, `transcript.jsonl`, and indexed `session.sqlite`. All writes are thread-safe. |
| `main.py` | asyncio orchestrator + CLI. Wires the modules into either pipeline and handles `SIGINT` for graceful shutdown. |
| `sessions_cli.py` | Read-side CLI for the on-disk archive: `list`, `show`, `search`, `export` (md/txt/srt/html), and `stats`. Uses only the stdlib so it runs without the ASR/TTS deps. |

## Models and limits

- Text translation: `gemini-3-flash-preview` (configurable in
  `GeminiConfig.text_model`).
- Live speech-to-speech: `gemini-3.1-flash-live-preview` (configurable in
  `GeminiConfig.live_model`). Audio-only sessions are capped at 15 minutes
  and the websocket lives ~10 minutes; for longer interpreting jobs you'll
  want session-resumption logic on top of this scaffold.
- Speaker stability threshold (`SpeakerRegistry.threshold = 0.55`) is
  corpus-dependent — tune it once you have real recordings.

## Notes and known limits

- Diarization on 8 s windows is short. If speakers blur together, raise
  `AudioConfig.window_seconds` to 12–15.
- On CPU with `whisper small` you will not keep up with the audio in real
  time. Use a GPU, or drop to `--whisper tiny`.
- `--mode live` uses one microphone — Gemini Live's session captures it,
  and the diarization branch is intentionally not run in this mode.
- `edge-tts` voice map (`TTSConfig.voice_map`) ships with eight common
  languages; add entries to cover anything else you need.

## References

- [Gemini Live API capabilities](https://ai.google.dev/gemini-api/docs/live-api/capabilities)
- [`gemini-3.1-flash-live-preview`](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview)
- [pyannote.audio speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [edge-tts](https://github.com/rany2/edge-tts)
