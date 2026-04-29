"""Persist a session: original audio (WAV), JSONL transcript, SQLite log."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from audio_ingest import AudioWindow
from config import StorageConfig
from translator import TranslatedSegment


_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT    NOT NULL,
    speaker         TEXT    NOT NULL,
    start_seconds   REAL    NOT NULL,
    end_seconds     REAL    NOT NULL,
    source_language TEXT,
    target_language TEXT    NOT NULL,
    original_text   TEXT    NOT NULL,
    translation     TEXT    NOT NULL,
    created_at      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id);
CREATE INDEX IF NOT EXISTS idx_segments_speaker ON segments(session_id, speaker);
"""


class SessionRecorder:
    def __init__(self, cfg: StorageConfig, sample_rate: int) -> None:
        self.cfg = cfg
        self.session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = cfg.base_dir / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate

        self._wav = wave.open(str(self.dir / cfg.audio_filename), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(sample_rate)
        self._wav_lock = threading.Lock()
        self._last_wav_end = 0.0  # absolute seconds already written

        self._jsonl = (self.dir / cfg.transcript_filename).open(
            "a", encoding="utf-8"
        )
        self._jsonl_lock = threading.Lock()

        self._db = sqlite3.connect(self.dir / cfg.db_filename, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._db.commit()
        self._db_lock = threading.Lock()

    # -- audio --
    def write_audio(self, window: AudioWindow) -> None:
        """Append the non-overlapping portion of a window to the WAV file."""
        with self._wav_lock:
            new_start = max(window.start_time, self._last_wav_end)
            offset = int((new_start - window.start_time) * window.sample_rate)
            if offset >= window.samples.shape[0]:
                return
            slice_ = window.samples[offset:]
            self._wav.writeframes((slice_ * 32767).astype(np.int16).tobytes())
            self._last_wav_end = window.end_time

    def write_pcm16(self, pcm_bytes: bytes) -> None:
        """Append raw 16-bit little-endian mono PCM to the WAV file.

        Used by `--mode live`, where Gemini's mic capture skips the windowed
        AudioWindow path and we just want every frame on disk.
        """
        if not pcm_bytes:
            return
        with self._wav_lock:
            self._wav.writeframes(pcm_bytes)

    # -- transcript / translation --
    def write_segment(self, seg: TranslatedSegment) -> None:
        record = {
            "session_id": self.session_id,
            "speaker": seg.speaker,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "source_language": seg.source_language,
            "target_language": seg.target_language,
            "original": seg.original,
            "translation": seg.translation,
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        with self._jsonl_lock:
            self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._jsonl.flush()
        with self._db_lock:
            self._db.execute(
                """INSERT INTO segments
                   (session_id, speaker, start_seconds, end_seconds,
                    source_language, target_language, original_text,
                    translation, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id, seg.speaker, seg.start, seg.end,
                    seg.source_language, seg.target_language,
                    seg.original, seg.translation, record["ts"],
                ),
            )
            self._db.commit()

    async def write_segment_async(self, seg: TranslatedSegment) -> None:
        await asyncio.to_thread(self.write_segment, seg)

    def close(self) -> None:
        with self._wav_lock:
            self._wav.close()
        with self._jsonl_lock:
            self._jsonl.close()
        with self._db_lock:
            self._db.close()

    @property
    def session_dir(self) -> Path:
        return self.dir
