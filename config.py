"""Central configuration loaded from environment + sane defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    channels: int = 1
    dtype: str = "int16"
    block_ms: int = 50                  # mic callback block size
    window_seconds: float = 8.0         # diarization window
    window_overlap_seconds: float = 1.0 # carry-over to bridge boundaries
    silence_rms: float = 200.0          # below this we treat the window as silence


@dataclass(frozen=True)
class WhisperConfig:
    model_size: str = "small"           # tiny|base|small|medium|large-v3
    device: str = "auto"                # auto|cpu|cuda
    compute_type: str = "auto"          # auto|int8|float16|float32
    beam_size: int = 1
    vad_filter: bool = True
    language: str | None = None         # None = autodetect


@dataclass(frozen=True)
class DiarizationConfig:
    pipeline: str = "pyannote/speaker-diarization-3.1"
    min_speakers: int | None = None
    max_speakers: int | None = 4


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str = field(default_factory=lambda: os.environ.get("GOOGLE_API_KEY", ""))
    # Text translation model -- the non-live Gemini 3 Flash Preview.
    # See https://ai.google.dev/gemini-api/docs/models
    text_model: str = "gemini-3-flash-preview"
    # Live (audio-to-audio) model.
    # See https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview
    live_model: str = "gemini-3.1-flash-live-preview"
    target_language: str = "Spanish"
    # Live API I/O sample rates (input mono PCM 16-bit LE)
    live_input_rate: int = 16_000
    live_output_rate: int = 24_000
    # Audio-only session ceiling per the Live API capabilities guide; we log
    # when we approach it so the operator can plan a reconnect.
    live_session_seconds: int = 15 * 60


@dataclass(frozen=True)
class TTSConfig:
    enabled: bool = True
    # edge-tts voices -- pick by target language
    voice_map: dict[str, str] = field(
        default_factory=lambda: {
            "Spanish":   "es-ES-AlvaroNeural",
            "French":    "fr-FR-HenriNeural",
            "German":    "de-DE-KatjaNeural",
            "Italian":   "it-IT-DiegoNeural",
            "Japanese":  "ja-JP-NanamiNeural",
            "Mandarin":  "zh-CN-XiaoxiaoNeural",
            "Portuguese":"pt-BR-AntonioNeural",
            "English":   "en-US-AriaNeural",
        }
    )


@dataclass(frozen=True)
class StorageConfig:
    base_dir: Path = field(default_factory=lambda: Path("sessions"))
    db_filename: str = "session.sqlite"
    transcript_filename: str = "transcript.jsonl"
    audio_filename: str = "session.wav"


@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    hf_token: str = field(default_factory=lambda: os.environ.get("HF_TOKEN", ""))


CONFIG = AppConfig()
