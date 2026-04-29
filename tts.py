"""Text-to-speech for translated segments using edge-tts.

This is the fallback output path; the primary speech-to-speech path is in
`live_gemini.py`. We expose a tiny in-memory queue so the orchestrator can
fire-and-forget translations and an audio player drains them serially -- this
prevents two voices from talking over each other when speakers overlap.
"""
from __future__ import annotations

import asyncio
import io
import wave

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf

from config import TTSConfig
from translator import TranslatedSegment


class TTSPlayer:
    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._q: asyncio.Queue[TranslatedSegment | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def voice_for(self, language: str) -> str:
        return self.cfg.voice_map.get(language, "en-US-AriaNeural")

    async def synthesize(self, text: str, language: str) -> tuple[np.ndarray, int]:
        voice = self.voice_for(language)
        communicate = edge_tts.Communicate(text=text, voice=voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        buf.seek(0)
        # edge-tts returns MP3; soundfile decodes via libsndfile.
        audio, sr = sf.read(buf, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr

    async def _drain(self) -> None:
        while True:
            item = await self._q.get()
            if item is None:
                return
            if not item.translation.strip():
                continue
            try:
                audio, sr = await self.synthesize(
                    item.translation, item.target_language
                )
                # sd.play is non-blocking; we wait so segments don't overlap.
                sd.play(audio, sr)
                sd.wait()
            except Exception as exc:  # noqa: BLE001
                print(f"[tts] {item.speaker}: {exc}")

    async def start(self) -> None:
        if self.cfg.enabled and self._task is None:
            self._task = asyncio.create_task(self._drain())

    async def stop(self) -> None:
        if self._task is not None:
            await self._q.put(None)
            await self._task
            self._task = None

    async def speak(self, seg: TranslatedSegment) -> None:
        if self.cfg.enabled:
            await self._q.put(seg)

    async def render_to_wav(
        self, seg: TranslatedSegment, path: str
    ) -> None:
        """Persist the spoken translation alongside the transcript."""
        if not seg.translation.strip():
            return
        audio, sr = await self.synthesize(seg.translation, seg.target_language)
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes((audio * 32767).astype(np.int16).tobytes())
