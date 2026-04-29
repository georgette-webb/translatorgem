"""Continuous microphone capture into overlapping windows.

A `sounddevice.InputStream` callback writes raw PCM blocks into a thread-safe
queue. A background thread aggregates blocks into fixed-length windows
(`window_seconds`) with an `window_overlap_seconds` carry-over so that words
spoken across boundaries are not lost. Finished windows are yielded as numpy
float32 arrays normalized to [-1, 1] -- the format expected by both
faster-whisper and pyannote.audio.
"""
from __future__ import annotations

import asyncio
import queue
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from config import AudioConfig


@dataclass
class AudioWindow:
    """One window of audio ready for diarization/transcription."""
    samples: np.ndarray   # float32 mono, [-1, 1]
    sample_rate: int
    start_time: float     # seconds since session start
    end_time: float


class MicrophoneIngest:
    def __init__(self, cfg: AudioConfig) -> None:
        self.cfg = cfg
        self._block_frames = int(cfg.sample_rate * cfg.block_ms / 1000)
        self._raw_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._windows: asyncio.Queue[AudioWindow] = asyncio.Queue(maxsize=8)
        self._stream: sd.InputStream | None = None
        self._aggregator: threading.Thread | None = None
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._t0: float | None = None

    # -- sounddevice callback runs in a private PortAudio thread --
    def _on_audio(self, indata, frames, time_info, status) -> None:  # noqa: D401
        if status:
            # XRuns are non-fatal; we just keep going.
            print(f"[audio] {status}")
        # Copy: PortAudio reuses the buffer.
        try:
            self._raw_q.put_nowait(indata.copy())
        except queue.Full:
            pass

    def _aggregate(self) -> None:
        sr = self.cfg.sample_rate
        win_frames = int(sr * self.cfg.window_seconds)
        carry_frames = int(sr * self.cfg.window_overlap_seconds)

        buf = np.empty((0, self.cfg.channels), dtype=np.int16)
        sample_idx = 0  # absolute sample count since session start

        while not self._stop.is_set():
            try:
                block = self._raw_q.get(timeout=0.1)
            except queue.Empty:
                continue
            buf = np.concatenate([buf, block], axis=0)

            while len(buf) >= win_frames:
                window = buf[:win_frames]
                start = sample_idx / sr
                end = (sample_idx + win_frames) / sr

                mono = window[:, 0] if window.ndim == 2 else window
                samples = mono.astype(np.float32) / 32768.0

                aw = AudioWindow(samples, sr, start, end)
                if self._loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self._windows.put(aw), self._loop
                    )

                # Slide the window forward, keep `carry_frames` of overlap.
                advance = win_frames - carry_frames
                buf = buf[advance:]
                sample_idx += advance

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stream = sd.InputStream(
            samplerate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            dtype=self.cfg.dtype,
            blocksize=self._block_frames,
            callback=self._on_audio,
        )
        self._stream.start()
        self._aggregator = threading.Thread(target=self._aggregate, daemon=True)
        self._aggregator.start()

    async def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        if self._aggregator is not None:
            self._aggregator.join(timeout=2.0)

    async def windows(self):
        """Async iterator over completed audio windows."""
        while not self._stop.is_set():
            yield await self._windows.get()
