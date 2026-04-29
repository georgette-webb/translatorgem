"""Direct speech-to-speech translation via the Gemini Live API.

This is the alternative output path: instead of running diarization+ASR ->
text translation -> TTS, we open a Live session and stream microphone PCM in
while playing translated audio out. Diarization still runs in parallel for the
on-disk transcript -- the Live session just handles the audible loop.

Audio in:  16 kHz mono 16-bit little-endian PCM, sent as inline blobs.
Audio out: 24 kHz mono 16-bit little-endian PCM frames from the model.
"""
from __future__ import annotations

import asyncio
import queue
import threading

import numpy as np
import sounddevice as sd
from google import genai
from google.genai import types

from config import GeminiConfig


class GeminiLiveSpeechToSpeech:
    def __init__(self, cfg: GeminiConfig) -> None:
        if not cfg.api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        self.cfg = cfg
        self.client = genai.Client(
            api_key=cfg.api_key,
            http_options={"api_version": "v1beta"},
        )
        self._stop = threading.Event()
        # _send_q is filled by the mic callback (via call_soon_threadsafe) and
        # drained by _send_loop -- both touch points run in the event loop, so
        # asyncio.Queue is correct here.
        self._send_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
        # _play_q crosses threads: producer is _recv_loop (event loop), consumer
        # is _on_spk (PortAudio callback thread). Use the thread-safe stdlib
        # queue so neither side has to marshal through call_soon_threadsafe.
        self._play_q: queue.Queue[bytes] = queue.Queue(maxsize=64)
        self._mic: sd.InputStream | None = None
        self._spk: sd.OutputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- audio device callbacks (PortAudio threads) --
    def _on_mic(self, indata, frames, time_info, status) -> None:  # noqa: D401
        if status:
            print(f"[live-mic] {status}")
        if self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(
                    self._send_q.put_nowait, bytes(indata)
                )
            except (asyncio.QueueFull, RuntimeError):
                pass

    def _on_spk(self, outdata, frames, time_info, status) -> None:  # noqa: D401
        if status:
            print(f"[live-spk] {status}")
        need = frames * 2  # int16 mono
        chunk = b""
        while len(chunk) < need:
            try:
                chunk += self._play_q.get_nowait()
            except queue.Empty:
                break
        if len(chunk) < need:
            chunk += b"\x00" * (need - len(chunk))
        outdata[:] = np.frombuffer(chunk[:need], dtype=np.int16).reshape(-1, 1)

    # -- Live session pumps --
    async def _send_loop(self, session) -> None:
        while not self._stop.is_set():
            data = await self._send_q.get()
            await session.send_realtime_input(
                audio=types.Blob(
                    data=data,
                    mime_type=f"audio/pcm;rate={self.cfg.live_input_rate}",
                )
            )

    async def _recv_loop(self, session) -> None:
        async for response in session.receive():
            if self._stop.is_set():
                return
            data = getattr(response, "data", None)
            if data:
                try:
                    self._play_q.put_nowait(data)
                except queue.Full:
                    # Speaker is far behind; drop the oldest frame to recover.
                    try:
                        self._play_q.get_nowait()
                    except queue.Empty:
                        pass
                    self._play_q.put_nowait(data)
            text = getattr(response, "text", None)
            if text:
                # Useful when the model returns a final text turn.
                print(f"[live] {text}")

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=(
                "You are a real-time interpreter. Listen to the speakers and "
                f"speak their utterances aloud in {self.cfg.target_language}. "
                "Do not add commentary. Preserve names and numbers. "
                "Begin each translated utterance with the speaker tag the user "
                "supplies (e.g. 'Speaker A:')."
            ),
        )
        async with self.client.aio.live.connect(
            model=self.cfg.live_model, config=config
        ) as session:
            self._mic = sd.InputStream(
                samplerate=self.cfg.live_input_rate, channels=1,
                dtype="int16", blocksize=int(self.cfg.live_input_rate * 0.05),
                callback=self._on_mic,
            )
            self._spk = sd.OutputStream(
                samplerate=self.cfg.live_output_rate, channels=1,
                dtype="int16", blocksize=int(self.cfg.live_output_rate * 0.05),
                callback=self._on_spk,
            )
            self._mic.start()
            self._spk.start()
            try:
                await asyncio.gather(
                    self._send_loop(session),
                    self._recv_loop(session),
                )
            finally:
                self._mic.stop(); self._mic.close()
                self._spk.stop(); self._spk.close()

    def stop(self) -> None:
        self._stop.set()
