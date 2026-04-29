"""Direct speech-to-speech translation via the Gemini Live API.

This is the alternative output path: instead of running diarization+ASR ->
text translation -> TTS, we open a Live session and stream microphone PCM in
while playing translated audio out. Diarization still runs in parallel for the
on-disk transcript -- the Live session just handles the audible loop.

Audio in:  16 kHz mono 16-bit little-endian PCM, sent as inline blobs.
Audio out: 24 kHz mono 16-bit little-endian PCM frames from the model.

Native-audio Live models auto-detect among the 70 supported input languages and
spoken output is steered through `system_instruction`. Audio-only sessions are
capped at 15 minutes (connection lifetime ~10 min); we surface end-of-session
on disconnect and let the orchestrator decide whether to reconnect.

References:
  https://ai.google.dev/gemini-api/docs/live-api/capabilities
  https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview
"""
from __future__ import annotations

import asyncio
import queue
import threading
from typing import Callable

import numpy as np
import sounddevice as sd
from google import genai
from google.genai import types

from config import GeminiConfig


# Callbacks let the orchestrator persist the mic audio and transcripts without
# reaching back into our internals.
AudioChunkCallback = Callable[[bytes], None]
# (channel, text) where channel is "input" (user) or "output" (model).
TranscriptCallback = Callable[[str, str], None]


class GeminiLiveSpeechToSpeech:
    def __init__(
        self,
        cfg: GeminiConfig,
        on_audio_chunk: AudioChunkCallback | None = None,
        on_transcript: TranscriptCallback | None = None,
    ) -> None:
        if not cfg.api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        self.cfg = cfg
        self.client = genai.Client(
            api_key=cfg.api_key,
            http_options={"api_version": "v1beta"},
        )
        self._on_audio_chunk = on_audio_chunk
        self._on_transcript = on_transcript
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
        chunk = bytes(indata)
        if self._on_audio_chunk is not None:
            try:
                self._on_audio_chunk(chunk)
            except Exception as exc:  # noqa: BLE001
                print(f"[live-mic] tap: {exc}")
        if self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(
                    self._send_q.put_nowait, chunk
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

    def _enqueue_audio(self, data: bytes) -> None:
        try:
            self._play_q.put_nowait(data)
        except queue.Full:
            # Speaker is far behind; drop the oldest frame to recover.
            try:
                self._play_q.get_nowait()
            except queue.Empty:
                pass
            self._play_q.put_nowait(data)

    async def _recv_loop(self, session) -> None:
        # Per the Live API docs the canonical receive shape is
        #   response.server_content.model_turn.parts[].inline_data.data
        # plus optional input_transcription / output_transcription /
        # interrupted. We tolerate older SDKs that surface raw `.data` on the
        # response itself.
        async for response in session.receive():
            if self._stop.is_set():
                return

            sc = getattr(response, "server_content", None)
            if sc is not None:
                turn = getattr(sc, "model_turn", None)
                if turn is not None and getattr(turn, "parts", None):
                    for part in turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline is not None and inline.data:
                            self._enqueue_audio(inline.data)
                        text = getattr(part, "text", None)
                        if text:
                            print(f"[live] {text}")
                in_tx = getattr(sc, "input_transcription", None)
                if in_tx is not None and getattr(in_tx, "text", None):
                    print(f"[live<<] {in_tx.text}")
                    if self._on_transcript is not None:
                        self._on_transcript("input", in_tx.text)
                out_tx = getattr(sc, "output_transcription", None)
                if out_tx is not None and getattr(out_tx, "text", None):
                    print(f"[live>>] {out_tx.text}")
                    if self._on_transcript is not None:
                        self._on_transcript("output", out_tx.text)
                # Barge-in: the user spoke over the model. Drop any audio still
                # queued for the speaker so the new turn isn't tail-gated.
                if getattr(sc, "interrupted", False):
                    while True:
                        try:
                            self._play_q.get_nowait()
                        except queue.Empty:
                            break

            # Backward-compatible fallback for SDKs that flatten the response.
            raw = getattr(response, "data", None)
            if raw:
                self._enqueue_audio(raw)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        instruction_text = (
            "You are a real-time simultaneous interpreter. Listen to the user "
            f"and speak each utterance aloud in {self.cfg.target_language}. "
            "Do not add commentary. Preserve names, numbers, and proper nouns. "
            "If the user is already speaking the target language, repeat them "
            "verbatim."
        )
        # Empty dicts are the documented "enable with defaults" shape; this
        # avoids depending on AudioTranscriptionConfig being exported by the
        # installed SDK version.
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=types.Content(
                parts=[types.Part(text=instruction_text)]
            ),
            input_audio_transcription={},
            output_audio_transcription={},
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
