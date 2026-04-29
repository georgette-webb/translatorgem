"""Voice-to-voice translator pipeline orchestrator.

Two run modes:

  python main.py                          # diarized pipeline:
                                          # mic -> Whisper+pyannote -> Gemini
                                          # text -> edge-tts speaker
  python main.py --mode live              # speech-to-speech via Gemini Live;
                                          # diarized transcript still recorded
                                          # in parallel
  python main.py --target French --whisper medium

The diarized pipeline is the canonical one: it gives you stable Speaker A/B
labels and a structured transcript on disk. The live mode is the lowest-latency
option and demonstrates how to feed mic audio to Gemini Live continuously.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import signal

from audio_ingest import MicrophoneIngest
from config import CONFIG, AppConfig
from diarization import DiarizedTranscriber
from live_gemini import GeminiLiveSpeechToSpeech
from recorder import SessionRecorder
from translator import GeminiTranslator
from tts import TTSPlayer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diarized voice-to-voice translator")
    p.add_argument("--mode", choices=["diarized", "live"], default="diarized")
    p.add_argument("--target", default=CONFIG.gemini.target_language,
                   help="Target translation language")
    p.add_argument("--whisper", default=CONFIG.whisper.model_size,
                   help="faster-whisper model size")
    p.add_argument("--no-tts", action="store_true",
                   help="Disable TTS playback (text-only output)")
    p.add_argument("--max-speakers", type=int, default=CONFIG.diarization.max_speakers)
    return p.parse_args()


def apply_overrides(args: argparse.Namespace) -> AppConfig:
    cfg = CONFIG
    cfg = dataclasses.replace(
        cfg,
        gemini=dataclasses.replace(cfg.gemini, target_language=args.target),
        whisper=dataclasses.replace(cfg.whisper, model_size=args.whisper),
        tts=dataclasses.replace(cfg.tts, enabled=not args.no_tts),
        diarization=dataclasses.replace(
            cfg.diarization, max_speakers=args.max_speakers
        ),
    )
    return cfg


async def run_diarized(cfg: AppConfig) -> None:
    mic = MicrophoneIngest(cfg.audio)
    transcriber = DiarizedTranscriber(cfg.whisper, cfg.diarization, cfg.hf_token)
    translator = GeminiTranslator(cfg.gemini)
    tts = TTSPlayer(cfg.tts)
    recorder = SessionRecorder(cfg.storage, cfg.audio.sample_rate)

    await mic.start()
    await tts.start()
    print(f"[session] writing to {recorder.session_dir}")
    print(f"[session] target language: {cfg.gemini.target_language}")
    print("[session] speak into the mic; Ctrl+C to stop.")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass  # Windows

    async def consume() -> None:
        async for window in mic.windows():
            if stop.is_set():
                return
            recorder.write_audio(window)
            try:
                segments = await transcriber.process(window)
            except Exception as exc:  # noqa: BLE001
                print(f"[diar] {exc}")
                continue
            if not segments:
                continue
            translations = await translator.translate_many(segments)
            for tr in translations:
                if not tr.original.strip():
                    continue
                print(
                    f"[{tr.start:7.2f}s] {tr.speaker} "
                    f"({tr.source_language or '?'} -> {tr.target_language}): "
                    f"{tr.original}\n"
                    f"           ↳ {tr.translation}"
                )
                await recorder.write_segment_async(tr)
                await tts.speak(tr)

    consumer = asyncio.create_task(consume())
    try:
        await stop.wait()
    finally:
        consumer.cancel()
        await mic.stop()
        await tts.stop()
        recorder.close()
        print(f"[session] saved to {recorder.session_dir}")


async def run_live(cfg: AppConfig) -> None:
    """Gemini Live handles the audio loop; diarized recorder runs alongside."""
    mic = MicrophoneIngest(cfg.audio)
    transcriber = DiarizedTranscriber(cfg.whisper, cfg.diarization, cfg.hf_token)
    translator = GeminiTranslator(cfg.gemini)
    recorder = SessionRecorder(cfg.storage, cfg.audio.sample_rate)
    live = GeminiLiveSpeechToSpeech(cfg.gemini)

    await mic.start()
    print(f"[session] writing to {recorder.session_dir}")
    print(f"[session] live S2S mode -> {cfg.gemini.target_language}")

    async def record_loop() -> None:
        async for window in mic.windows():
            recorder.write_audio(window)
            try:
                segments = await transcriber.process(window)
            except Exception as exc:  # noqa: BLE001
                print(f"[diar] {exc}")
                continue
            for seg in segments:
                tr = await translator.translate(seg)
                await recorder.write_segment_async(tr)
                print(
                    f"[{tr.start:7.2f}s] {tr.speaker}: {tr.original} "
                    f"-> {tr.translation}"
                )

    rec_task = asyncio.create_task(record_loop())
    live_task = asyncio.create_task(live.run())
    try:
        await asyncio.gather(rec_task, live_task)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        live.stop()
        rec_task.cancel()
        live_task.cancel()
        await mic.stop()
        recorder.close()
        print(f"[session] saved to {recorder.session_dir}")


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(args)
    if args.mode == "live":
        asyncio.run(run_live(cfg))
    else:
        asyncio.run(run_diarized(cfg))


if __name__ == "__main__":
    main()
